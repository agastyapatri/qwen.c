# Cleanup: sequence lengths and arena sizing

**Main idea:** stop asking the user for a sequence length and calculate it instead: `n_ctx = n_prompt + max_new_tokens`.

## The problem

Several names cover different quantities, and some quantities have more than one name.

| Name | What it actually means |
|---|---|
| `MAX_POSITION_EMBEDDINGS` (32768) | The model's real limit, currently never enforced |
| `MAX_POSSIBLE_SEQUENCE` (512) | An arbitrary cap in `main.c` |
| `config.max_seq_len` | Both the buffer capacity **and** the stopping condition |
| `run_state->max_seq_len` | A copy of that capacity |
| `*seq_len` in `qwen_generate` | Tokens so far, prompt plus generated |
| `seq_len` in `qwen_forward` | Only the **new** tokens in this call |
| `n_past` / `start_pos` | The same number under two names |
| `QWEN_INPUT_LENGTH` (256) | Bytes of text, not tokens |

The two main culprits:

- `max_seq_len` does two jobs. Because it includes the prompt, a prompt of `max_seq_len` tokens generates nothing and gives no error.
- `seq_len` changes meaning between `qwen_generate` and `qwen_forward`.

## Proposed names

| Name | Meaning | Source |
|---|---|---|
| `max_new_tokens` | When to stop | The user, via a CLI flag |
| `n_prompt` | Prompt length | The tokenizer |
| `n_ctx` | Capacity of the KV cache | `n_prompt + max_new_tokens` |
| `n_past` | Tokens already cached | The generation loop |
| `n_tokens` | New tokens in this forward call | The generation loop |

`MAX_POSITION_EMBEDDINGS` becomes the only hard limit on sequence length:

```c
if(n_prompt < 1 || max_new_tokens < 1 || max_new_tokens > MAX_POSITION_EMBEDDINGS - n_prompt)
	QWEN_FAIL(QWEN_BOUNDS_ERROR, ...);
const i32 n_ctx = n_prompt + max_new_tokens;
```

The generation loop counts new tokens, so a long prompt can't use up the generation budget:

```c
for(i32 i = 0; i < max_new_tokens; i++){ ... }
```

### Sizing the `tokens` array

`tokens` has to be allocated before `n_prompt` is known. In byte-level BPE every token covers at least one byte, so a prompt can't have more tokens than bytes. `strlen(input) + max_new_tokens` is therefore a safe upper bound. If a chat template is added, use the length of the wrapped string.

## Arena sizing

The run state costs about 76 KiB per token of `max_seq_len`. After the f32 weights (about 1.98 GB), the 2 GiB arena has about 163 MiB left, so it runs out at roughly 2,190 tokens, far below the model's limit of 32,768.

| Buffers | Rows needed | Cost per row |
|---|---|---:|
| `k`, `v` (all layers) and `attn_scores` | `n_ctx` | ~24 KiB |
| `x`, `x_norm`, `q`, `o`, `mlp_gate`, `mlp_up` | Tokens in the current forward call | ~52 KiB |

**Now: reserve 5 GiB instead of 2 GiB.** `mmap` only commits the pages that are touched, so the unused part costs address space, not RAM. This covers the full 32,768 tokens with today's layout.

An alternative is to size the arena exactly: open the safetensors file first, then reserve `2 * file_size` for the weights, plus the run state and some slack. This means tokenizing before the arena exists, so the tokenizer would need its own small arena.

**Later: separate scratch from cache.** Feed the prompt in chunks of `n_batch` tokens (256, for example) and allocate only `n_batch` rows for the second group of buffers. That caps them at about 13 MiB however long the prompt is. `qwen_forward` already accepts `start_pos > 0` with several tokens, so only the allocation and the prefill loop need to change.

## Checklist

Now:

- [x] Add `--max_new_tokens`, and remove `--max_seq` and `config.max_seq_len`
- [x] Remove `MAX_POSSIBLE_SEQUENCE` and the unused `config.steps`
- [x] Compute `n_ctx` in `qwen_generate` and check it against `MAX_POSITION_EMBEDDINGS`
- [x] Loop over `max_new_tokens` in `qwen_generate`
- [x] Rename `run_state->max_seq_len` to `n_ctx`
- [x] In `qwen_forward`, rename `start_pos` to `n_past` and `seq_len` to `n_tokens`
- [x] Allocate `tokens` with `strlen(input) + max_new_tokens` elements
- [x] Raise the arena reservation to 5 GiB
- [x] Raise or remove `QWEN_INPUT_LENGTH`, which caps the prompt at 256 bytes
- [x] Update `bench/bench.c` and `tests/test_qwen_forward_pass.c` for the renames
- [x] Fix the help text: it says `max_seq` defaults to 16 and `top_k` to 1, but they are now 64 and 40

Later:

- [ ] Add `n_batch` and prefill in chunks
- [ ] If a REPL is added, make `n_ctx` a user setting again, because the conversation length can't be known up front
