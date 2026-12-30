# The layers of `qwen`, bottom to top

`qwen` is an inference engine for **Qwen2.5‑0.5B**, written from scratch in C23. It is built in layers. Each one depends only on the ones below it.

```
 ┌──────────────────────────────────────────────────────────────────┐
 │ 5. FORWARD PASS + SAMPLING   tokens → logits → next token        │  planned (Phase 2)
 ├──────────────────────────────────────────────────────────────────┤
 │ 4. TOKENIZER / DETOKENIZER   text ⇄ token ids (byte-level BPE)   │  planned (assets present)
 ├──────────────────────────────────────────────────────────────────┤
 │ 3. MATH KERNELS              RMSNorm, matmul, RoPE, softmax, SiLU│  planned (BLAS is linked)
 ├──────────────────────────────────────────────────────────────────┤
 │ 2. WEIGHTS + MODEL STRUCTURE safetensors → QWEN / QWEN_LAYER     │  done (Phase 1)
 ├──────────────────────────────────────────────────────────────────┤
 │ 1. MEMORY MANAGEMENT         mmap'd arena, error codes           │  done (Phase 1)
 └──────────────────────────────────────────────────────────────────┘
        CLI (main.c, QWEN_ARGPARSE) sits on top and drives all of it
```

**Where the code is today:** layers 1–2 are written and checked against PyTorch by `reference/check_model_load.py`. Layers 3–5 are not written yet. Their sections below describe what they have to do and where the existing code fits in.

| File | What's in it |
|---|---|
| `src/qwen_utils.h` | stb-style header: typedefs, error codes, CLI parser, arena, safetensors reader |
| `src/qwen.h` / `src/qwen.c` | Model config constants, the `QWEN` and `QWEN_LAYER` structs, `qwen_model_load()` |
| `main.c` | Wires it all together: parse args → arena → mmap → parse header → load → tear down |
| `reference/` | Python ground truth: per-layer hidden states from HuggingFace, plus a loader checker |
| `src/assets/` | `model.safetensors`, `config.json`, `vocab.json`, `merges.txt`, `tokenizer.json` |

---

## Layer 1: Memory management

**Idea:** the engine reserves one big block of memory at startup and never calls `malloc` or `free` after that. Everything is cut from that block with a "bump" allocator.

```c
typedef struct {
    u8*    base;      // start of the mmap'd pool
    size_t capacity;  // total bytes (rounded up to page size)
    size_t offset;    // bytes handed out so far  ← the only thing that moves
    size_t peak;      // high-water mark, used to size the arena correctly
} QWEN_ARENA;                                   // src/qwen_utils.h
```

```
 base                                   offset                     capacity
  │                                       │                           │
  ▼                                       ▼                           ▼
  [ alloc A ][pad][ alloc B ][pad][ alloc C ]░░░░░░░░░░░░░░░░░░░░░░░░░░
              ▲                 ▲
              └── padding so every allocation starts on a 64-byte line
                  (128 on Apple M-series): MEMORY_ALIGNMENT
```

| Operation | Function | What it does |
|---|---|---|
| reserve | `qwen_arena_init` | `mmap(MAP_PRIVATE \| MAP_ANONYMOUS)`. The pages are zeroed, page-aligned and only committed when touched |
| allocate | `arena_alloc_bytes` | `aligned = (offset + 63) & ~63`, return `base + aligned`, add `size` to `offset` |
| typed allocate | `qwen_arena_alloc_f32` / `_u8` | Overflow-checked wrappers |
| bookmark | `qwen_arena_mark` | Returns the current `offset` |
| roll back | `qwen_arena_reset_to(mark)` | Sets `offset = mark`, which frees everything after the mark at once |
| release | `qwen_arena_destroy` | `munmap` the whole block |

**Why it's built this way:**
- **No per-object frees.** Weights live for the whole program, so there's no need to free them one at a time.
- **Rollback on failure.** `qwen_model_load` and `qwen_safetensors_read_metadata` both take a `mark` when they start. Their `FAIL_RESET` macro rewinds the arena if any step fails, so a failed load leaves nothing half-allocated behind.
- **Alignment.** The base is page-aligned, so aligning the *offset* is enough to guarantee cache-line-aligned buffers. BLAS and SIMD code wants that.
- **Errors are values.** Every fallible function returns a `QWEN_STATUS`. `QWEN_FAIL(code, fmt…)` prints `file:line func():` and returns the code. `[[nodiscard]]` makes the compiler warn if a caller ignores it.

There is a second, separate use of `mmap`: the weights file itself is mapped **read-only** by `qwen_safetensors_open`. That mapping isn't part of the arena. It's the raw bf16 source that layer 2 reads from.

---

## Layer 2: Weight loading and model structure

The README splits this into three jobs: **Describe → Bind → Materialize**.

### 2a. Describe: parse the safetensors header (`qwen_safetensors_read_metadata`)

```
 model.safetensors (mmap'd, ~988 MB of bf16)
 ┌─────────┬───────────────────────────────┬─────────────────────────────────────┐
 │ 8 bytes │ N bytes of JSON               │ raw tensor bytes, back to back      │
 │ u64 = N │ {"model.embed_tokens.weight": │ [embed][layer0.ln][layer0.down]...  │
 │         │   {"dtype":"BF16",            │                                     │
 │         │    "shape":[151936,896],      │                                     │
 │         │    "data_offsets":[a,b]}, ... │                                     │
 └─────────┴───────────────────────────────┴─────────────────────────────────────┘
                                            ▲
                    data_offsets count from HERE (base + 8 + N), not from byte 0
```

`jsmn` tokenizes the JSON without allocating. The loop walks the tokens and fills one `QWEN_TENSOR_DESC` for each of the 290 tensors:

```c
typedef struct {
    const char* name;        // points INTO the mmap'd JSON, not a copy, not NUL-terminated
    i32         name_len;
    i32         ndim;        // 1 (norms, biases) or 2 (matrices)
    u64         shape[2];
    const u8*   data_offset; // absolute pointer to this tensor's bf16 bytes
    size_t      nbytes;
} QWEN_TENSOR_DESC;
```

At this stage nothing is copied. The table is a set of pointers into the mapped file, checked against the file bounds and against `nbytes == 2 × shape0 × shape1`.

### 2b. Bind: decide which tensor fills which slot

The model is one struct of config values plus pointers to weights:

```
 QWEN (src/qwen.h)
 ├── embed        f32[151936 × 896]   token embedding (also reused as lm_head: tie_word_embeddings)
 ├── layers ───►  QWEN_LAYER[24]
 │                ├── attn_norm  f32[896]          input_layernorm
 │                ├── wq, bq     f32[896×896],[896]
 │                ├── wk, bk     f32[128×896],[128]   ← only 2 KV heads × 64 dims
 │                ├── wv, bv     f32[128×896],[128]
 │                ├── wo         f32[896×896]         (no bias)
 │                ├── ffn_norm   f32[896]          post_attention_layernorm
 │                ├── w_gate     f32[4864×896]
 │                ├── w_up       f32[4864×896]
 │                └── w_down     f32[896×4864]
 ├── final_norm   f32[896]
 └── hidden_size, num_heads, rope_theta, rms_norm_eps, ... (from config.json)
```

Binding relies on one fact: **tensor names in the header are sorted alphabetically**. So:
- `tensors[0]` is `model.embed_tokens.weight` and `tensors[289]` is `model.norm.weight`.
- Each layer's 12 tensors are contiguous and always in the same order: `input_layernorm, mlp.down, mlp.gate, mlp.up, post_attention_layernorm, k.bias, k.weight, o.weight, q.bias, q.weight, v.bias, v.weight`.
- The *layers* are in string order (`0, 1, 10, 11, …, 19, 2, 20, …`). That's why `qwen_model_load` searches for each layer `i`'s `input_layernorm` name, then reads the 11 tensors after it by fixed offset (`j+1 … j+11`).

### 2c. Materialize: convert bf16 to f32 into the arena

bf16 is just the upper 16 bits of an f32, so the conversion is exact:

```c
static inline f32 bf16_to_f32(u16 h) { u32 bits = (u32)h << 16; f32 f; memcpy(&f, &bits, 4); return f; }
```

The resulting arena layout (comment in `qwen.c`):

```
 [tensor metadata][QWEN_LAYER × 24][embed 519 MiB][L0: 12 tensors]...[L23: 12 tensors][final_norm]
                  └────────────────────── all owned by `QWEN model` ──────────────────────────────┘
```

About 494M params × 4 bytes ≈ 1.9 GiB, and a run state for the full 32,768 tokens takes about 2.4 GiB more, which is why `main.c` reserves a 5 GiB arena. Once this step finishes, the safetensors mapping could be closed. Nothing in `QWEN` points into it except the tensor `name`s in the metadata.

**Verification:** `reference/qwen_py.c` wraps the loader as a shared library, and `check_model_load.py` compares every tensor with the one HuggingFace loads. This is the template for testing the layers above.

---

## Layer 3: Math kernels (planned)

This is the "Layer 0 / compute kernels" of the onion in `docs/structure.md`. Every op works on flat, row-major `f32*` buffers allocated from an arena. CMake already finds and links CBLAS (`cblas_sgemm`), and `qwen.h` includes `<cblas.h>`.

| Kernel | Math | Notes |
|---|---|---|
| Embedding lookup | `x[t] = embed[token_id[t]]` | Row copy, 896 floats |
| RMSNorm | `y = x / sqrt(mean(x²) + 1e-6) · g` | No mean subtraction, no bias |
| Linear (+bias) | `y = x · Wᵀ + b` | PyTorch stores `W` as `[out, in]`, so use `CblasTrans` on W |
| RoPE | Rotate `(x_i, x_{i+32})` pairs by `pos · θ^(-2i/64)`, θ = 1e6 | HF Qwen2 uses **rotate-half**, not interleaved pairs. This is a common mistake |
| Softmax | Subtract the max, exponentiate, normalize | Causal mask: positions `> t` become `-inf` |
| SiLU | `x · σ(x)` | Used in SwiGLU |
| Elementwise | add (residual), multiply (gate ⊙ up) | |

Each kernel should be tested on its own against reference input and output before it's composed with the others (`docs/phase1.md` §3–4). Use **relative** error and cosine similarity rather than a fixed absolute tolerance, because Qwen has a few outlier channels with very large values.

---

## Layer 4: Tokenization and detokenization (planned)

Qwen2.5 uses a **byte-level BPE** tokenizer, the same scheme as GPT-2. The files are already in `src/assets/` (`vocab.json`, `merges.txt`, `tokenizer.json`).

```
 ENCODE
 "Hello, world"
     │ 1. pre-tokenize with the regex in tokenizer.json  → ["Hello", ",", " world"]
     │ 2. map each byte to a printable unicode char     → " world" becomes "Ġworld"
     │ 3. apply merges.txt in rank order until none apply
     │ 4. look up each final piece in vocab.json
     ▼
 [9707, 11, 1879]                 (no BOS is prepended for the base model)

 DECODE
 [9707, 11, 1879]
     │ id → piece string → reverse the byte map → raw bytes
     ▼
 "Hello, world"   ⚠ a multi-byte UTF-8 character can span two tokens, so keep a
                    byte buffer and only print complete code points while streaming
```

Things to know:
- **Special tokens** (`<|endoftext|>` = 151643, which is `EOS_TOKEN_ID`, plus `<|im_start|>` and `<|im_end|>`) must be matched *before* BPE runs.
- **Vocabulary sizes:** about 151.6k real tokens, but `VOCAB_SIZE` (the embedding row count) is padded to 151,936. The padding rows are never produced by the tokenizer.
- **Ground truth:** `reference/qwen2.5-0.5B.py` writes the HF token ids for 4 prompts to `reference/intermediate_tensors/prompts.json`.

---

## Layer 5: The full forward pass (planned)

This is where everything comes together. `docs/architecture.md` describes the model as a **residual stream**: a `[T, 896]` matrix that each block reads a normalized copy of and *adds* its result back into.

```
 token ids [T]
      │  embedding lookup (L3)  ← model->embed
      ▼
 x [T, 896] ═══════════════════════════════════════ residual stream ══════╗
      │                                                                    ║
      │  ┌──────────────── × 24  (model->layers[l]) ──────────────────┐    ║
      │  │                                                            │    ║
      │  │  h = RMSNorm(x, attn_norm)                                 │    ║
      │  │  q = h·wqᵀ+bq  [T,14×64]   k = h·wkᵀ+bk  [T,2×64]          │    ║
      │  │                            v = h·wvᵀ+bv  [T,2×64]          │    ║
      │  │  RoPE(q, k, pos)                                           │    ║
      │  │  write k, v into the KV cache for layer l                  │    ║
      │  │  GQA: query heads 0–6 use KV head 0, heads 7–13 use head 1 │    ║
      │  │     scores = q·kᵀ / √64, causal mask, softmax, · v         │    ║
      │  │  x += concat(heads) · woᵀ                     ─────────────┼──► ║
      │  │                                                            │    ║
      │  │  h = RMSNorm(x, ffn_norm)                                  │    ║
      │  │  x += ( SiLU(h·w_gateᵀ) ⊙ (h·w_upᵀ) ) · w_downᵀ  ──────────┼──► ║
      │  │         [T,4864]           [T,4864]     → [T,896]          │    ║
      │  └────────────────────────────────────────────────────────────┘    ║
      ▼                                                                    ║
 x = RMSNorm(x, final_norm) ◄══════════════════════════════════════════════╝
      │
 logits [T, 151936] = x · embedᵀ          (tied weights: lm_head IS embed)
      │  take the last row
      ▼
 sample with temperature / top-k / top-p  (QWEN_CLI_CONFIG from main.c)
      │
 next token id ──► detokenize (L4) ──► print; append and loop until EOS
```

### What's still needed

1. **A run-state struct.** Activation scratch buffers (`x`, `h`, `q`, `k`, `v`, `att`, `ffn_hidden`, `logits`) are sized once for `max_seq_len`. The weights already use about 1.9 GiB of the 2 GiB arena, so these need either a **second arena** or a larger one. A per-step `mark` / `reset_to` handles temporaries cheaply.
2. **A KV cache** laid out as `[layer][kv_head][pos][head_dim]` (`docs/phase1.md`). It costs 24 layers × 2 (K and V) × 2 heads × 64 × 4 bytes = **24 KiB per token**. The full 32k context comes to about 768 MiB, so size it from `max_seq_len`, not from `MAX_POSITION_EMBEDDINGS`.
3. **Prefill vs. decode.** The first call processes all `T` prompt tokens at once, as a big GEMM. After that, each step processes one token (a GEMV) and reads past K and V from the cache. The KV cache is Phase 3 in the README, but deciding its layout now avoids rewriting the code later.
4. **The test harness.** Compare `x` after the embedding and after each of the 24 blocks against `prompt{N}_layer_{LL}_output.pt` from `reference/intermediate_tensors/`. When a layer goes wrong, the first mismatching file shows which block broke.

---

## Reading order for someone new

1. `README.md` and `docs/architecture.md`: what the model is.
2. `src/qwen_utils.h`, top half: types, error codes, arena API. Then the `#ifdef QWEN_UTILS_IMPLEMENTATION` half.
3. `docs/safetensors.md`, then `qwen_safetensors_read_metadata`.
4. `src/qwen.h` and `qwen_model_load` in `src/qwen.c`.
5. `main.c`: the end-to-end call sequence.
6. `reference/`: how correctness is checked.
