# Hillclimb

A log of every performance improvement made to `qwen.c`, and what each one gained. Each stage is measured with `bench/bench.c` and compared with the stage before it.

All runs are on an i5-1240P. Decode is the median from the 128-token greedy generation, and prefill is for a 128-token prompt.

| Stage | Threads | Prefill (tok/s) | Decode (tok/s) | Total time, 128 tokens | Report |
|---|---:|---:|---:|---:|---|
| 0. Baseline | 1 | 134.9 | 1.51 | 84.15 s | [report](../bench/results/20261226-111200-b3612b1-dirty.md) |
| 1. KV cache | 1 | 119.2 | 12.33 | 10.62 s | [report](../bench/results/kv-cache.md) |

## 1. KV cache

The naive forward pass took the whole sequence every time, so generating one token recomputed every token before it.
Most of that work was wasted: the keys and values of earlier tokens never change, because attention only looks backwards.
`k` and `v` are now kept for every layer, `[num_layers, max_seq_len, 128]`, instead of being overwritten by the next layer.
`qwen_forward` takes a `start_pos` and only the new tokens: the full prompt once (prefill), then one token per step (decode).
New keys are rotated by RoPE at their true position and stored rotated, so cached keys are never touched again.
A decode step computes `q` for one token and scores it against all the cached keys, up to its own position.
With one row per step, the projections became matrix-vector products, so `gemm` now calls `sgemv` when `M == 1`.
Decode no longer slows down as the context grows: it takes about 80 ms/token at both 11 and 512 tokens.
The cost is about 23 MiB of extra memory at a `max_seq_len` of 1024, and the greedy output is identical to the baseline.
Prefill does the same work as before, so it did not improve.

| Context (tokens) | Decode before (ms/token) | Decode after (ms/token) | Speedup |
|---:|---:|---:|---:|
| 11 | 220.6 | 80.1 | 2.8x |
| 64 | 552.4 | 81.3 | 6.8x |
| 128 | 997.1 | 79.5 | 12.5x |
| 256 | 1972.2 | 92.0 | 21.4x |
| 512 | 3976.0 | 79.7 | 49.9x |

**Observations**

- Prefill measured 7-16% slower in this run. The machine was also slower: peak `sgemm` fell by 7% and memory bandwidth by 9%, with no change to the prefill algorithm. Treat it as run-to-run variation unless a repeat run shows it again.
- Decode is now limited by memory bandwidth. Each token reads 1.98 GB of weights, which at the measured 22.6 GB/s allows about 11.4 tok/s, and decode is already at that level.
- The MLP projections (62%) and the LM head (27%) now make up most of a decode step. Attention scores are down to 1.5%.



### PLACES TO ADD MULTITHREADING 
Where to add it

1. Attention loop (src/qwen.c:374): this matters most, because its cost grows quadratically with prompt length.
   - Don't put a parallel for on the existing p loop. attn_scores has one row per head, so two positions would overwrite each other's scores.
   - Swap the loops so each thread owns a head:
    ```
    #pragma omp parallel for schedule(dynamic,1) if(seq_len > 1)
    for(i32 h = 0; h < num_attention_heads; h++)
       for(i32 p = 0; p < seq_len; p++) { ... }
    ```
2. SiLU and elementwise product (src/qwen.c:454, 468): a plain parallel for, since the rows are independent.

3. bf16 to f32 conversion (src/qwen.c:42): also a plain parallel for, but only for large tensors.
4. rope and rmsnorm (src/qwen_math.c:77, 88): safe to thread, but a small gain. For RoPE, first precompute the sin/cos table, as pow, sin and cos are currently recomputed for every head in every layer.
