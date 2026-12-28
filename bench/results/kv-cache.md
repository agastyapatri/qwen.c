# qwen.c benchmark: kv-cache

- **Date:** 2026-12-26 12:50:55
- **Commit:** 83340cb-dirty
- **CPU:** 12th Gen Intel(R) Core(TM) i5-1240P, governor: powersave
- **BLAS:** OpenBLAS 0.3.34 DYNAMIC_ARCH NO_AFFINITY USE_OPENMP Haswell MAX_THREADS=128
- **Compiler:** Clang 23.1.8 (Fedora 23.1.8-2.fc45)
- **Threads:** 1
- **Repetitions:** 5. Values are medians, with (min - max)

## Speed by context length

| Prompt tokens | TTFT (ms) | Prefill (tok/s) | Prefill, % of sgemm peak | Decode (ms/token) | Decode (tok/s) | Decode, % of ceiling |
|---:|---:|---:|---:|---:|---:|---:|
| 11 | 274.8 (270.3 - 290.5) | 40.05 | 27% | 80.1 (76.4 - 81.6) | 12.48 | 109% |
| 64 | 592.1 (579.7 - 597.8) | 108.12 | 70% | 81.3 (76.7 - 86.3) | 12.30 | 108% |
| 128 | 1074.3 (1045.4 - 1078.6) | 119.16 | 77% | 79.5 (78.7 - 83.1) | 12.57 | 110% |
| 256 | 2065.8 (2053.9 - 2183.4) | 123.93 | 80% | 92.0 (86.5 - 99.2) | 10.87 | 95% |
| 512 | 4654.3 (4316.1 - 5023.9) | 110.01 | 71% | 79.7 (77.8 - 80.1) | 12.54 | 110% |

## Generation: 11 prompt tokens + 128 generated, greedy

Repetitions: 3.

| Metric | Value |
|---|---:|
| TTFT | 298.6 ms (287.9 - 314.5) |
| Decode | 12.33 tok/s (12.26 - 12.49) |
| Total time | 10.62 s (10.47 - 10.65) |
| One sampling step (temp 0.9, top-k 40, top-p 0.9), not included above | 17.73 ms |

Token hash: `97332527db82e223`. First tokens: 13 5209 4226 279 2701 4755 13 576 11253 1265 387 304 279 1352 315 264

## Where the time goes, context 128

| Part | Prefill (ms) | Share | One decode step (ms) | Share |
|---|---:|---:|---:|---:|
| Q, K, V, O projections (BLAS) | 133.12 | 11.0% | 7.41 | 9.0% |
| RoPE + attention scores + weighted sum | 78.92 | 6.5% | 1.21 | 1.5% |
| MLP gate, up, down projections (BLAS) | 930.87 | 77.0% | 51.00 | 62.0% |
| SiLU + elementwise product | 41.59 | 3.4% | 0.32 | 0.4% |
| LM head (BLAS) | 21.13 | 1.7% | 22.19 | 27.0% |
| RMSNorm, residual adds, embedding | 3.62 | 0.3% | 0.07 | 0.1% |

## Memory and load time

| Metric | Value |
|---|---:|
| Load time, file in the page cache | 266 ms |
| First forward pass after loading, 11 tokens | 282 ms |
| Peak RSS | 2901 MiB |
| RSS after loading | 2835 MiB |
| RSS after the benchmark | 2901 MiB |
| - private memory: weights, buffers | 1953 MiB |
| - file pages: mmaped safetensors, libraries | 948 MiB |
| Arena, peak | 1961 MiB |

## Hardware limits, 1 thread

| Metric | Value |
|---|---:|
| Memory read bandwidth | 22.6 GB/s |
| Weights read per token | 1.98 GB |
| Decode ceiling: bandwidth / weights | 11.4 tok/s |
| Peak sgemm | 110.7 GFLOP/s |

## Before and after: 20261226-111200-b3612b1-dirty → kv-cache

| Metric | Before | After | Improvement |
|---|---:|---:|---:|
| TTFT, 11-token prompt | 244.65 ms | 274.78 ms | 0.89x |
| TTFT, 64-token prompt | 510.66 ms | 592.10 ms | 0.86x |
| TTFT, 128-token prompt | 949.05 ms | 1074.29 ms | 0.88x |
| TTFT, 256-token prompt | 1918.10 ms | 2065.85 ms | 0.93x |
| TTFT, 512-token prompt | 3907.62 ms | 4654.28 ms | 0.84x |
| Prefill, 11-token prompt | 44.99 tok/s | 40.05 tok/s | 0.89x |
| Prefill, 64-token prompt | 125.36 tok/s | 108.12 tok/s | 0.86x |
| Prefill, 128-token prompt | 134.89 tok/s | 119.16 tok/s | 0.88x |
| Prefill, 256-token prompt | 133.48 tok/s | 123.93 tok/s | 0.93x |
| Prefill, 512-token prompt | 131.03 tok/s | 110.01 tok/s | 0.84x |
| Decode at context 11 | 220.64 ms/token | 80.10 ms/token | 2.75x |
| Decode at context 64 | 552.36 ms/token | 81.29 ms/token | 6.80x |
| Decode at context 128 | 997.11 ms/token | 79.54 ms/token | 12.54x |
| Decode at context 256 | 1972.24 ms/token | 91.99 ms/token | 21.44x |
| Decode at context 512 | 3975.96 ms/token | 79.72 ms/token | 49.87x |
| Generation, 128 tokens: decode | 1.51 tok/s | 12.33 tok/s | 8.14x |
| Generation, 128 tokens: total time | 84.15 s | 10.62 s | 7.93x |
| Sampling step | 16.24 ms | 17.73 ms | 0.92x |
| Prefill 128: Q, K, V, O projections (BLAS) | 115.23 ms | 133.12 ms | 0.87x |
| Prefill 128: RoPE + attention scores + weighted sum | 68.43 ms | 78.92 ms | 0.87x |
| Prefill 128: MLP gate, up, down projections (BLAS) | 818.77 ms | 930.87 ms | 0.88x |
| Prefill 128: SiLU + elementwise product | 35.66 ms | 41.59 ms | 0.86x |
| Prefill 128: LM head (BLAS) | 18.52 ms | 21.13 ms | 0.88x |
| Prefill 128: RMSNorm, residual adds, embedding | 3.31 ms | 3.62 ms | 0.92x |
| Decode step at 128: Q, K, V, O projections (BLAS) | 118.44 ms | 7.41 ms | 15.99x |
| Decode step at 128: RoPE + attention scores + weighted sum | 68.85 ms | 1.21 ms | 56.69x |
| Decode step at 128: MLP gate, up, down projections (BLAS) | 846.95 ms | 51.00 ms | 16.61x |
| Decode step at 128: SiLU + elementwise product | 36.18 ms | 0.32 ms | 114.48x |
| Decode step at 128: LM head (BLAS) | 19.00 ms | 22.19 ms | 0.86x |
| Decode step at 128: RMSNorm, residual adds, embedding | 3.37 ms | 0.07 ms | 45.79x |
| Load time | 244.34 ms | 265.56 ms | 0.92x |
| First forward pass | 248.28 ms | 282.17 ms | 0.88x |
| Peak RSS | 2879.35 MiB | 2901.07 MiB | 0.99x |
| Private memory | 1930.86 MiB | 1952.86 MiB | 0.99x |
| Hardware: read bandwidth | 24.70 GB/s | 22.56 GB/s | 0.91x |
| Hardware: peak sgemm | 119.01 GFLOP/s | 110.68 GFLOP/s | 0.93x |

Above 1x is better, below 1x is worse. Differences smaller than the min-max spread of the runs are noise.

Greedy output: **identical** to the previous run.
