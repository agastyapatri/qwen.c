# qwen.c benchmark: openmp-4t

- **Date:** 2026-12-28 06:49:18
- **Commit:** a9da052
- **CPU:** 12th Gen Intel(R) Core(TM) i5-1240P, governor: powersave
- **BLAS:** OpenBLAS 0.3.34 DYNAMIC_ARCH NO_AFFINITY USE_OPENMP Haswell MAX_THREADS=128
- **Compiler:** Clang 23.1.8 (Fedora 23.1.8-2.fc45)
- **Threads:** 16
- **Repetitions:** 5. Values are medians, with (min - max)

## Speed by context length

| Prompt tokens | TTFT (ms) | Prefill (tok/s) | Prefill, % of sgemm peak | Decode (ms/token) | Decode (tok/s) | Decode, % of ceiling |
|---:|---:|---:|---:|---:|---:|---:|
| 11 | 153.5 (106.3 - 215.7) | 71.74 | 14% | 44.1 (43.4 - 48.7) | 22.66 | 82% |
| 64 | 396.9 (324.9 - 477.8) | 161.30 | 31% | 45.3 (43.6 - 45.6) | 22.08 | 80% |
| 128 | 526.3 (502.7 - 598.6) | 243.30 | 46% | 44.2 (42.7 - 51.2) | 22.63 | 81% |
| 256 | 801.3 (784.5 - 820.3) | 319.55 | 61% | 44.7 (43.9 - 48.8) | 22.39 | 81% |
| 512 | 1598.5 (1557.3 - 1669.9) | 320.33 | 61% | 49.5 (48.6 - 51.9) | 20.21 | 73% |

## Generation: 11 prompt tokens + 128 generated, greedy

Repetitions: 3.

| Metric | Value |
|---|---:|
| TTFT | 196.5 ms (157.0 - 255.9) |
| Decode | 22.98 tok/s (22.86 - 23.57) |
| Total time | 5.71 s (5.58 - 5.78) |
| One sampling step (temp 0.9, top-k 40, top-p 0.9), not included above | 0.14 ms |

Token hash: `97332527db82e223`. First tokens: 13 5209 4226 279 2701 4755 13 576 11253 1265 387 304 279 1352 315 264

## Where the time goes, context 128

| Part | Prefill (ms) | Share | One decode step (ms) | Share |
|---|---:|---:|---:|---:|
| Q, K, V, O projections (BLAS) | 75.03 | 14.5% | 5.83 | 12.8% |
| RoPE + attention scores + weighted sum | 52.65 | 10.2% | 2.09 | 4.6% |
| MLP gate, up, down projections (BLAS) | 331.82 | 64.3% | 25.26 | 55.3% |
| SiLU + elementwise product | 24.65 | 4.8% | 2.37 | 5.2% |
| LM head (BLAS) | 9.93 | 1.9% | 10.01 | 21.9% |
| RMSNorm, residual adds, embedding | 21.98 | 4.3% | 0.13 | 0.3% |

## Memory and load time

| Metric | Value |
|---|---:|
| Load time, file in the page cache | 233 ms |
| First forward pass after loading, 11 tokens | 270 ms |
| Peak RSS | 2910 MiB |
| RSS after loading | 2841 MiB |
| RSS after the benchmark | 2910 MiB |
| - private memory: weights, buffers | 1959 MiB |
| - file pages: mmaped safetensors, libraries | 951 MiB |
| Arena, peak | 1961 MiB |

## Hardware limits, 16 threads

| Metric | Value |
|---|---:|
| Memory read bandwidth | 54.9 GB/s |
| Weights read per token | 1.98 GB |
| Decode ceiling: bandwidth / weights | 27.8 tok/s |
| Peak sgemm | 377.2 GFLOP/s |

## Before and after: kv-cache → openmp-4t

**Different thread counts:** 1 before, 16 now.

| Metric | Before | After | Improvement |
|---|---:|---:|---:|
| TTFT, 11-token prompt | 274.78 ms | 153.52 ms | 1.79x |
| TTFT, 64-token prompt | 592.10 ms | 396.94 ms | 1.49x |
| TTFT, 128-token prompt | 1074.29 ms | 526.33 ms | 2.04x |
| TTFT, 256-token prompt | 2065.85 ms | 801.30 ms | 2.58x |
| TTFT, 512-token prompt | 4654.28 ms | 1598.52 ms | 2.91x |
| Prefill, 11-token prompt | 40.05 tok/s | 71.74 tok/s | 1.79x |
| Prefill, 64-token prompt | 108.12 tok/s | 161.30 tok/s | 1.49x |
| Prefill, 128-token prompt | 119.16 tok/s | 243.30 tok/s | 2.04x |
| Prefill, 256-token prompt | 123.93 tok/s | 319.55 tok/s | 2.58x |
| Prefill, 512-token prompt | 110.01 tok/s | 320.33 tok/s | 2.91x |
| Decode at context 11 | 80.10 ms/token | 44.14 ms/token | 1.81x |
| Decode at context 64 | 81.29 ms/token | 45.28 ms/token | 1.80x |
| Decode at context 128 | 79.54 ms/token | 44.19 ms/token | 1.80x |
| Decode at context 256 | 91.99 ms/token | 44.65 ms/token | 2.06x |
| Decode at context 512 | 79.72 ms/token | 49.47 ms/token | 1.61x |
| Generation, 128 tokens: decode | 12.33 tok/s | 22.98 tok/s | 1.86x |
| Generation, 128 tokens: total time | 10.62 s | 5.71 s | 1.86x |
| Sampling step | 17.73 ms | 0.14 ms | 125.53x |
| Prefill 128: Q, K, V, O projections (BLAS) | 133.12 ms | 75.03 ms | 1.77x |
| Prefill 128: RoPE + attention scores + weighted sum | 78.92 ms | 52.65 ms | 1.50x |
| Prefill 128: MLP gate, up, down projections (BLAS) | 930.87 ms | 331.82 ms | 2.81x |
| Prefill 128: SiLU + elementwise product | 41.59 ms | 24.65 ms | 1.69x |
| Prefill 128: LM head (BLAS) | 21.13 ms | 9.93 ms | 2.13x |
| Prefill 128: RMSNorm, residual adds, embedding | 3.62 ms | 21.98 ms | 0.16x |
| Decode step at 128: Q, K, V, O projections (BLAS) | 7.41 ms | 5.83 ms | 1.27x |
| Decode step at 128: RoPE + attention scores + weighted sum | 1.21 ms | 2.09 ms | 0.58x |
| Decode step at 128: MLP gate, up, down projections (BLAS) | 51.00 ms | 25.26 ms | 2.02x |
| Decode step at 128: SiLU + elementwise product | 0.32 ms | 2.37 ms | 0.13x |
| Decode step at 128: LM head (BLAS) | 22.19 ms | 10.01 ms | 2.22x |
| Decode step at 128: RMSNorm, residual adds, embedding | 0.07 ms | 0.13 ms | 0.58x |
| Load time | 265.56 ms | 232.79 ms | 1.14x |
| First forward pass | 282.17 ms | 270.37 ms | 1.04x |
| Peak RSS | 2901.07 MiB | 2910.14 MiB | 1.00x |
| Private memory | 1952.86 MiB | 1959.39 MiB | 1.00x |
| Hardware: read bandwidth | 22.56 GB/s | 54.87 GB/s | 2.43x |
| Hardware: peak sgemm | 110.68 GFLOP/s | 377.23 GFLOP/s | 3.41x |

Above 1x is better, below 1x is worse. Differences smaller than the min-max spread of the runs are noise.

Greedy output: **identical** to the previous run.
