#   Order of operations for getting `qwen2.5-0.5B` inference working

##  1.  `Safetensors` Loader
-   Understand the `safetensors` file layout. Offsets count from the end of the header, not the start of the file.
-   mmap the file. `bf16->f32` is simply "put the 16 bits in the top half of a u32". No rounding is involved and the precision is matched exactly.

##  2.  Model state and memory layout
-   A config struct, a weights struct holding pointers into the mmaped buffers, and a run-state struct with activation scratch buffers allocated once up front.
-   Decide on the KV cache layout now, even though it is going to be used later: `[layer][kv_head][pos][head_dim]`


##  3.  Comparison Utility 
-   Load the reference tensors by name, compare it with the buffer, and report max absolute error, relative L2 error, cosine similarity and the index of the worst performing element
-   Prefer relative metrics: qwen2.5 has a very few large outlier channels in the absolute residual stream, so a fixed absolute tolerance will be wrong at small layers or large ones. 
-   Make it a pass/fail harness that can be run after every change that is made, including for the phase 2 quantization + optimization effort. Quantized ops will expectedly have a higher error, but it should be within a margin of error. 

##  4.  Ops in isolation, checked against reference I/O
-   Embedding Lookup: compare against hidden states 
-   RMSNorm: `x . rsqrt(mean(x*x) + epsilon) . w` with `epsilon = 1e-6`
-   Linear + Bias: Pytorch weights are `[shape_out, shape_in]`




