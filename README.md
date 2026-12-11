```
  ████████ █████ ███ █████  ██████  ████████       ██████ 
 ███▒▒███ ▒▒███ ▒███▒▒███  ███▒▒███▒▒███▒▒███     ███▒▒███
▒███ ▒███  ▒███ ▒███ ▒███ ▒███████  ▒███ ▒███    ▒███ ▒▒▒ 
▒███ ▒███  ▒▒███████████  ▒███▒▒▒   ▒███ ▒███    ▒███  ███
▒▒███████   ▒▒████▒████   ▒▒██████  ████ █████ ██▒▒██████ 
 ▒▒▒▒▒███    ▒▒▒▒ ▒▒▒▒     ▒▒▒▒▒▒  ▒▒▒▒ ▒▒▒▒▒ ▒▒  ▒▒▒▒▒▒  
     ▒███                                                 
     █████                                                
    ▒▒▒▒▒                                                 
```
This is a from-scratch implementation of `alibaba/qwen2.5-0.5B` inference in C23. 



#   Order of operations 
1.  Phase 1: Infrastructure
    -   DONE: ~CLI utility for inference parameters~
    -   DONE: ~Custom arena allocator~ 
    -   DONE: ~`model.safetensors` reader~
    -   DONE, KINDA: ~Testing harness against the data collected from pytorch~

2.  Phase 2: `qwen2.5-0.5B` forward pass
    -   DONE: ~`struct QWEN_RUN_STATE`: Contains the intermediate tensors during every step of the forward pass~
    -   UNDERWAY: Math kernels: write out all the transformations that the `QWEN_RUN_STATE` tensors will be going through
        -	Matrix-vector and matrix-matrix products with bias: y = W.X + b
        -	LM head is gemv against the tied embedding table, with no bias
        -	Residual Add: x = x + y
        -	SiLU and SwiGLU
        -	RoPE 
        -	Softmax
        -	Scaled Dot Product Attention per head
        -	argmax 
        -	sampling
    -   UNDERWAY: QWEN FORWARD PASS: route every component of the model together, make sure to measure the forward pass with pytorch every step of the way
    -   Focus on correctness over performance 
    -   Benchmark the performance of the current forward pass to establish baseline.

<!-- finish the model forward pass - make sure that the output is correct as compared to the reference tensors collected from pytorch -->
<!-- for the input "Hello" (token_id 9707) get an output token, which means implementing a sampling strategy -->
<!-- implement the generation strategy - the project must be restructured to that goal. "Hello" -> model -> "Hello! ...", which means KV cache and other things. -->
<!-- Optimization. SIMD wherever possible / necessary. Multithreading wherever possible / necessary. Change the weight loading scheme into one where the data is not being copied from the model.safetensors, but being read directly and being operated upon. This will save about (1.8 GiB) of copied memory. -->
<!-- Quantization. Read about it. -->

3.  Phase 3: Improvements 
    -   Re-write the weight loading util; do some reading on what `llama.cpp` does.
    -   Add KV cache 
    -   Quantization 
    -   Rewrite the slowest kernels in CUDA
    -   Add batching for multiple requests


```text 
Each decoder block: 

--->[Attention sublayer]---> + --->[MLP Sublayer]----> + -- 
|___________________________^   |_____________________^

Each Attention Sublayer does the same set of steps: 



```













##  Things to be done that cannot be forgotten
1.  Right now, `gemm` is used for both matmul and matvecmul. Eventually, `gemv` will need to be added for decode. 
2.  






















