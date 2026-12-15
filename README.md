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
This is a from-scratch implementation of `alibaba/qwen2.5-0.5B` inference in C23, meant to be an educational project.  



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
        -	~RoPE~ 
        -	~Softmax~
        -	Scaled Dot Product Attention per head
        -	argmax 
        -	sampling
    -   UNDERWAY: QWEN FORWARD PASS: route every component of the model together, make sure to measure the forward pass with pytorch every step of the way
    -   Focus on correctness over performance 
    -   Benchmark the performance of the current forward pass to establish baseline.


As of 14th December 2026, here is what is left to be done: 
1.  **Finish the `f32` forward pass:** 
    -   Attention, SDPA per head, A Causal Mask, Softmax, Weighted sum of V
    -   Output Projection `wo`, then residual add 
    -   MLP-Sublayer
    -   LM head 
    -   Compare each layer output to the reference pytorch tensors 
2.  **Sampling:** 
    -   `argmax` first 
    -   temperature, top-p and top-k 
    -   get one output token for "Hello"
3.  **Generation Loop:**
    -   A KV Cache
    -   Position offset for RoPE 
    -   Decode loop
4.  **Optimization:**
    -   SIMD 
    -   Multithreading 
    -   zero copy weights from the `mmap`ed file
    -   huge page / reducing page faults
5.  **Quantization**, followed by the C tokenizer and ChatML template



















