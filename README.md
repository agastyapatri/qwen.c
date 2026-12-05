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
    -   QWEN FORWARD PASS: route every component of the model together, make sure to measure the forward pass with pytorch every step of the way
    -   Focus on correctness over performance 
    -   Benchmark the performance of the current forward pass to establish baseline.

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






















