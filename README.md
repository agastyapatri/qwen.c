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
1.  Build the supporting infra: 
    -   DONE: ~CLI utility for inference parameters~
    -   DONE: ~Custom arena allocator~ 
    -   `model.safetensors` reader 
    -   Testing harness against the data collected from pytorch 

2.  `qwen2.5-0.5B` forward pass: 
    -   Focus on correctness over performance 
    -   Benchmark the performance of the current forward pass to establish baseline.

3.  Improvements: 
    -   Add KV cache 
    -   Quantization 
    -   Rewrite the slowest kernels in CUDA
    -   Add batching for multiple requests





I'm looking for a role where I experience a tight feedback loop between my work and it's impact. I enjoy solving tough problems where I can draw upon all of my facets to get the job done. 




