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
    -   UNDERWAY: `model.safetensors` reader 
    -   Testing harness against the data collected from pytorch 

2.  Phase 2: `qwen2.5-0.5B` forward pass
    -   Focus on correctness over performance 
    -   Benchmark the performance of the current forward pass to establish baseline.

3.  Phase 3: Improvements 
    -   Add KV cache 
    -   Quantization 
    -   Rewrite the slowest kernels in CUDA
    -   Add batching for multiple requests


##  LOADING WEIGHTS 
Weight loading is three separate jobs. 
1.  **Describe**: Parse the JSON header of the `safetensors` into a table of facts about each tensor: name, dtype, shape, where the bytes are. No model knowledge and no allocation of weight memory
2.  **Bind**: Decide which tensor goes in which slot of the model struct. 
3.  **Materialize**: Get an arena buffer for that slot and convert the bf16 bytes from the mmap into fp32


