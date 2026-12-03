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
    -   Testing harness against the data collected from pytorch

2.  Phase 2: `qwen2.5-0.5B` forward pass
    -   `struct QWEN_RUN_STATE`: the working memory of the forward pass. Every intermediate value of one token's forward pass needs: allocated once at startup and reused for every token. 
    -   Focus on correctness over performance 
    -   Benchmark the performance of the current forward pass to establish baseline.

3.  Phase 3: Improvements 
    -   Re-write the weight loading util; do some reading on what `llama.cpp` does.
    -   Add KV cache 
    -   Quantization 
    -   Rewrite the slowest kernels in CUDA
    -   Add batching for multiple requests


##  LOADING WEIGHTS 
Weight loading is three separate jobs. 
1.  **Describe**: Parse the JSON header of the `safetensors` into a table of facts about each tensor: name, dtype, shape, where the bytes are. No model knowledge and no allocation of weight memory
2.  **Bind**: Decide which tensor goes in which slot of the model struct. 
3.  **Materialize**: Get an arena buffer for that slot and convert the bf16 bytes from the mmap into fp32



### `qwen2.5-0.5B` forward pass 
1.  **Token Embedding**: index the input token ids of shape (1, sequence_length) into the embedding table 
    -   **Output**: A hidden state tensor of shape (1, sequence_length, 896)

2.  **Transformer Decoder Blocks**: Each layer $l \in \{1...24\}$ applies pre-normalization with residual connections
    -   Pre-Attention RMSNorm  
    -   QKV Projections with Bias 
3.  **Rotary Positional Embeddings (RoPE)**: Applied directly to the QKV vectors to inject relative token positions 
4.  **Grouped-Query Attention (GQA):** Each of the 2 KV heads is broadcast across 7 query heads. SDPA runs with a causal mask so tokens only attend to earlier positions 
5.  **Output Projection and Residual:**  The concatenated attention heads pass through the bias free output projection and add back to $H_{l-1}$
6.  **Pre-NLP RMSNorm**: Normalizes the post attention hidden state 
7.  **SwiGLU Feed Forward Network**: Uses three bias-free linear layers: 
    -   Gate and Up Projections 
    -   Activation: $SiLU(Gate) hadamard Up$
    -   Down Projection: Projecsts (B, S, 4684) -> (B, S, 896) and adds back to the residual stream


