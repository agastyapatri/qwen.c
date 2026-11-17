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

##  A note on this project's dependencies
I've tried to keep the dependencies as minimal as possible. I do still want this to be reasonably performant on my 4 year old laptop, and  unavoidably, I've had to rely on CBLAS. I've tested this inference lib on OpenBLAS and FLAME/BLIS; support for vendor-specific libs like MKL / Accelerate are not yet in the set of items to tackle. In the future, perhaps. 

-   OpenBLAS / FLAME. Any CBLAS with a `cblas.h` or a `cblas_<blas_func>` interface should work, but testing that is yet to be done.
-   `sse2neon.h` to enable cross-platform SIMD with 128 bit SSE instructions.


##  A note on assets used 
the qwen huggingface page has the following files that i've used: 
-   `config.json`
-   `tokenizer.json`
-   `tokenizer_config.json`
-   `model.safetensors`
Before running, make sure to run `get_assets.py` which will download the required data into `src/assets`. 














-   490M parameters 
-   32768 token context window

**Architecture details**: 
-   Rotary Position Embeddings (RoPE) for sequence ordering
-   SwiGLU activation functions in the feed forward blocks.
-   RMSNorm 
-   Grouped Query Attention 


##  What do I need to get done? 
-   Plain text -> qwen tokens 
-   qwen tokens -> plain text
-   qwen model architecture 
-   qwen weight loading 
-   qwen forward pass 
-   inference optimization: quantization, etc. 
-   all the math is going to be provided by `ggml.h` and `ggml.c`??



##  Notes on the `qwen2.5-0.5B` architecture
The core architecutre of both are the same; utilizing decoder-only transformer blocks with Grouped Query Attention, RoPE, SwiGlU activations and RMSNorm. 
The main difference between qwen-2 and qwen-2.5 is the expansion of the training dataset to 18T tokens from 8T. 
The performance of the newer model vastly improved on coding, math, instruction following and structured data generation.

### **qwen 2** 





##  References: 
1.  [Qwen2 Technical Report](https://arxiv.org/html/2407.10671v1) 
2.  [Qwen2.5 Technical Report](https://arxiv.org/pdf/2412.15115) 
3.  [Qwen2.5 huggingface repository](https://huggingface.co/Qwen/Qwen2.5-0.5B)
4.    



##  Implementing qwen in C
Karpathy's [`llama2.c`](https://github.com/karpathy/llama2.c) implements a full llama2 forward pass in about 700 lines of C. Qwen2.5-0.5B can fit on the RAM of any laptop for inference. 
CBLAS will do the heavy lifting. 

The architecture of the model is: 
```json 
{
  "architectures": [
    "Qwen2ForCausalLM"
  ],
  "attention_dropout": 0.0,
  "bos_token_id": 151643,
  "eos_token_id": 151643,
  "hidden_act": "silu",
  "hidden_size": 896,
  "initializer_range": 0.02,
  "intermediate_size": 4864,
  "max_position_embeddings": 32768,
  "max_window_layers": 24,
  "model_type": "qwen2",
  "num_attention_heads": 14,
  "num_hidden_layers": 24,
  "num_key_value_heads": 2,
  "rms_norm_eps": 1e-06,
  "rope_theta": 1000000.0,
  "sliding_window": 32768,
  "tie_word_embeddings": true,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.40.1",
  "use_cache": true,
  "use_mrope": false,
  "use_sliding_window": false,
  "vocab_size": 151936
}
```
From the original 2017 transformer architecture, here's what has changed: 
-   **Pre-norm with RMSNorm** 
-   **RoPE insetad of learned or sinusoidal position embeddings** 
-   **Grouped-Query Attention** 
-   **SwiGLU MLP** 
-   **No Biases, except in the Q, K, V projection**s
-   **KV cache.** 
The embedding table alone is ~136M parameters. 

### Roadmap, tentative
1.  **Build a python reference implementation** 
    -   Load the model with Huggingface `transformers`
    -   Run a fixed short prompt
    -   Gather the ground truth: Dump the intermediate tensors (after the embedding, after each RMSNorm, Q/K/V, attention output, MLP output, final logits.) 
    
    Use these tensors to debug + test the C output. 

2.  **Convert the weights** 
    -   Option 1: read the safetensors in python and dump them into a single flat f32 binary which can be mmaped in C during runtime. 
    -   Option 2: Parse safetensors directly in C. The format is just an 8 byte length, a JSON header and raw tensor bytes. Converting `bf16` to `f32` is a 16 bit left shift into a `uint32_t`

    Either way, `mmap` the file instead of reading the entire thing into memory.

3.  **Write the forward pass for a single token:** Have it take a token ID and a position and return the logits, writing to the KV cache along the way. 

4.  **Write the sampling and the generation loop** 

5.  **Feed token ids from python first** 

6.  **Write the tokenizer in C** 

7.  **Add the chat template** 

8.  **Optional extentions:** Batched Prefill, int8 quantization, multithreading in the attention heads. 


































