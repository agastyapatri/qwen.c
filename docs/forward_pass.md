#   Structuring the forward pass of a LLM inference engine
The `qwen.c` engine has two kinds of memory: 
-   **Weights:** read only memory which is reused for computation. They are `mmap`ed, converted once at startup, and never ever written to. 
-   **Run state**: is a mutable and small organiztation different from the KV cache. It contains the intermediate tensors of the forward pass of each token. It is overwritten for every single token / forward call.

Keeping them in separate structs means `forward(weights, state, token, pos)` makes it clear what changed and what didn't.

Every buffer size is fixed by the model config; nothing needs to be dynamic. A single set of scratch buffers can serve every layer.



```c
typedef struct {
    f32* x;      // hidden_size             
    f32* xb;     // hidden_sizej
    f32* q;      // hidden_size
    f32* k;      // num_kv_heads * 2
    f32* v;      // num_kv_heads * 2
    f32* att;    // num_attention_heads * max_seq               
    f32* hb;     // 4864                
    f32* hb2;    // 4864     
    f32* logits; // 151936           
} QWEN_RUN_STATE;


```




`struct QWEN` 





