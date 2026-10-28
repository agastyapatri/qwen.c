This is a from-scratch implementation of `alibaba/qwen2.5-0.5B` in C17.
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



##  Notes on the `qwen2.5-0.5B` architecture





##  References: 
1.  [Qwen2 Technical Report](https://arxiv.org/html/2407.10671v1) 
2.  [Qwen2.5 Technical Report](https://arxiv.org/pdf/2412.15115) 
3.  [Qwen2.5 huggingface repository](https://huggingface.co/Qwen/Qwen2.5-0.5B)
4.  
