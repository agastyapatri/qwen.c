/*
qwen_math.h is a stb-style header only library for kernels that will be 
used for the qwen forward pass. This library is not to be used by user-facing code.

All the functions here operate directly on f32 buffers, not structs.

1.	token embedding lookup; write a fast lookup function that converts {id1, id2, id3, ... } -> {{emb1. ... }, {emb2......}, {emb3....}, {emb4....}}
2.	



TODOS: 
-	figure out all the math that is needed from the qwen2.5 forward pass 
-	figure out how to best use CBLAS matmul and matvecmul: wrapping in another function? how to ensure that the restrict keyword is being used? 
-	How do I do the RMSNorm
-	How do I do the Q, K, V projections? 

 
 
 
 
 
 */ 
