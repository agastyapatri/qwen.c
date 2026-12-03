/*
MATH KERNELS THAT LAY THE FOUNDATION OF THE FORWARD PASS IN QWEN


This is what is being targeted:

typedef struct {
	f32* x;      // hidden_size
	f32* xb;     // hidden_sizej
	f32* q;      // hidden_size
	f32* k;      // num_kv_heads * 64
	f32* v;      // num_kv_heads * 64
	f32* att;    // num_attention_heads * max_seq
	f32* hb;     // 4864
	f32* hb2;    // 4864
	f32* logits; // 151936
} QWEN_RUN_STATE;

for instance, the first step in any decoder block is going to be RMSNorm.

QWEN_RUN_STATE state;
rmsnorm(state.x, layer[i]->attn_norm, state.xb, RMS_NORM_EPS, HIDDEN_SIZE);




TODOS (3/12/26):
-	Matrix-vector and matrix-matrix products with bias: y = W.X + b
-	LM head is gemv against the tied embedding table, with no bias
-	Residual Add: x = x + y
-	SiLU and SwiGLU
-	RoPE 
-	Softmax
-	Scaled Dot Product Attention per head
-	argmax 
-	sampling







*/
#pragma once
#include "qwen_utils.h"
#include "cblas.h"

//	generating random 32 bit floats with xorshift64
static inline f32 randf32(u64 *restrict seed) {
	u64 x = *seed;
	x ^= x << 13;
	x ^= x >> 7;
	x ^= x << 17;
	*seed = x;
	return (x >> 40) * 0x1.0p-24f;
}

/*
 *	ROOT MEAN SQUARED NORM OF A SINGLE VECTOR
 *
 *	x_i = ((x_i) / sqrtf(1/vec_dim * summation(x_j*x_j) + epsilon)) * w_i
 */
void rmsnorm(const f32 *restrict x, const f32 *restrict w, f32 *restrict out,
			 f32 epsilon, size_t vec_dim);

/*
 *	TOKEN-EMBEDDING LOOKUP FUNCTION: TOKEN_IDS (1, seq_len) -> TOKEN_EMBEDDINGS (seq_len, HIDDEN_SIZE)
 *
	-	const f32* restrict tok_emb: token embedding table; [vocab_size, embedding_dim] 
	-	const i32* restrict tokens: sequence of tokens: [1, seq_len]
	-	f32* restrict out: output vector: [seq_len, embedding_dim]
	-	const size_t seq_len 
	-	const size_t emb_dim
 */
void embed_tokens(const f32* restrict tok_emb, const i32* restrict tokens, f32* restrict out, const size_t seq_len, const size_t emb_dim);




/*
Matrix Multiplication kernel for qwen2.5-0.5B. This function also includes an optional bias addition,
which the Q, K, V heads require. This will also be used for the LM head operation, in which f32* bias = nullptr
will mean that there is no bias to be added.


-	TransA: Transpose Operation for A 
-	TransB: Transpose Operation for B 
-	M: Number of rows in A and c 
-	N: Number of columns in B and C 
-	K: Shared dimension b/w A and B 
-	A: Input Matrix of shape (M, K)
-	lda: stride of A 
-	B: Input Matrix of shape (K, N)
-	ldb: stride of B
-	C: Output Matrix of shape (M, N)
-	ldc: stride of C
-	bias: bias vector of shape (1, N)

Setting the leading dimension of A, B, C depending on the transpose arguments:
-	if (TransA, TransB) = cblasnotrans, cblasnotrans: (M, K)x(K, N): lda = K, ldb = N, ldc = N
-	if (TransA, TransB) = cblastrans, cblasnotrans  : (K, M)x(K, N): lda = M, ldb = N, ldc = N
-	if (TransA, TransB) = cblastrans, cblastrans    : (K, M)x(N, K): lda = M, ldb = K, ldc = N
-	if (TransA, TransB) = cblasnotrans, cblastrans  : (M, K)x(N, K): lda = K, ldb = K, ldc = N

*/
void gemm(
	const CBLAS_TRANSPOSE TransA, 
	const CBLAS_TRANSPOSE TransB, 
	const i32 M, const i32 N, const i32 K, 
	const f32* restrict A, const i32 lda, 
	const f32* restrict B, const i32 ldb, 
	f32* restrict C, const i32 ldc, 
	const f32* restrict bias
);




