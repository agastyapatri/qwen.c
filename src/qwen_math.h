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
-	DONE: ~Matrix-vector and matrix-matrix products with bias: y = W.X + b~
-	DONE:SiLU 
-	SwiGLU
-	DONE: RoPE 
-	Softmax
-	Scaled Dot Product Attention per head
-	argmax 
-	sampling
-	LM head is gemv against the tied embedding table, with no bias
-	Residual Add: x = x + y



*/
#pragma once
#include "qwen_utils.h"
#include "cblas.h"
#include <float.h>
#include <math.h>
#include <stdatomic.h>

#define QWEN_TRANS CblasTrans
#define QWEN_NO_TRANS CblasNoTrans




//	generating random 32 bit floats with xorshift64
static inline f32 randf32(u64 *restrict seed) {
	u64 x = *seed;
	x ^= x << 13;
	x ^= x >> 7;
	x ^= x << 17;
	*seed = x;
	return (x >> 40) * 0x1.0p-24f;
}

//	elementwise multiplication of two vectors
static inline void hadamard(const f32* restrict x, const f32* restrict y, f32* restrict out, const size_t n){
	for(size_t i = 0; i < n; i++)
		out[i] = x[i] * y[i];
}


/*
 *	ROOT MEAN SQUARED NORM OF A SINGLE VECTOR
 *
 *	x_i = ((x_i) / sqrtf(1/vec_dim * summation(x_j*x_j) + epsilon)) * w_i
 */
static inline void _rmsnorm(const f32 *restrict x, const f32 *restrict w, f32 *restrict out, f32 epsilon, size_t vec_dim){
	f32 norm = 0;
	for (size_t i = 0; i < vec_dim; i++)
		norm += x[i] * x[i];
	norm /= vec_dim;
	norm += epsilon;
	norm = sqrtf(norm);
	norm = 1.0f / norm;
	for (size_t i = 0; i < vec_dim; i++)
		out[i] = w[i] * (norm * x[i]);
}

void rmsnorm(const f32 *restrict x, const i32 seq_len, const f32 *restrict w, f32 *restrict out, f32 epsilon, size_t vec_dim);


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



/*
Residual Add kernel for qwen2.5-0.5B; wraps the cblas_axpy function.

This function calculates y = x + y;

-	n: number of elements to be added 
-	x: input buf 1 
-	y: output buf / input buf 2

The vectors are assumed to be contiguous, the strides for both vectors are set to 1.
*/
void axpy(const size_t n, const f32* restrict x, f32* restrict y);



/*
Dot product calculation; useful in calculating the attention scores. 
*/
f32 sdot(const i32 n, const f32* restrict x, const f32* restrict y);





/*
A single decoder block looks something like: 

--->[Attention sublayer]---> + --->[FFN Sublayer]----> + -- 
|___________________________^   |_____________________^

Each Attention Sublayer does the same set of steps. Consider "x" to be the input stream. 
x is read only WITHIN the attention and ffn sublayers. x is modified after each sublayer with a residual add. 

x = x + ATTENTION_SUBLAYER(x)
x = x + FFN_SUBLAYER(x)


----ATTENTION_SUBLAYER BEGINS----
1.	RMSNorm on the input, h = rmsnorm(x). Every subsequent calculation within the attention sublayer is going to happen on h
2.	Q, K, V projections: q = gemm(x, wq_transpose), k = gemm(x, wk_transpose), v = gemm(x, wv_transpose)
3.	Rotary Position Embeddings: rope(q), rope(k)
4.	write k and v to the KV cache 
5.	calculate scores per query head 
6.	h = softmax(h) over the sequence length: every row must add up to 1.0 in this stage of h 
7.	weighted sum of values: h = h + v from the KV cache 
8.	concatenate the 14 heads 
9.	calculate the output projections: o = gemm(h, wo_transpose)
----ATTENTION SUBLAYER ENDS----- 

	Residual addition: x = h + x

----FFN SUBLAYER BEGINS----
1.	h = rmsnorm(x)
2. 	g = gemm(h, w_gate_transpose), u = gemm(h, w_up_transpose)
3.	a = SiLU(g) x u
4.	down = gemm(a, w_down_transpose)
----FFN SUBLAYER ENDS----

	Residual addition: x = h + x

OUTPUT OF DECODER BLOCK := x

*/




/*
THE SIGMOID LINEAR UNIT ACTIVATION. 

this function operates in-place

f32* restrict x: the input that is modified
size_t n       : the length of the vector
*/
static inline void silu(f32* x, const size_t n){
	for(size_t i = 0 ; i < n; i++)
		x[i] = x[i] / (1 + expf(-x[i]));
}



/*
SWISH GATED LINEAR UNIT ACTIVATION

this function operates in-place

f32* restrict x: the input that is modified
f32* restrict w_gate:  gate projection weight
f32* restrict w_up:    up projection weight
f32* restrict w_down:  down projection weight
size_t n       : the length of the vector
*/
void swiglu(const f32* restrict w_gate, const f32* restrict w_up, const f32* restrict w_down, const size_t n); 



/*
ROTARY POSITIONAL EMBEDDIGS; APPLIED ON THE QUERY AND KEY MATRICES FOR A SEQUENCE OF TOKENS. 

This function is called after the q, k, v projections are calculated. 

Consider the query projection: q = [seq_len, 896] => [seq_len, 14 * 64] -> 896 = num_heads * q_head_dim 

The 64 dim query head is split into 32 pairs, with each pair being treated like a 2D point. 
In pair i, the piont at position m is rotated by an angle = pow(ROPE_THETA, -i/32) = pow(1e6, -i/32)
for two pairs i, i+1: 
	-> the difference in the amount of rotation is pow(1e6, -(i+1)/32) - pow(1e6, -i/32) 
	-> factoring, the difference becomes: pow(1e6, -(i+1)/32)*(1 - pow(1e6, 1/32))


Attention scores are dot products of q and k. RoPE rotates q and k by angles proportional to their positions. Since a dot product depends on the angle between the vectors, the score ends up depending on how apart the tokens are, not on where they sit. That gives the model relative positional information on top of the content information of the positions.

1.	Split the 896 query floats into 14 x 64 sections. View only.

q = [q0, q1 ....... q63, q64.......q127, ...., q831......q895]
     ^head_0             ^head1                ^head13

2.	Inside one head, form 32 pairs. Pair the float q_i with q_i+32 for all i.
	Pairs look like: (q0, q32), (q1, q33), (q2, q34) ..... (q31, q63)

3.	Rotate each pair by its own angle. For a token at position I:

	omega_i = 1e6^(-2i/64)
	angle = I * omega_i

	q[i] = q[i]*cos(angle) - q[i + 32]*sin(angle)
	q[i+32] = q[i]*sin(angle) + q[i + 32]*cos(angle)
	



*/



/*
Inplace RoPE on a single vector


*/
void _rope(f32* vec, const size_t vec_dim, const size_t n_heads,const f32 theta, const i32 pos);



/*
Rotating an entire sequence of embeddings 
-	vec: [num_pos x vec_dim]
-	num_pos: the sequence length 
-	vec_dim: embedding dimension
-	n_heads: num_kv_heads / num_q_heads 
-	theta: rope_theta
*/
void rope(f32* vec, const i32 start_pos, const size_t num_pos, const size_t vec_dim, const size_t n_heads, const f32 theta);




/*
Softmax transformation of a single vector
*/
static inline void softmax(f32* x, const size_t n){
	f32 denom = 0; 
	f32 max = -FLT_MAX;
	for(size_t i = 0; i < n; i++){
		if(max < x[i])
			max = x[i];
	}
	for(size_t i = 0; i < n; i++){
		x[i] =expf(x[i] - max); 
		denom += x[i];
	}
	denom = 1.0f / denom;
	for(size_t i = 0; i < n; i++)
		x[i] = x[i] * denom;
}



/*
Calculating the attention scores of a certain position in a token sequence 

Grouped-query attention is an attention mechanism for transformer models that divides the query heads into groups 
so each group shares a single set of key and value heads. 

nqh = number of query heads = 14 
nkh = numbe of k heads = 2 
p = current position in the token sequence 
dim_h = dimensionality of each head of the query and key vectors = 64. 

query head (0 - 6) <-> key head (0)
query head (7 - 13) <-> key head (1)

Remember that all these numbers are simply ways in which the 896-dim q vector and 128-dim k vector are going to be indexed. 

the output of this function is going to be populated in run_state->attn_scores [num_attention_heads, seq_len, seq_len]


*/
void attention_scores(const f32* restrict q, const f32* restrict k, const i32 num_query_heads, const i32 num_kv_heads, const i32 head_dim, const i32 pos, f32* restrict attn_scores);















