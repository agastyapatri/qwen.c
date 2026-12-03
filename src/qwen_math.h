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




TODOS:
-	figure out all the math that is needed from the qwen2.5 forward pass
-	figure out how to best use CBLAS matmul and matvecmul: wrapping in
another function? how to ensure that the restrict keyword is being used? -
How do I do the Q, K, V projections?
*/
#pragma once
#include "qwen_utils.h"
// #include "cblas.h"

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
 *	TOKEN_IDS (1, seq_len) -> TOKEN_EMBEDDINGS (seq_len, HIDDEN_SIZE)
 *
	-	const f32* restrict tok_emb: token embedding table; [vocab_size, embedding_dim] 
	-	const i32* restrict tokens: sequence of tokens: [1, seq_len]
	-	f32* restrict out: output vector: [seq_len, embedding_dim]
	-	const size_t seq_len 
	-	const size_t emb_dim
 */
void embed_tokens(const f32* restrict tok_emb, const i32* restrict tokens, f32* restrict out, const size_t seq_len, const size_t emb_dim);

