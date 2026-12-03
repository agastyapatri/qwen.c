#include "qwen_math.h"
#include <math.h>

void rmsnorm(const f32 *restrict x, const f32 *restrict w, f32 *restrict out,
             f32 epsilon, size_t vec_dim) {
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

void embed_tokens(const f32* restrict tok_emb, const i32* restrict tokens, f32* restrict out, const size_t seq_len, const size_t emb_dim){
	for(size_t i = 0; i < seq_len; i++){
		size_t tok_offset = tokens[i]*emb_dim;
		size_t out_offset = i*emb_dim;
		for(size_t j = 0; j < emb_dim; j++){
			out[out_offset + j] = tok_emb[tok_offset + j];
		}
	}
}
