#include "qwen_math.h"
#include "cblas.h"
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


void gemm(
	const CBLAS_TRANSPOSE TransA, 
	const CBLAS_TRANSPOSE TransB, 
	const i32 M, const i32 N, const i32 K, 
	const f32* restrict A, const i32 lda, 
	const f32* restrict B, const i32 ldb, 
	f32* restrict C, const i32 ldc, 
	const f32* restrict bias){
	//	if bias is to be added, prefill each row of the output matrix with the bias elements, 
	//	then, cblas_sgemm will calculate C = matmul(A, B) + C.
	//
	//	if bias is not to be added, bias will be passed as a nullptr and beta = 0.0
	//	This branch reduces to C = matmul(A, B)
	f32 beta = bias ? 1.0f : 0.0f;
	if(bias){
		const i32 nbytes_hidden = sizeof(f32) * N;
		for(i32 i = 0; i < M; i++)
			memcpy((C + i*ldc), bias, nbytes_hidden);
	} 
	cblas_sgemm(
		CblasRowMajor, TransA, TransB,
		M, N, K, 
		1.0f, A, lda, 
		B, ldb, 
		beta, C, ldc);
}

