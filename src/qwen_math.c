#include "qwen_math.h"
#include "cblas.h"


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
	//	A single row is a matrix-vector product. OpenBLAS does not switch to sgemv by itself, and its one-row sgemm is slower
	if(M == 1 && TransA == QWEN_NO_TRANS && TransB == QWEN_TRANS){
		cblas_sgemv(CblasRowMajor, CblasNoTrans, N, K, 1.0f, B, ldb, A, 1, beta, C, 1);
		return;
	}
	cblas_sgemm(
		CblasRowMajor, TransA, TransB,
		M, N, K, 
		1.0f, A, lda, 
		B, ldb, 
		beta, C, ldc);
}



void axpy(const size_t n, const f32* restrict x, f32* restrict y){
	cblas_saxpy(n, 1.0f, x, 1, y, 1);
}

f32 sdot(const i32 n, const f32* restrict x, const f32* restrict y){
	return cblas_sdot(n, x, 1, y, 1);
}

void _rope(f32* vec, const size_t vec_dim, const size_t n_heads,const f32 theta, const i32 pos){
	const size_t head_size = vec_dim / n_heads;
	const size_t n_pairs   = head_size / 2;
	const f64 exponent = -2.0 / head_size;
	for(size_t i = 0; i < n_heads; i++){
		for(size_t j = 0; j < n_pairs; j++){
			f64 omega = pos * pow(theta, j*exponent);
			f32 cos_omega = cos(omega);
			f32 sin_omega = sin(omega);
			f32 x = *(vec + i*head_size + j);
			f32 y = *(vec + i*head_size + j + n_pairs);
			*(vec + i*head_size + j)      = x * cos_omega - y * sin_omega;  
			*(vec + i*head_size + j + n_pairs) = x * sin_omega + y * cos_omega;
		}
	}
}


void rope(f32* vec, const i32 start_pos, const size_t num_pos, const size_t vec_dim, const size_t n_heads, const f32 theta){
	for(size_t i = 0; i < num_pos; i++){
		_rope(vec + i*vec_dim, vec_dim, n_heads, theta, i + start_pos);
	}
}






void rmsnorm(const f32 *restrict x, const i32 seq_len, const f32 *restrict w, f32 *restrict out, f32 epsilon, size_t vec_dim){
	for(i32 i = 0; i < seq_len; i++){
		_rmsnorm((x + i * vec_dim), w, (out + i * vec_dim), epsilon, vec_dim);
	}
} 



void gemv(
	const CBLAS_TRANSPOSE TransA, const i32 M, const i32 N, const f32* restrict A, const i32 lda, const f32* restrict x, f32* restrict out){
	cblas_sgemv(CblasRowMajor, TransA, M, N, 1.0f, A, lda, x, 1, 0.0f, out, 1);

} 
