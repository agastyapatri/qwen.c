#include "qwen.h"
#include <stdlib.h>
#define QWEN_MATH_IMPLEMENTATION
#include "qwen_math.h"
#include <assert.h>
#define QWEN_UTILS_IMPLEMENTATION

#include "qwen_utils.h"
static constexpr size_t ARENA_SIZE = 5 * MiB;
// static constexpr size_t PROMPT_MAX_LEN = 128;
u64 RAND_SEED = 100;
static constexpr size_t VEC_DIM = 896;
static constexpr size_t K_DIM = 128; 
static constexpr size_t V_DIM = 128; 

/*
The workflow should be: 
	-	init the arena 
	-	allocate the memory
*/


//	helper to return a vector of randomized f32s
f32* vf32_rand(QWEN_ARENA* arena, size_t vec_dim){
	f32* out;
	QWEN_STATUS status = qwen_arena_alloc_f32(arena, &out, vec_dim);
	if(status != QWEN_OK){
		out = nullptr; 
		return out;
	}
	for(size_t i = 0; i < vec_dim; i++)
		out[i] = randf32(&RAND_SEED);
	return out;
}

f32* vf32_ones(QWEN_ARENA* arena, size_t vec_dim){
	f32* out;
	QWEN_STATUS status = qwen_arena_alloc_f32(arena, &out, vec_dim);
	if(status != QWEN_OK){
		out = nullptr; 
		return out;
	}
	for(size_t i = 0; i < vec_dim; i++)
		out[i] = 1;
	return out;
}




void print_vector(f32* vec, size_t num){
	printf("[");
	for(size_t i = 0; i < num; i++)
		printf("%.6f ", vec[i]);
	printf("]\n");
}






int main(){
	QWEN_ARENA arena = {};
	QWEN_STATUS status = qwen_arena_init(&arena, ARENA_SIZE);
	if(status != QWEN_OK)	QWEN_FAIL(status, "arena init failed");


	//	TEST DATA: vector of floats; [1, VEC_DIM];
	f32* emb_table = vf32_rand(&arena, 100 * VEC_DIM);
	const i32 tokens[5] = {7,3,1,8,9};
	const size_t seq_len = sizeof(tokens) / sizeof(f32);
	f32* X = vf32_rand(&arena, seq_len * VEC_DIM);	// [5, 896]
	f32* H = vf32_rand(&arena, seq_len * VEC_DIM);	// [5, 896] -> this is the scratch buffer
	f32* w_norm = vf32_rand(&arena, VEC_DIM);	    // [1, 896] -> pre-attention rmsnorm weight vector
	embed_tokens(emb_table, tokens, X, seq_len, HIDDEN_SIZE); // tokens converted to vector embeddings: [5, 896]
	memcpy(H, X, seq_len * VEC_DIM * sizeof(f32)); // scratch buffer is populated; H = X
	//	1.	H = RMSNORM(X)
	for(size_t i = 0; i < seq_len; i++){
		rmsnorm((X + i*VEC_DIM), w_norm, (H + i*VEC_DIM), RMS_NORM_EPS, VEC_DIM);
	}

	f32* vec = vf32_ones(&arena, VEC_DIM);
	f32* out = vf32_ones(&arena, VEC_DIM); 
	rope(vec, VEC_DIM, NUM_ATTENTION_HEADS,ROPE_THETA, 1);
	for(size_t i = 0; i < VEC_DIM; i++)
		printf("%f ", vec[i]);

















	status = qwen_arena_destroy(&arena);
	if(status != QWEN_OK)	QWEN_FAIL(status, "arena release failed");
	return EXIT_SUCCESS;
}


//	SCRATCH
// const char prompt1[PROMPT_MAX_LEN] = "Hello";
// const size_t tokens1[PROMPT_MAX_LEN] = {9707};
// const char prompt2[PROMPT_MAX_LEN] = "Hello, this is a test of the qwen tokenizer";
// const size_t tokens2[PROMPT_MAX_LEN] = {9707,11,419,374,264,1273,315,279,2804,16948,45958};
