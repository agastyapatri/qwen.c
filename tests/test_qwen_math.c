#include "qwen.h"
#include <stdlib.h>
#define QWEN_MATH_IMPLEMENTATION
#include "qwen_math.h"
#define QWEN_UTILS_IMPLEMENTATION

#include "qwen_utils.h"
static constexpr size_t ARENA_SIZE = 512 * KiB;
// static constexpr size_t PROMPT_MAX_LEN = 128;
u64 RAND_SEED = 100;
static constexpr size_t VEC_DIM = 896;


/*
The workflow should be: 
	-	init the arena 
	-	allocate the memory
*/


//	helper to return a vector of randomized f32s
f32* rand_vec_f32(QWEN_ARENA* arena, size_t vec_dim){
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
	f32* emb_table = rand_vec_f32(&arena, 100 * VEC_DIM);
	const i32 tokens[5] = {7,3,1,8,9};
	const size_t seq_len = sizeof(tokens) / sizeof(f32);
	f32* out = rand_vec_f32(&arena, seq_len * VEC_DIM);
	embed_tokens(emb_table, tokens, out, seq_len, HIDDEN_SIZE);















	status = qwen_arena_destroy(&arena);
	if(status != QWEN_OK)	QWEN_FAIL(status, "arena release failed");
	return EXIT_SUCCESS;
}


//	SCRATCH
// const char prompt1[PROMPT_MAX_LEN] = "Hello";
// const size_t tokens1[PROMPT_MAX_LEN] = {9707};
// const char prompt2[PROMPT_MAX_LEN] = "Hello, this is a test of the qwen tokenizer";
// const size_t tokens2[PROMPT_MAX_LEN] = {9707,11,419,374,264,1273,315,279,2804,16948,45958};
