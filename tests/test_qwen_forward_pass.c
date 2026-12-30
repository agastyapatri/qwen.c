#include <time.h> 
#include <stdio.h> 
#include <stdlib.h>
#include "qwen.h"
#include "qwen_math.h"
#include "qwen_utils.h"
static constexpr char MODEL_SAFETENSOR_PATH[] = "src/assets/model.safetensors";

static inline f64 TIME_ELAPSED(struct timespec end, struct timespec start){
	return ((end).tv_sec - (start).tv_sec) + ((end).tv_nsec - (start).tv_nsec)*1e-9;

}




int main(){
	struct timespec start, end;
	QWEN_ARENA ARENA; 
	QWEN_STATUS status = qwen_arena_init(&ARENA, 2*GiB); //	2 * 1024 * 1024 * 1024 bytes
	if(status != QWEN_OK) QWEN_FAIL(status, "Metadata arena initialization failed");

	/*
	*	loadin the safetensors file
	*	extracting the JSON metadata from the header
	*	closing the safetensors file
	*/
	const u8* safetensor_data = nullptr;
	size_t file_size = 0;
	status = qwen_safetensors_open(MODEL_SAFETENSOR_PATH, &safetensor_data, &file_size);
	if(status != QWEN_OK)	QWEN_FAIL(status, "%s opening failed", MODEL_SAFETENSOR_PATH);

	//	reading the safetensors JSON metadata: extracting a set of tensor offsets into the safetensor data buffer.
	QWEN_MODEL_METADATA metadata = {.num_tensors = 0, .tensors = nullptr};
	clock_gettime(CLOCK_MONOTONIC, &start);
	status = qwen_safetensors_read_metadata(safetensor_data, file_size, &metadata, &ARENA);
	clock_gettime(CLOCK_MONOTONIC, &end);
	if(status != QWEN_OK)	QWEN_FAIL(status, "%s JSON header parsing failed", MODEL_SAFETENSOR_PATH);
	printf("time taken to read metadata: %lf\n", TIME_ELAPSED(end, start));



	/*
	 *	LOADING THE TENSOR DATA FROM SAFETENSORS INTO struct QWEN
	 */
	QWEN model;
	status = qwen_model_init(&model);
	if(status != QWEN_OK)	QWEN_FAIL(status, "Model init failed");
	clock_gettime(CLOCK_MONOTONIC, &start);
	status = qwen_model_load(&model, &metadata, &ARENA);
	clock_gettime(CLOCK_MONOTONIC, &end);
	if(status != QWEN_OK)	QWEN_FAIL(status, "Model load failed");
	printf("time taken to load model: %lf\n", TIME_ELAPSED(end, start));



	/*
	PREPARING FOR THE FORWARD PASS 

	-	TOKENIZATION: is assumed to have been done 
	-	for a single token sequence, "Hello" -> {9707} -> {1, 896} vector
	-	initalize the run state; allocate all of its buffers onto the arena. these buffers will be overwritten from one layer to the next. 

	-	FOR EVERY DECODER BLOCK IN THE MODEL:
			1.	ATTENTION SUBLAYER
				-	RMSNorm(run_state.x_norm);
				-	QKV Projections with bias
				-	RoPE on q and k 
				-	write to the KV cache 
				-	GQA calculate the attention scores 
				-	softmax over the cached positions
				-	weighted sum of values
				-	concatenate the 14 heads 
				-	output projections 
			axpy(run_state.x, run_state.x_norm)
			2.	MLP SUBLAYER
				-	memcpy(run_state.x, run_state.x_norm)
				-	RMSNorm(run_state.x_norm)
				-	SwiGLU(run_state.x_norm)
			axpy(run_state.x, run_state.x_norm)
	-	

	*/

	// model forward pass?	
	const i32 tokens_1[]    = {9707};		//	"Hello"
	const i32 n_tokens      = 1;
	// const i32 tokens_1[] = {9707,11,419,374,264,1273,315,279,2804,16948,45958};
	// const i32 n_tokens   = 11;



	/*
	INITIALIZING THE MODEL RUN STATE. 
	QWEN_RUN_STATE holds the intermediate matrices that need to be accessed during the inference process. 
	*/
	QWEN_RUN_STATE run_state = {}; 
	status = qwen_runstate_alloc(&run_state, &ARENA, n_tokens, NUM_HIDDEN_LAYERS, HIDDEN_SIZE, NUM_KV_HEADS, NUM_ATTENTION_HEADS, INTERMEDIATE_SIZE, VOCAB_SIZE, 64);
	if(status != QWEN_OK)	QWEN_FAIL(status, "QWEN_RUN_STATE ALLOCATION FAILED");


	clock_gettime(CLOCK_MONOTONIC, &start);
	status = qwen_forward(&model, &run_state, tokens_1, 0, n_tokens, &ARENA);
	if(status != QWEN_OK)	QWEN_FAIL(status, "qwen_model_forward() failed");
	clock_gettime(CLOCK_MONOTONIC, &end);
	printf("time taken for model forward pass: %lf\n", TIME_ELAPSED(end, start));

	i32 next_token = argmax(run_state.logits, model.vocab_size);
	printf("Next token: %d\n", next_token);



















	// RELEASING ALL MMAPED MEMORY BACK TO THE OS 
	status = qwen_safetensors_close(safetensor_data, file_size);
	if(status != QWEN_OK)	QWEN_FAIL(status, "%s closing failed", MODEL_SAFETENSOR_PATH);
	status = qwen_arena_destroy(&ARENA);
	return EXIT_SUCCESS;
}

