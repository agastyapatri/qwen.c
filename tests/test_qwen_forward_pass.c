#include <stdio.h> 
#include <stdlib.h>
#include "qwen.h"
#include "qwen_math.h"
#include "qwen_utils.h"
#include <time.h> 
static constexpr char MODEL_SAFETENSOR_PATH[] = "src/assets/model.safetensors";




int main(){
	clock_t start, end;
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
	start = clock();
	QWEN_MODEL_METADATA metadata = {.num_tensors = 0, .tensors = nullptr};
	status = qwen_safetensors_read_metadata(safetensor_data, file_size, &metadata, &ARENA);
	if(status != QWEN_OK)	QWEN_FAIL(status, "%s JSON header parsing failed", MODEL_SAFETENSOR_PATH);
	end = clock();
	printf("time taken to read metadata: %lf\n", (double)(end - start)/CLOCKS_PER_SEC);



	/*
	 *	LOADING THE TENSOR DATA FROM SAFETENSORS INTO struct QWEN
	 */
	QWEN model;
	status = qwen_model_init(&model);
	if(status != QWEN_OK)	QWEN_FAIL(status, "Model init failed");
	start = clock();
	status = qwen_model_load(&model, &metadata, &ARENA);
	if(status != QWEN_OK)	QWEN_FAIL(status, "Model load failed");
	end = clock();
	printf("time taken to load model: %lf\n", (double)(end - start)/CLOCKS_PER_SEC);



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
				-	softmax over seq_len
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
	const i32 seq_len       = 1;



	/*
	INITIALIZING THE MODEL RUN STATE. 
	QWEN_RUN_STATE holds the intermediate matrices that need to be accessed during the inference process. 
	*/
	QWEN_RUN_STATE run_state = {}; 
	status = qwen_runstate_alloc(&run_state, &ARENA, 1, HIDDEN_SIZE, NUM_KV_HEADS, NUM_ATTENTION_HEADS, INTERMEDIATE_SIZE, VOCAB_SIZE, 64);
	if(status != QWEN_OK)	QWEN_FAIL(status, "QWEN_RUN_STATE ALLOCATION FAILED");

	printf("\nRUN STATE LOGITS BEFORE FORWARD PASS\n");
	for(size_t i = 0; i < 100; i++){
		printf("%.6f ", run_state.logits[i]);
	}
	printf("\n\n\n");

	start = clock();
	status = qwen_model_forward(&model, &run_state, tokens_1, seq_len, &ARENA);
	if(status != QWEN_OK)	QWEN_FAIL(status, "qwen_model_forward() failed");
	end = clock();
	printf("time taken for model forward pass: %lf\n", (double)(end - start)/CLOCKS_PER_SEC);


	printf("\nRUN STATE LOGITS AFTER FORWARD PASS\n");

	for(size_t i = 0; i < 100; i++){
		printf("%.6f ", run_state.logits[i]);
	}















	// RELEASING ALL MMAPED MEMORY BACK TO THE OS 
	status = qwen_safetensors_close(safetensor_data, file_size);
	if(status != QWEN_OK)	QWEN_FAIL(status, "%s closing failed", MODEL_SAFETENSOR_PATH);
	status = qwen_arena_destroy(&ARENA);
	return EXIT_SUCCESS;
}

