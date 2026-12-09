#include <stdio.h> 
#include <stdlib.h>
#include "qwen.h"
#include "qwen_math.h"
#include "qwen_utils.h"
static constexpr char MODEL_SAFETENSOR_PATH[] = "src/assets/model.safetensors";



[[nodiscard]] QWEN_STATUS qwen_model_forward(const QWEN* restrict model, QWEN_RUN_STATE* restrict run_state, const i32* restrict token_ids, const i32 seq_len, QWEN_ARENA* arena);

int main(){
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
	status = qwen_safetensors_read_metadata(safetensor_data, file_size, &metadata, &ARENA);
	if(status != QWEN_OK)	QWEN_FAIL(status, "%s JSON header parsing failed", MODEL_SAFETENSOR_PATH);


	/*
	 *	LOADING THE TENSOR DATA FROM SAFETENSORS INTO struct QWEN
	 */
	QWEN model;
	status = qwen_model_init(&model);
	if(status != QWEN_OK)	QWEN_FAIL(status, "Model init failed");
	status = qwen_model_load(&model, &metadata, &ARENA);
	if(status != QWEN_OK)	QWEN_FAIL(status, "Model load failed");

	// model forward pass?	
	const i32 tokens_1[]    = {9707};		//	"Hello"
	const i32 seq_len       = 1;
	f32* logits; 
	status = qwen_arena_alloc_f32(&ARENA, &logits, VOCAB_SIZE);
	if(status != QWEN_OK)	QWEN_FAIL(status, "logits buffer alloc failed");



	/*
	INITIALIZING THE MODEL RUN STATE. 
	QWEN_RUN_STATE holds the intermediate matrices that need to be accessed during the inference process. 
	*/
	QWEN_RUN_STATE run_state = {}; 
	status = qwen_runstate_alloc(&run_state, &ARENA, 1, HIDDEN_SIZE, NUM_KV_HEADS, NUM_ATTENTION_HEADS, INTERMEDIATE_SIZE, VOCAB_SIZE, 64);
	if(status != QWEN_OK)	QWEN_FAIL(status, "QWEN_RUN_STATE ALLOCATION FAILED");

	status = qwen_model_forward(&model, &run_state, tokens_1, seq_len, &ARENA);
	if(status != QWEN_OK)	QWEN_FAIL(status, "qwen_model_forward() failed");















	// RELEASING ALL MMAPED MEMORY BACK TO THE OS 
	status = qwen_safetensors_close(safetensor_data, file_size);
	if(status != QWEN_OK)	QWEN_FAIL(status, "%s closing failed", MODEL_SAFETENSOR_PATH);
	status = qwen_arena_destroy(&ARENA);
	return EXIT_SUCCESS;
}

[[nodiscard]] QWEN_STATUS qwen_model_forward(const QWEN* restrict model, QWEN_RUN_STATE* restrict run_state, const i32* restrict token_ids, const i32 seq_len, QWEN_ARENA* arena){
	if(!(model && token_ids && run_state && arena))	QWEN_FAIL(QWEN_NULLPTR_ERROR, "Argument(s) are NULL");
	const size_t emb_dim = model->hidden_size;
	const f32* tok_emb = model->embed;
	const i32 num_decoder_blocks = model->num_hidden_layers;
	const i32 num_attention_heads = model->num_attention_heads;
	const i32 num_kv_heads = model->num_kv_heads;


	//	EMBEDDINGS 
	embed_tokens(tok_emb, token_ids, run_state->x, seq_len, emb_dim);
	

	//	decoder block forward pass 
	for(i32 i = 0; i < num_decoder_blocks; i++){
		/*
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
		*/
		QWEN_LAYER layer = model->layers[i];


		break;
	}
	



	
	// calculating the final logits 
	/*
	1.	run_state.x_norm = RMSNorm(x);
	2.	run_state.logits = gemm(tok_emb, run_state.x_norm)
	*/



	return QWEN_OK;
}
