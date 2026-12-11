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
	const i32 kv_dim = run_state->kv_dim;
	const f32 eps = model->rms_norm_eps;
	const i32 num_query_heads = model->num_query_heads;
	const f32 rope_theta = model->rope_theta;

	//	EMBEDDINGS 
	embed_tokens(tok_emb, token_ids, run_state->x, seq_len, emb_dim);
	

	//	FORWARDING THROUGH THE DECODER STACK
	for(i32 i = 0; i < num_decoder_blocks; i++){
		QWEN_LAYER layer = model->layers[i];
		rmsnorm(run_state->x, seq_len, layer.attn_norm, run_state->x_norm, eps, model->hidden_size);
		
		//	QUERY PROJECTION: including transpose dim, gemm(x_norm, WqT) -> [seq_len, 896] x [896, 896]
		gemm(QWEN_NO_TRANS, QWEN_TRANS, 
	   		seq_len, emb_dim, emb_dim,
	   		run_state->x_norm, emb_dim, 
	   		layer.wq, emb_dim, 
	   		run_state->q, emb_dim, 
	   		layer.bq
		);

		//	KEY PROJECTION: including transpose dim, gemm(x_norm, WkT) -> [seq_len, 896] x [896, 128]
		//																	M       K       K    N
		gemm(QWEN_NO_TRANS, QWEN_TRANS, 
			seq_len, kv_dim, emb_dim,
			run_state->x_norm, emb_dim, 
			layer.wk, emb_dim, 
			run_state->k, kv_dim, 
			layer.bk
		);

		//	VALUE PROJECTION: including transpose dim, gemm(x_norm, WvT) -> [seq_len, 896] x [896, 128]
		//																	   M       K       K    N
		gemm(QWEN_NO_TRANS, QWEN_TRANS, 
			seq_len, kv_dim, emb_dim,
			run_state->x_norm, emb_dim, 
			layer.wv, emb_dim, 
			run_state->v, kv_dim, 
			layer.bv
		);


		//	CALCULATE ROPE ON run_state->q 
		rope(run_state->q, 0, seq_len, emb_dim, num_query_heads, rope_theta);

		//	CALCULATE ROPE ON run_state->k 
		rope(run_state->k, 0, seq_len, kv_dim, num_kv_heads, rope_theta);

		//	WRITE K and V to the KV CACHE 
		

		//	CALCULATE THE ATTENTION SCORES FROM THE KEYS AND VALUES CURRENTLY IN THE KV CAHCE 
		/*
		A query / attention "head" is simply a division of the 896 dim vector into 14 pieces of 64 elements Each
		There is 1 key/value head for every 7 query heads. The dimension of the head is 64 for all the "heads"

		Each token must ask how relevant each earlier token is to it. 

		Each token must score itself against every cached position including its own: 

		score_t = q_h * k_gt / sqrtf(64)

		How to implement attention calculation?? at this stage, I have rotated q and k. I have v.
		head_dim (for both q and kv) is 64 
		num_q_heads  = 14 
		num_kv_heads = 2

		Each of the 14 query heads reads from the KVhead that its group of 64 elements shares: the kv head index for the ith query head is given by floor(i / 7). Query head 0: 0, q head 1: 0, ..... q head 7: 1, etc.

		nh = num_attention_heads = 14 
		nv = num_kv_heads = 2 
		d_h = dimension of each head = 64
		r  = nh / nv = 7 
		c = 1 / sqrtf(d_h) = 1 / 8 
		p = current_token_position
		for(i32 h = 0; h < nh; h++){
			i32 g = (i32)(hi / r);
			for(i32 t = 0; t < p; i++){
				i32 s = 0;
				for(i32 j = 0; j < d_h; j++){
					s += q[h*d_h + j] * k[g*d_h + j];
				}
				score_h_t = c * s;
			}
		}

		








		*/



		break;
	}
	



	



	return QWEN_OK;
}
