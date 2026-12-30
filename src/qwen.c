#include "qwen.h" 
#include "qwen_math.h"
#include "qwen_utils.h"
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

[[nodiscard]] QWEN_STATUS qwen_model_init(QWEN* model){
	if(!model) 	QWEN_FAIL(QWEN_NULLPTR_ERROR, "Argument is NULL");
	model->attention_dropout       = ATTENTION_DROPOUT;  
	model->bos_token_id            = BOS_TOKEN_ID;  
	model->eos_token_id            = EOS_TOKEN_ID;  
	model->hidden_size             = HIDDEN_SIZE;  
	model->initializer_range       = INITIALIZER_RANGE;  
	model->intermediate_size       = INTERMEDIATE_SIZE;  
	model->max_window_layers       = MAX_WINDOW_LAYERS;  
	model->num_attention_heads     = NUM_ATTENTION_HEADS;  
	model->num_hidden_layers       = NUM_HIDDEN_LAYERS;  
	model->num_key_value_heads     = NUM_KV_HEADS;  
	model->rms_norm_eps            = RMS_NORM_EPS;  
	model->rope_theta              = ROPE_THETA;  
	model->sliding_window          = SLIDING_WINDOW;  
	model->tie_word_embeddings     = TIE_WORD_EMBEDDINGS;  
	model->use_cache               = USE_CACHE;  
	model->use_mrope               = USE_MROPE;  
	model->vocab_size              = VOCAB_SIZE;  
	model->num_query_heads         = NUM_QUERY_HEADS;  
	model->num_kv_heads            = NUM_KV_HEADS;  
	model->use_sliding_window      = USE_SLIDING_WINDOW;   
	model->max_position_embeddings = MAX_POSITION_EMBEDDINGS;  
	model->embed                   = nullptr;
	model->final_norm              = nullptr; 
	model->layers                  = nullptr;
	return QWEN_OK;
}



#define NUM_BF16(tensor)	((tensor)->nbytes / 2)
static inline void load_weights_in_f32_buf(QWEN_TENSOR_DESC* tdescr, f32* buf){
	const u16* src =(const u16*)tdescr->data_offset; 
	size_t len = NUM_BF16(tdescr);
	#pragma omp parallel for if(len > 1024)
	for(size_t i = 0; i < len; i++){
		buf[i] = bf16_to_f32(src[i]);
	} 
}


QWEN_STATUS qwen_model_load(QWEN* model, QWEN_MODEL_METADATA* metadata, QWEN_ARENA* arena){
	if(!(model && metadata && metadata->tensors && arena)) QWEN_FAIL(QWEN_NULLPTR_ERROR, "NULL argument(s) provided");
	/*
	 *	For tensor in metadata.tensors:
	 *		find which layer it belongs to, via name matching
	 *		find the type of weight tensor it is, via name matching
	 *		load into a temporary buffer
	 */
	const size_t entry_mark = qwen_arena_mark(arena); 	// bookmark for re-setting the arena offset upon a failed allocation
	#define FAIL_RESET(code, ...) do { \
		qwen_arena_reset_to(arena, entry_mark); \
		QWEN_FAIL((code), __VA_ARGS__); } while (0)
	i32 num_tensors = metadata->num_tensors;
	i32 num_layers = model->num_hidden_layers;



	/*	STRUCTURING THE ARENA
	 *	          			
	 *  V-----------------------------QWEN_ARENA arena-------------------------------------------------------V
	 *	[metadata][model->layers][tensorn_input_embedding][tensor_0_0....... tensor_23_11][tensor_final_norm]
	 *		      ^------------------------------------------------------------------------------------------^
	 *							QWEN model;
	 *  
	 */
	QWEN_LAYER* layers = nullptr;
	QWEN_STATUS status = qwen_arena_alloc_u8(arena, (u8**)&layers, num_layers * sizeof(QWEN_LAYER));
	if(status != QWEN_OK)	QWEN_FAIL(status, "Arena allocation failed for QWEN_LAYER");


	//	allocating for the input embedding weight
	f32* input_embedding = nullptr; 
	QWEN_TENSOR_DESC* input_embedding_tensor =  metadata->tensors ;
	status = qwen_arena_alloc_f32(arena, &input_embedding, NUM_BF16(input_embedding_tensor));
	if(status != QWEN_OK)	FAIL_RESET(status, "Arena allocation failed for input embeddings");
	load_weights_in_f32_buf(input_embedding_tensor, input_embedding);

	//model.final_norm is at the end of the model->tensors


	for(i32 i = 0; i < num_layers; i++){
		//	Creating the model->layers[i] object for the current layer

		// FOR EACH HIDDEN LAYER, THERE ARE 12 TENSORS
		// The tensor table starts with  model.layers.__index__.input_layernorm.weight 
		char input_layernorm_weight[64]          ;
		snprintf(input_layernorm_weight, 64,  "model.layers.%d.input_layernorm.weight", i);

		for(i32 j = 1; j < num_tensors - 1; j++){
			//	search for the correct tensor, load its data 
			const char* current_tensor_name_start = metadata->tensors[j].name;
			const i32   current_tensor_name_len   = metadata->tensors[j].name_len;

			if((size_t)current_tensor_name_len == strlen(input_layernorm_weight) && memcmp(current_tensor_name_start, input_layernorm_weight, current_tensor_name_len)==0){
				QWEN_LAYER* current_layer = layers + i;
				if(j + 11 >= num_tensors - 1)
					FAIL_RESET(QWEN_BOUNDS_ERROR, "model.safetensors JSON metadata is in an unexpected / broken format");

				/*
				 *	TEMP STRUCTS TO CALCULATE NUMBER OF FLOATING POINT ELEMENTS LATER VIA QWEN_TENSOR_DESC->NBYTES / sizeof(bfloat16) = NBYTES / 2
				 */
				QWEN_TENSOR_DESC* tensor_input_layernorm_weight  = metadata->tensors + j;
				QWEN_TENSOR_DESC* tensor_down_proj_weight        = metadata->tensors + j + 1;       
				QWEN_TENSOR_DESC* tensor_gate_proj_weight        = metadata->tensors + j + 2;
				QWEN_TENSOR_DESC* tensor_up_proj_weight          = metadata->tensors + j + 3;
				QWEN_TENSOR_DESC* tensor_postattention_ln_weight = metadata->tensors + j + 4;
				QWEN_TENSOR_DESC* tensor_k_proj_bias             = metadata->tensors + j + 5;
				QWEN_TENSOR_DESC* tensor_k_proj_weight           = metadata->tensors + j + 6; 
				QWEN_TENSOR_DESC* tensor_o_proj_weight           = metadata->tensors + j + 7; 
				QWEN_TENSOR_DESC* tensor_q_proj_bias             = metadata->tensors + j + 8;
				QWEN_TENSOR_DESC* tensor_q_proj_weight           = metadata->tensors + j + 9; 
				QWEN_TENSOR_DESC* tensor_v_proj_bias             = metadata->tensors + j + 10; 
				QWEN_TENSOR_DESC* tensor_v_proj_weight           = metadata->tensors + j + 11; 

				f32* attn_norm = nullptr;	
				f32* wq        = nullptr;		
				f32* bq        = nullptr;        
				f32* wk        = nullptr;		
				f32* bk        = nullptr; 		
				f32* wv        = nullptr; 		
				f32* bv        = nullptr; 		
				f32* wo        = nullptr; 		
				f32* ffn_norm  = nullptr;  
				f32* w_gate    = nullptr;    
				f32* w_up      = nullptr;		
				f32* w_down    = nullptr;    

				status  = qwen_arena_alloc_f32(arena, &attn_norm, NUM_BF16(tensor_input_layernorm_weight));
				if(status != QWEN_OK) FAIL_RESET(status, "Arena allocation failed during model.safetensor parameter loading");
				load_weights_in_f32_buf(tensor_input_layernorm_weight, attn_norm);

				status  = qwen_arena_alloc_f32(arena, &wq, NUM_BF16(tensor_q_proj_weight));
				if(status != QWEN_OK) FAIL_RESET(status, "Arena allocation failed during model.safetensor parameter loading");
				load_weights_in_f32_buf(tensor_q_proj_weight, wq);

				status  = qwen_arena_alloc_f32(arena, &bq, NUM_BF16(tensor_q_proj_bias));
				if(status != QWEN_OK) FAIL_RESET(status, "Arena allocation failed during model.safetensor parameter loading");
				load_weights_in_f32_buf(tensor_q_proj_bias, bq);

				status  = qwen_arena_alloc_f32(arena, &wk, NUM_BF16(tensor_k_proj_weight));
				if(status != QWEN_OK) FAIL_RESET(status, "Arena allocation failed during model.safetensor parameter loading");
				load_weights_in_f32_buf(tensor_k_proj_weight, wk);

				status  = qwen_arena_alloc_f32(arena, &bk, NUM_BF16(tensor_k_proj_bias));
				if(status != QWEN_OK) FAIL_RESET(status, "Arena allocation failed during model.safetensor parameter loading");
				load_weights_in_f32_buf(tensor_k_proj_bias, bk);

				status  = qwen_arena_alloc_f32(arena, &wv, NUM_BF16(tensor_v_proj_weight));
				if(status != QWEN_OK) FAIL_RESET(status, "Arena allocation failed during model.safetensor parameter loading");
				load_weights_in_f32_buf(tensor_v_proj_weight, wv);

				status  = qwen_arena_alloc_f32(arena, &bv, NUM_BF16(tensor_v_proj_bias));
				if(status != QWEN_OK) FAIL_RESET(status, "Arena allocation failed during model.safetensor parameter loading");
				load_weights_in_f32_buf(tensor_v_proj_bias, bv);

				status  = qwen_arena_alloc_f32(arena, &wo, NUM_BF16(tensor_o_proj_weight));
				if(status != QWEN_OK) FAIL_RESET(status, "Arena allocation failed during model.safetensor parameter loading");
				load_weights_in_f32_buf(tensor_o_proj_weight, wo);

				status  = qwen_arena_alloc_f32(arena, &ffn_norm, NUM_BF16(tensor_postattention_ln_weight));
				if(status != QWEN_OK) FAIL_RESET(status, "Arena allocation failed during model.safetensor parameter loading");
				load_weights_in_f32_buf(tensor_postattention_ln_weight, ffn_norm);

				status  = qwen_arena_alloc_f32(arena, &w_gate, NUM_BF16(tensor_gate_proj_weight));
				if(status != QWEN_OK) FAIL_RESET(status, "Arena allocation failed during model.safetensor parameter loading");
				load_weights_in_f32_buf(tensor_gate_proj_weight, w_gate);

				status  = qwen_arena_alloc_f32(arena, &w_up, NUM_BF16(tensor_up_proj_weight));
				if(status != QWEN_OK) FAIL_RESET(status, "Arena allocation failed during model.safetensor parameter loading");
				load_weights_in_f32_buf(tensor_up_proj_weight, w_up);


				status  = qwen_arena_alloc_f32(arena, &w_down, NUM_BF16(tensor_down_proj_weight));
				if(status != QWEN_OK) FAIL_RESET(status, "Arena allocation failed during model.safetensor parameter loading");
				load_weights_in_f32_buf(tensor_down_proj_weight, w_down);


				current_layer->attn_norm = attn_norm;	
				current_layer->wq        = wq;		
				current_layer->bq        = bq;        
				current_layer->wk        = wk;		
				current_layer->bk        = bk; 		
				current_layer->wv        = wv; 		
				current_layer->bv        = bv; 		
				current_layer->wo        = wo; 		
				current_layer->ffn_norm  = ffn_norm;  
				current_layer->w_gate    = w_gate;    
				current_layer->w_up      = w_up;		
				current_layer->w_down    = w_down;    
				break;
			}
		}
	}
	f32* final_norm = nullptr; 
	QWEN_TENSOR_DESC* final_norm_tensor =  metadata->tensors + num_tensors - 1;
	status = qwen_arena_alloc_f32(arena, &final_norm, NUM_BF16(final_norm_tensor));
	if(status != QWEN_OK)	FAIL_RESET(status, "Arena allocation failed for final norm");
	load_weights_in_f32_buf(final_norm_tensor, final_norm);

	model->layers     = layers;
	model->embed      = input_embedding;
	model->final_norm = final_norm;


	#undef FAIL_RESET
	return QWEN_OK;
}




[[nodiscard]] QWEN_STATUS qwen_runstate_alloc(
	QWEN_RUN_STATE* run_state, 
	QWEN_ARENA* arena, 
	const size_t n_ctx, 
	const i32 num_layers, 
	const i32 emb_dim, 
	const i32 num_kv_heads, 
	const i32 num_attention_heads,
	const i32 mlp_intermediate_size,
	const i32 vocab_size,
	const i32 head_dim
){
	const i32 kv_dim = num_kv_heads * head_dim;
	run_state->kv_dim = kv_dim;
	run_state->n_ctx = n_ctx;
	QWEN_STATUS status = qwen_arena_alloc_f32(arena, &(run_state->x), n_ctx * emb_dim);  //	allocating the model residual
	if(status != QWEN_OK)	QWEN_FAIL(status, "run_state->x allocation failed");
	status = qwen_arena_alloc_f32(arena, &(run_state->x_norm), n_ctx * emb_dim);	       //	allocating the run state scratch buffer
	if(status != QWEN_OK)	QWEN_FAIL(status, "run_state->x_norm allocation failed");
	status = qwen_arena_alloc_f32(arena, &(run_state->q), n_ctx * emb_dim);
	if(status != QWEN_OK)	QWEN_FAIL(status, "run_state->q allocation failed");
	status = qwen_arena_alloc_f32(arena, &(run_state->k), num_layers * n_ctx * kv_dim);
	if(status != QWEN_OK)	QWEN_FAIL(status, "run_state->k allocation failed");
	status = qwen_arena_alloc_f32(arena, &(run_state->v), num_layers * n_ctx * kv_dim);
	if(status != QWEN_OK)	QWEN_FAIL(status, "run_state->v allocation failed");
	status = qwen_arena_alloc_f32(arena, &(run_state->o), n_ctx *  emb_dim);
	if(status != QWEN_OK)	QWEN_FAIL(status, "run_state->o allocation failed");
	status = qwen_arena_alloc_f32(arena, &(run_state->attn_scores), num_attention_heads * n_ctx);
	if(status != QWEN_OK)	QWEN_FAIL(status, "run_state->att_scores allocation failed");
	status = qwen_arena_alloc_f32(arena, &(run_state->mlp_gate), n_ctx * mlp_intermediate_size);
	if(status != QWEN_OK)	QWEN_FAIL(status, "run_state->mlp_gate allocation failed");
	status = qwen_arena_alloc_f32(arena, &(run_state->mlp_up), n_ctx * mlp_intermediate_size);
	if(status != QWEN_OK)	QWEN_FAIL(status, "run_state->mlp_up allocation failed");
	status = qwen_arena_alloc_f32(arena, &(run_state->logits), vocab_size);
	if(status != QWEN_OK)	QWEN_FAIL(status, "run_state->logits allocation failed");
	return QWEN_OK;
}

#undef NUM_BF16


[[nodiscard]] QWEN_STATUS qwen_forward(const QWEN* restrict model, QWEN_RUN_STATE* restrict run_state, const i32* restrict token_ids, const i32 n_past, const i32 n_tokens, QWEN_ARENA* arena){
	#define DUMP_VECTOR(buffer, nels, path) do{\
		FILE* f = fopen(path, "wb");\
		if(!f){\
			fprintf(stderr, "%s not opened\n", path);\
			exit(0);\
		}\
		size_t written = fwrite(buffer, sizeof(f32), nels, f);\
		if(written == 0){\
			fprintf(stderr, "%s failed write\n", path);\
			exit(0);\
		}\
		fclose(f);\
	}while(0)

	if(!(model && token_ids && run_state && arena))	
		QWEN_FAIL(QWEN_NULLPTR_ERROR, "Argument(s) are NULL");
	if(n_past < 0 || n_tokens < 1 || n_tokens > run_state->n_ctx - n_past)	
		QWEN_FAIL(QWEN_BOUNDS_ERROR, "n_past %d + n_tokens %d does not fit in n_ctx %d", n_past, n_tokens, run_state->n_ctx);
	const size_t emb_dim = model->hidden_size;
	const f32* tok_emb = model->embed;
	const i32 num_decoder_blocks = model->num_hidden_layers;
	const i32 num_attention_heads = model->num_attention_heads;
	const i32 num_kv_heads = model->num_kv_heads;
	const i32 kv_dim = run_state->kv_dim;
	const f32 eps = model->rms_norm_eps;
	const i32 num_query_heads = model->num_query_heads;
	const f32 rope_theta = model->rope_theta;
	const i32 head_dim = 64;
	const i32 head_ratio  = num_attention_heads / num_kv_heads;
	const f32 sdpa_scale =  1.0f / sqrtf(head_dim); 
	// p = current_token_position

	//	EMBEDDINGS 
	embed_tokens(tok_emb, token_ids, run_state->x, n_tokens, emb_dim);

	/*
	DUMPING THE FINAL RESIUDAL AT THE END OF EVERY LAYER.
	*/
	#ifdef LAYER_DUMP
		#pragma message("LAYER_DUMP: reference/intermediate_tensors/output/ being populated...")
		DUMP_VECTOR(run_state->x, n_tokens*emb_dim, "reference/intermediate_tensors/output/prompt1_layer_00_embeddings");
	#endif // LAYER_DUMP
	


	//	FORWARDING THROUGH THE DECODER STACK
	for(i32 i = 0; i < num_decoder_blocks; i++){
		QWEN_LAYER layer = model->layers[i];
		//	this layer's part of the KV cache: [n_ctx, kv_dim]. The new tokens go to rows n_past and up
		f32* k_cache = run_state->k + (size_t)i*run_state->n_ctx*kv_dim;
		f32* v_cache = run_state->v + (size_t)i*run_state->n_ctx*kv_dim;
		rmsnorm(run_state->x, n_tokens, layer.attn_norm, run_state->x_norm, eps, model->hidden_size);
		
		//	QUERY PROJECTION: including transpose dim, gemm(x_norm, WqT) -> [n_tokens, 896] x [896, 896]
		gemm(QWEN_NO_TRANS, QWEN_TRANS, 
	   		n_tokens, emb_dim, emb_dim,
	   		run_state->x_norm, emb_dim, 
	   		layer.wq, emb_dim, 
	   		run_state->q, emb_dim, 
	   		layer.bq
		);

		//	KEY PROJECTION: including transpose dim, gemm(x_norm, WkT) -> [n_tokens, 896] x [896, 128]
		//																	M       K       K    N
		gemm(QWEN_NO_TRANS, QWEN_TRANS, 
			n_tokens, kv_dim, emb_dim,
			run_state->x_norm, emb_dim, 
			layer.wk, emb_dim, 
			k_cache + (size_t)n_past*kv_dim, kv_dim, 
			layer.bk
		);

		//	VALUE PROJECTION: including transpose dim, gemm(x_norm, WvT) -> [n_tokens, 896] x [896, 128]
		//																	   M       K       K    N
		gemm(QWEN_NO_TRANS, QWEN_TRANS, 
			n_tokens, kv_dim, emb_dim,
			run_state->x_norm, emb_dim, 
			layer.wv, emb_dim, 
			v_cache + (size_t)n_past*kv_dim, kv_dim, 
			layer.bv
		);


		//	CALCULATE ROPE ON run_state->q 
		rope(run_state->q, n_past, n_tokens, emb_dim, num_query_heads, rope_theta);

		//	CALCULATE ROPE ON THE NEW KEYS, inside the cache. The older keys are already rotated
		rope(k_cache + (size_t)n_past*kv_dim, n_past, n_tokens, kv_dim, num_kv_heads, rope_theta);

		//	CALCULATE THE ATTENTION SCORES FROM THE KEYS AND VALUES CURRENTLY IN THE KV CAHCE 


		/*
		CALCULATING GQA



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
		for head in query_heads: 
			find its appropriate KV head 
			for tokens in the sequence, up to the current token at position p 
			calculate the attention score
		*/
		#pragma omp parallel for schedule(dynamic,1) if(n_tokens > 1)
		for(i32 h = 0; h < num_attention_heads; h++){
			for(i32 p = 0; p < n_tokens; p++){
				const i32 pos = n_past + p;	//	position in the whole sequence. p is the row in q and o
				i32 g = (i32)(h / head_ratio);
				f32* row_ptr = run_state->attn_scores + (size_t)h*run_state->n_ctx;

				/*
				Calculating the attention scores.
				*/
				for(i32 t = 0; t <= pos; t++){
					f32 s = sdot(head_dim, run_state->q + p*emb_dim + h*head_dim, k_cache + (size_t)t*kv_dim + g*head_dim);
					s *= sdpa_scale;
					row_ptr[t] = s;
					// *(row_ptr + t) = s;
				}

				//	calculating the softmax of the scores stored in head h, up to and including the current position 
				softmax(row_ptr, pos+1);

				/*
				the attention scores are [num_attention_heads x n_ctx]: one row per head, reused for every position p
				each weight in this row is a weight for the head h, for the position p, wrt all other positions up to p 
				
				v_row is a row of 64 floats depending on which group of the value vector it is a part of.
				*/
				f32* o_head = run_state->o + (size_t)p*emb_dim + (size_t)h*head_dim;
				memset(o_head, 0, head_dim*sizeof(f32));

				for(i32 t = 0; t <= pos; t++){
					const f32 w  = row_ptr[t];
					const f32* v_row = v_cache + (size_t)t*kv_dim + g*head_dim; 
					for(i32 j = 0; j < head_dim; j++){
						o_head[j] += w * v_row[j];
					}
				}
			}
		}

		//	output projections: gemm(w_o, o)
		gemm(QWEN_NO_TRANS, QWEN_TRANS, 
	   		n_tokens, emb_dim, emb_dim,
	   		run_state->o, emb_dim, 
	   		layer.wo, emb_dim, 
	   		run_state->x_norm, emb_dim, 
			nullptr
		);

		// first residual addition 
		axpy(n_tokens * emb_dim, run_state->x_norm, run_state->x);

		/*
		SwiGLU MLP SUBLAYER
		*/
		rmsnorm(run_state->x, n_tokens, layer.ffn_norm, run_state->x_norm, eps, emb_dim);

		/*
		UP proj: w_up, w_proj   -> [4864, 896]
		w_down is [896, 4864]

		x_norm is [n_tokens, 896]

		the projection is gemm(x_norm, w_transpose)

		M = n_tokens 
		K = emb_dim 
		N = intermediate_size

		
		*/
		gemm(QWEN_NO_TRANS, QWEN_TRANS, 
	   		n_tokens, model->intermediate_size, emb_dim,
	   		run_state->x_norm, emb_dim, 
	   		layer.w_gate, emb_dim, 
	   		run_state->mlp_gate, model->intermediate_size, 
			nullptr
		);

		// silu-ing the gate projection row by row 
		// the gate projection is of the shape [n_tokens x intermediate_size]
		#pragma omp parallel for
		for(i32 t = 0; t < n_tokens; t++){
			silu(run_state->mlp_gate + t*model->intermediate_size, model->intermediate_size);
		}


		gemm(QWEN_NO_TRANS, QWEN_TRANS, 
	   		n_tokens, model->intermediate_size, emb_dim,
	   		run_state->x_norm, emb_dim, 
	   		layer.w_up, emb_dim, 
	   		run_state->mlp_up, model->intermediate_size, 
			nullptr
		);

		//	elementwise multiplication of the silu(gate proj) and up proj
		#pragma omp parallel for
		for(size_t j = 0; j < (size_t)n_tokens * model->intermediate_size; j++){
			run_state->mlp_gate[j] *= run_state->mlp_up[j];
		}


		//	matmul of the down proj weights with the elementwise multiplication
		//	run_state->mlp_gate = [n_tokens x 4864], [M, K]
		//	w_down = [896 x 4864], [N, K]
		//	M = n_tokens 
		//	N = 896 
		//	K = model->intermediate_size
		gemm(QWEN_NO_TRANS, QWEN_TRANS, 
	   		n_tokens, emb_dim, model->intermediate_size, 
	   		run_state->mlp_gate, model->intermediate_size, 
	   		layer.w_down, model->intermediate_size, 
	   		run_state->x_norm, emb_dim, 
			nullptr
		);


		//	post MLP residual addtion 
		axpy(n_tokens * emb_dim, run_state->x_norm, run_state->x);



		/*
		DUMPING THE FINAL RESIUDAL AT THE END OF EVERY LAYER.
		*/
		#ifdef LAYER_DUMP
			size_t buf_size = 128;
			char buf_name[buf_size];
			char* bufptr = buf_name;
			snprintf(bufptr, buf_size, "reference/intermediate_tensors/output/prompt1_layer_%02d_output", i+1);
			DUMP_VECTOR(run_state->x, n_tokens * emb_dim, buf_name);
		#endif // LAYER_DUMP
	}


	/*
	LOGIT CALCULATION 
	
	take the final rmsnorm of the residual, then matmul with the transpose of the token embedding table 
	tok_emb = [151936 x 896]
	x_norm  = [n_tokens x 896]
	logits  = [1, 151936] = gemm(x_norm_for_last_token, tok_emb_transpose)
	


	*/
	rmsnorm(run_state->x, n_tokens, model->final_norm, run_state->x_norm, eps, emb_dim);
	#ifdef LAYER_DUMP
		size_t buf_size = 128;
		char buf_name[buf_size];
		char* bufptr = buf_name;
		snprintf(bufptr, buf_size, "reference/intermediate_tensors/output/prompt1_layer_24_output");
		DUMP_VECTOR(run_state->x_norm, n_tokens * emb_dim, buf_name);
	#endif // LAYER_DUMP
	gemv(QWEN_NO_TRANS, model->vocab_size, emb_dim, tok_emb, emb_dim,
		 run_state->x_norm + (size_t)(n_tokens-1)*emb_dim, run_state->logits);



	



	



	#undef DUMP_VECTOR
	return QWEN_OK;
}

static i32 cmp_desc(const void* a, const void* b){
	return (((const QWEN_LOGITS*)b)->prob > ((const QWEN_LOGITS*)a)->prob) - (((const QWEN_LOGITS*)b)->prob < ((const QWEN_LOGITS*)a)->prob);
}

//	Restores the min-heap after heap[i] has changed: moves it down until both of its children are larger
static void sift_down(QWEN_LOGITS* heap, const i32 n, i32 i){
	while(2*i + 1 < n){
		i32 child = 2*i + 1;
		if(child + 1 < n && heap[child + 1].prob < heap[child].prob)	child++;
		if(heap[i].prob <= heap[child].prob)	return;
		QWEN_LOGITS temp = heap[i];
		heap[i] = heap[child];
		heap[child] = temp;
		i = child;
	}
}

i32 sample_token(f32* logits, const size_t vocab_size, const f32 temp, const i32 top_k, const f32 top_p, u64* rand_seed){

	//	GREEDY: if temp == 0 return the token with the highest probability
	i32 max_index = 0;
	for(size_t i = 1; i < vocab_size; i++)
		if (logits[i] > logits[max_index])	max_index = i;
	if((temp == 0.0f) || (top_k == 1))	return max_index;
	i32 topk = ((top_k <= 0) || (top_k > (i32)vocab_size)) ? vocab_size : top_k;
	if(*rand_seed == 0)
		*rand_seed = 1;



	/*
	TOP_K: find the topk largest logits in one pass, without sorting the vocabulary.
	buf is a min-heap: buf[0] is the smallest of the logits kept so far. A new logit only gets in by beating it.
	*/
	QWEN_LOGITS buf[topk];
	for(i32 i = 0; i < topk; i++)
		buf[i] = (QWEN_LOGITS){.prob = logits[i], .idx = i};
	for(i32 i = topk/2 - 1; i >= 0; i--)
		sift_down(buf, topk, i);
	for(size_t i = topk; i < vocab_size; i++){
		if(logits[i] > buf[0].prob){
			buf[0] = (QWEN_LOGITS){.prob = logits[i], .idx = i};
			sift_down(buf, topk, 0);
		}
	}
	qsort(buf, topk, sizeof(QWEN_LOGITS), cmp_desc);

	/*
	LOGITS -> PROBABILITIES, with temperature, for the topk tokens only.
	They are not divided by their sum, s_k. top_p and the random draw are scaled by it instead.
	*/
	const f32 inv_temp = 1.0f / temp;
	const f32 max = logits[max_index];
	f32 s_k = 0.0f;
	for(i32 i = 0; i < topk; i++){
		buf[i].prob = expf((buf[i].prob - max) * inv_temp);
		s_k += buf[i].prob;
	}
	
	/*
	TOP_P: walk the sorted buf array, adding up the probs. The moment it reaches top_p, cut it off.
	*/
	f32 s_p = 0.0f;
	i32 cutoff = topk;
	for(i32 i = 0; i < topk; i++){
		s_p += buf[i].prob;
		if(s_p >= top_p * s_k){
			cutoff = i + 1;
			break;
		} 
	}
	f32 u = randf32(rand_seed) * s_p;


	/*
	Walking the buf until the prob > u and returning that index
	*/
	s_p = 0.0f;
	for(i32 i = 0; i < cutoff; i++){
		s_p += buf[i].prob;
		if(s_p >= u){
			return buf[i].idx;
		} 
	}
	

	//	random drawing
	return buf[cutoff - 1].idx;

}




[[nodiscard]] QWEN_STATUS qwen_generate(QWEN* model, i32* token_ids, i32* seq_len, f32 temp, i32 top_k, f32 top_p, i32 max_new_tokens, u64* rand_seed, QWEN_ARENA* arena, QWEN_ON_TOKEN on_token, void* user_data){
	//	the prompt and the new tokens have to fit in the positions that the model supports
	const i32 n_prompt = *seq_len;
	if(n_prompt < 1 || max_new_tokens < 1 || max_new_tokens > MAX_POSITION_EMBEDDINGS - n_prompt)
		QWEN_FAIL(QWEN_BOUNDS_ERROR, "n_prompt %d + max_new_tokens %d: both must be >= 1, and their sum <= %d", n_prompt, max_new_tokens, MAX_POSITION_EMBEDDINGS);
	const i32 n_ctx = n_prompt + max_new_tokens;

	//	allocating the run state
	QWEN_RUN_STATE run_state = {};
	size_t mark_pre_runstate = qwen_arena_mark(arena);		// mark is the usage of the arena after model loading
	QWEN_STATUS status = qwen_runstate_alloc(&run_state, arena, n_ctx, NUM_HIDDEN_LAYERS, HIDDEN_SIZE, NUM_KV_HEADS, NUM_ATTENTION_HEADS, INTERMEDIATE_SIZE, VOCAB_SIZE, 64);
	if(status != QWEN_OK){
		qwen_arena_reset_to(arena, mark_pre_runstate);
		QWEN_FAIL(status, "qwen_runstate_alloc() failed");
	} 

	i32 next_token = 0;
	i32 n_past = 0;		//	tokens already in the KV cache

	/*
	for each of the max_new_tokens tokens to generate, stopping early at EOS: 
	-	run the tokens that are not in the KV cache yet: the whole prompt first, then one token at a time
	-	generate a token 
	-	append to the input token sequence 
	-	sequence_length++ 
	*/
	for(i32 i = 0; i < max_new_tokens; i++){
		status = qwen_forward(model, &run_state, token_ids + n_past, n_past, *seq_len - n_past, arena);
		if(status != QWEN_OK){
			qwen_arena_reset_to(arena, mark_pre_runstate);
			QWEN_FAIL(status, "qwen_model_forward() failed");
		} 
		n_past = *seq_len;
		next_token = sample_token(run_state.logits, model->vocab_size, temp, top_k, top_p, rand_seed);
		if(next_token == model->eos_token_id)	break;
		token_ids[(*seq_len)++] = next_token;
		if(on_token)	on_token(next_token, user_data);
	}
	return QWEN_OK;
}
