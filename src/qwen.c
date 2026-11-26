#include "qwen.h" 
#include <stddef.h>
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
	model->num_key_value_heads     = NUM_KEY_VALUE_HEADS;  
	model->rms_norm_eps            = RMS_NORM_EPS;  
	model->rope_theta              = ROPE_THETA;  
	model->sliding_window          = SLIDING_WINDOW;  
	model->tie_word_embeddings     = TIE_WORD_EMBEDDINGS;  
	model->use_cache               = USE_CACHE;  
	model-> use_mrope              = USE_MROPE;  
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




QWEN_STATUS qwen_model_load(QWEN* model, QWEN_MODEL_METADATA* metadata, QWEN_ARENA* arena, const u8* safetensor_data){
#define NUM_BF16(tensor)	(tensor->nbytes / 2)
	if(!(model && metadata && metadata->tensors && arena)) QWEN_FAIL(QWEN_NULLPTR_ERROR, "NULL argument(s) provided");
	// QWEN_STATUS status = qwen_arena_alloc_f32(arena, &out, );
	/*
	 *	For tensor in metadata.tensors:
	 *		find which layer it belongs to, via name matching
	 *		find the type of weight tensor it is, via name matching
	 *		load into a temporary buffer
	 */
	const size_t entry_mark = qwen_arena_mark(arena); 	// bookmark for re-setting the arena offset upon a failed allocation
	size_t start = entry_mark;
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
	if(status != QWEN_OK)	QWEN_FAIL(status, "Arena allocation failed for input embeddings");
	for(size_t i = 0; i < NUM_BF16(input_embedding_tensor); i++){
		const u16* src = (const u16*)input_embedding_tensor->data_offset;
		input_embedding[i] = bf16_to_f32(*src);
	}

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
			const i32   current_tensor_nbytes     = metadata->tensors[j].nbytes;

			//	collecting the name to correctly isolate the layer data
			char current_tensor_name[64]; 
			for(i32 k = 0; k < current_tensor_name_len; k++)
				current_tensor_name[k] = *(current_tensor_name_start + k);
			current_tensor_name[current_tensor_name_len] = '\0';

			//	if the current layer tensor table is found, collect the next 12
			if(!strcmp(current_tensor_name, input_layernorm_weight)){
				QWEN_LAYER* current_layer = layers + i;
				if(j + 11 > num_tensors)
					QWEN_FAIL(QWEN_BOUNDS_ERROR, "model.safetensors JSON metadata is in an unexpected / broken format");

				/*
				 *	TEMP STRUCTS TO CALCULATE NUMBER OF FLOATING POINT ELEMENTS LATER VIA QWEN_TENSOR_DESC->NBYTES / sizeof(float32)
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

				for(size_t i = 0; i < NUM_BF16(tensor_input_layernorm_weight); i++){
					const u16* src =(const u16*)tensor_input_layernorm_weight->data_offset; 
					attn_norm[i] = bf16_to_f32(*src);
				} 

				status  = qwen_arena_alloc_f32(arena, &wq, NUM_BF16(tensor_q_proj_weight));
				if(status != QWEN_OK) QWEN_FAIL(status, "Arena allocation failed during model.safetensor parameter loading");
				for(size_t i = 0; i < NUM_BF16(tensor_q_proj_weight); i++){
					const u16* src = (const u16*)tensor_q_proj_weight->data_offset;
					wq[i] = bf16_to_f32(*src);
				}

				status  = qwen_arena_alloc_f32(arena, &bq, NUM_BF16(tensor_q_proj_bias));
				if(status != QWEN_OK) QWEN_FAIL(status, "Arena allocation failed during model.safetensor parameter loading");
				for(size_t i = 0; i < NUM_BF16(tensor_q_proj_bias); i++){
					const u16* src = (const u16*)tensor_q_proj_bias->data_offset;
					bq[i] = bf16_to_f32(*src);
				}

				status  = qwen_arena_alloc_f32(arena, &wk, NUM_BF16(tensor_k_proj_weight));
				if(status != QWEN_OK) QWEN_FAIL(status, "Arena allocation failed during model.safetensor parameter loading");
				for(size_t i = 0; i < NUM_BF16(tensor_k_proj_weight); i++){
					const u16* src = (const u16*)tensor_k_proj_weight->data_offset;
					wk[i] = bf16_to_f32(*src);
				}

				status  = qwen_arena_alloc_f32(arena, &bk, NUM_BF16(tensor_k_proj_bias));
				if(status != QWEN_OK) QWEN_FAIL(status, "Arena allocation failed during model.safetensor parameter loading");
				for(size_t i = 0; i < NUM_BF16(tensor_k_proj_bias); i++){
					const u16* src = (const u16*)tensor_k_proj_bias->data_offset;
					bk[i] = bf16_to_f32(*src);
				}

				status  = qwen_arena_alloc_f32(arena, &wv, NUM_BF16(tensor_v_proj_weight));
				if(status != QWEN_OK) QWEN_FAIL(status, "Arena allocation failed during model.safetensor parameter loading");
				for(size_t i = 0; i < NUM_BF16(tensor_v_proj_weight); i++){
					const u16* src = (const u16*)tensor_v_proj_weight->data_offset;
					wv[i] = bf16_to_f32(*src);
				}

				status  = qwen_arena_alloc_f32(arena, &bv, NUM_BF16(tensor_v_proj_bias));
				if(status != QWEN_OK) QWEN_FAIL(status, "Arena allocation failed during model.safetensor parameter loading");
				for(size_t i = 0; i < NUM_BF16(tensor_v_proj_bias); i++){
					const u16* src = (const u16*)tensor_v_proj_bias->data_offset;
					bv[i] = bf16_to_f32(*src);
				}

				status  = qwen_arena_alloc_f32(arena, &wo, NUM_BF16(tensor_o_proj_weight));
				if(status != QWEN_OK) QWEN_FAIL(status, "Arena allocation failed during model.safetensor parameter loading");
				for(size_t i = 0; i < NUM_BF16(tensor_o_proj_weight); i++){
					const u16* src = (const u16*)tensor_o_proj_weight->data_offset;
					wo[i] = bf16_to_f32(*src);
				}

				status  = qwen_arena_alloc_f32(arena, &ffn_norm, NUM_BF16(tensor_postattention_ln_weight));
				if(status != QWEN_OK) QWEN_FAIL(status, "Arena allocation failed during model.safetensor parameter loading");
				for(size_t i = 0; i < NUM_BF16(tensor_postattention_ln_weight); i++){
					const u16* src = (const u16*)tensor_postattention_ln_weight->data_offset;
					ffn_norm[i] = bf16_to_f32(*src);
				}

				status  = qwen_arena_alloc_f32(arena, &w_gate, NUM_BF16(tensor_gate_proj_weight));
				if(status != QWEN_OK) QWEN_FAIL(status, "Arena allocation failed during model.safetensor parameter loading");
				for(size_t i = 0; i < NUM_BF16(tensor_gate_proj_weight); i++){
					const u16* src = (const u16*)tensor_gate_proj_weight->data_offset;
					w_gate[i] = bf16_to_f32(*src);
				}

				status  = qwen_arena_alloc_f32(arena, &w_up, NUM_BF16(tensor_up_proj_weight));
				if(status != QWEN_OK) QWEN_FAIL(status, "Arena allocation failed during model.safetensor parameter loading");
				for(size_t i = 0; i < NUM_BF16(tensor_up_proj_weight); i++){
					const u16* src = (const u16*)tensor_up_proj_weight->data_offset;
					w_up[i] = bf16_to_f32(*src);
				}

				status  = qwen_arena_alloc_f32(arena, &w_down, NUM_BF16(tensor_down_proj_weight));
				if(status != QWEN_OK) QWEN_FAIL(status, "Arena allocation failed during model.safetensor parameter loading");
				for(size_t i = 0; i < NUM_BF16(tensor_down_proj_weight); i++){
					const u16* src = (const u16*)tensor_down_proj_weight->data_offset;
					w_down[i] = bf16_to_f32(*src);
				}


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
				layers[i] = *current_layer;
				break;
			}
		}
	}
	f32* final_norm = nullptr; 
	QWEN_TENSOR_DESC* final_norm_tensor =  metadata->tensors + num_tensors - 1;
	status = qwen_arena_alloc_f32(arena, &final_norm, NUM_BF16(final_norm_tensor));
	if(status != QWEN_OK)	QWEN_FAIL(status, "Arena allocation failed for final norm");
	for(size_t i = 0; i < NUM_BF16(final_norm_tensor); i++){
		const u16* src = (const u16*)final_norm_tensor->data_offset;
		final_norm[i] = bf16_to_f32(*src);
	}

	model->layers     = layers;
	model->embed      = input_embedding;
	model->final_norm = final_norm;


	#undef FAIL_RESET
	return QWEN_OK;
#undef NUM_BF16
}
