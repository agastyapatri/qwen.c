#include "qwen.h" 
#include <string.h>


[[nodiscard]] QWEN_STATUS qwen_model_init(QWEN* model){
	if(!model) 	QWEN_FAIL(QWEN_NULLPTR_ERROR, "Argument is NULL");
	model->config->attention_dropout       = ATTENTION_DROPOUT;  
	// model->config->bos_token_id            = BOS_TOKEN_ID;  
	// model->config->eos_token_id            = EOS_TOKEN_ID;  
	// model->config->hidden_size             = HIDDEN_SIZE;  
	// model->config->initializer_range       = INITIALIZER_RANGE;  
	// model->config->intermediate_size       = INTERMEDIATE_SIZE;  
	// model->config->max_window_layers       = MAX_WINDOW_LAYERS;  
	// model->config->num_attention_heads     = NUM_ATTENTION_HEADS;  
	// model->config->num_hidden_layers       = NUM_HIDDEN_LAYERS;  
	// model->config->num_key_value_heads     = NUM_KEY_VALUE_HEADS;  
	// model->config->rms_norm_eps            = RMS_NORM_EPS;  
	// model->config->rope_theta              = ROPE_THETA;  
	// model->config->sliding_window          = SLIDING_WINDOW;  
	// model->config->tie_word_embeddings     = TIE_WORD_EMBEDDINGS;  
	// model->config->use_cache               = USE_CACHE;  
	// model->config-> use_mrope              = USE_MROPE;  
	// model->config->vocab_size              = VOCAB_SIZE;  
	// model->config->num_query_heads         = NUM_QUERY_HEADS;  
	// model->config->num_kv_heads            = NUM_KV_HEADS;  
	// model->config->use_sliding_window      = USE_SLIDING_WINDOW;   
	// model->config->max_position_embeddings = MAX_POSITION_EMBEDDINGS;  
	model->embed      = nullptr;
	model->final_norm = nullptr; 
	model->layers     = nullptr;
	return QWEN_OK;
}





QWEN_STATUS qwen_model_load(QWEN* model, QWEN_MODEL_METADATA* metadata, QWEN_ARENA* arena, const u8* safetensor_data, const i32 num_layers){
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
	f32* embedding = nullptr; 



	for(i32 i = 0; i < metadata->num_tensors; i++){
		QWEN_TENSOR_DESC* tensor = &metadata->tensors[i];
		char name[64];	//	key for assigning the model tensor
		for(i32 j = 0; j < tensor->name_len; j++){
			name[j] = tensor->name[j];
		}
		name[tensor->name_len] = '\0';
		printf("%s\n", name);
	}
	
	//	for i in range num_layers: 
	//		find the metadata->tensors[i] from matching the name of the tensor
	//		find the data via metadata->tensors[i].data_offset, metadata->tensors[i].nbytes, 
	//		


	



	#undef FAIL_RESET
	return QWEN_OK;
}
