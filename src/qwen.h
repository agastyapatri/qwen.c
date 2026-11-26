#ifndef QWEN_SRC_QWEN_H
#define QWEN_SRC_QWEN_H
#include <stdbool.h>
#include <stdio.h>
#include <cblas.h>
#include "qwen_utils.h"


//	QWEN 2.5 0.5B CONFIGURATION: src/config/config.json
static constexpr f32 ATTENTION_DROPOUT    =  0.0;
static constexpr i32 BOS_TOKEN_ID         =  151643;
static constexpr i32 EOS_TOKEN_ID         =  151643;
static constexpr char HIDDEN_ACT[]        =  "silu";
static constexpr i32 HIDDEN_SIZE          =  896;
static constexpr f32 INITIALIZER_RANGE    =  0.02f;
static constexpr i32 INTERMEDIATE_SIZE    =  4864;
static constexpr i32 MAX_WINDOW_LAYERS    =  24;
static constexpr char MODEL_TYPE[]        =  "qwen2";
static constexpr i32 NUM_ATTENTION_HEADS  =  14;
static constexpr i32 NUM_HIDDEN_LAYERS    =  24;
static constexpr i32 NUM_KEY_VALUE_HEADS  =  2;
static constexpr f64 RMS_NORM_EPS         =  1e-06;
static constexpr f32 ROPE_THETA           =  1000000.0;
static constexpr f32 SLIDING_WINDOW       =  32768;
static constexpr bool TIE_WORD_EMBEDDINGS =  true;
static constexpr char TORCH_DTYPE[]       =  "bfloat16";
static constexpr bool USE_CACHE           =  true;
static constexpr bool USE_MROPE           =  false;
static constexpr i32 VOCAB_SIZE           =  151936;
static constexpr f64 PI                   =  3.14159265358979323846;
static constexpr i32 NUM_QUERY_HEADS      =  14 ;
static constexpr i32 NUM_KV_HEADS         =  2 ;
static constexpr bool USE_SLIDING_WINDOW  =  false;
static constexpr char TRANSFORMERS_VERSION[] =  "4.40.1";
static constexpr i32 MAX_POSITION_EMBEDDINGS =  32768;


typedef struct {
	f32* attn_norm;	// model.layers.idx.input_layernorm.weight
	f32* wq;		// model.layers.idx.self_attn.q_proj.weight	
	f32* bq;        // model.layers.idx.self_attn.q_proj.bias					
	f32* wk;		// model.layers.idx.self_attn.k_proj.weight
	f32* bk; 		// model.layers.idx.self_attn.k_proj.bias 
	f32* wv; 		// model.layers.idx.self_attn.v_proj.weight
	f32* bv; 		// model.layers.idx.self_attn.v_proj.bias 
	f32* wo; 		// model.layers.idx.self_attn.o_proj.weight
	f32* ffn_norm;  // model.layers.idx.post_attn_layernorm.weight
	f32* w_gate;    // model.layers.idx.mlp.gate_proj.weight
	f32* w_up;		// model.layers.idx.mlp.up_proj.weight
	f32* w_down;    // model.layers.idx.mlp.down_proj.weight
} QWEN_LAYER;

typedef struct QWEN {
	f32* embed                  ; 
	f32* final_norm             ;
	f32 attention_dropout       ;
	i32 bos_token_id            ;
	i32 eos_token_id            ;
	i32 hidden_size             ;
	f32 initializer_range       ;
	i32 intermediate_size       ;
	i32 max_window_layers       ;
	i32 num_attention_heads     ;
	i32 num_hidden_layers       ;
	i32 num_key_value_heads     ;
	f64 rms_norm_eps            ;
	f32 rope_theta              ;
	f32 sliding_window          ;
	bool tie_word_embeddings    ;
	bool use_cache              ;
	bool use_mrope              ;
	i32 vocab_size              ;
	i32 num_query_heads         ;
	i32 num_kv_heads            ;
	bool use_sliding_window     ;
	i32 max_position_embeddings ;
	QWEN_LAYER* layers          ;
} QWEN;


[[nodiscard]] QWEN_STATUS qwen_model_init(QWEN* model);






[[nodiscard]] QWEN_STATUS qwen_model_load(QWEN* model, QWEN_MODEL_METADATA* metadata, QWEN_ARENA* arena, const u8* safetensor_data);












#endif
