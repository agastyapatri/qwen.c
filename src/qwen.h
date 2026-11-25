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



//	a single layer of the qwen forward pass 
typedef struct {
	f32* attn_norm; 
	f32* wq;
	f32* bq;
	f32* wk;
	f32* bk;
	f32* wv;
	f32* bv;
	f32* wo;
	f32* ffn_norm;
	f32* w_gate; 
	f32* w_up;
	f32* w_down;
} QWEN_LAYER ;

typedef struct {
	f32* embed;
	f32* final_norm;
	f32* lm_head;
	QWEN_LAYER hidden_layers[NUM_HIDDEN_LAYERS];
	QWEN_ARENA* arena;
} QWEN_WEIGHTS;
















#endif
