#ifndef QWEN_SRC_QWEN_H
#define QWEN_SRC_QWEN_H
#include <stdbool.h>
#include "qwen_utils.h"

#define QWEN_MATH_IMPLEMENTATION
#include "qwen_math.h"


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



/*Each hidden layer of qwen2.5-0.5B has a fixed structure
	-	model.layers.idx.input_layernorm.weight
	-	model.layers.idx.self_attn.q_proj.weight	
	-	model.layers.idx.self_attn.q_proj.bias					
	-	model.layers.idx.self_attn.k_proj.weight
	-	model.layers.idx.self_attn.k_proj.bias 
	-	model.layers.idx.self_attn.v_proj.weight
	-	model.layers.idx.self_attn.v_proj.bias 
	-	model.layers.idx.self_attn.o_proj.weight
	-	model.layers.idx.post_attn_layernorm.weight
	-	model.layers.idx.mlp.gate_proj.weight
	-	model.layers.idx.mlp.up_proj.weight
	-	model.layers.idx.mlp.down_proj.weight
*/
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
} QWEN_LAYER;

/*
QWEN 2.5-0.5B HAS AN INPUT EMBEDDING TRANSFORMATION, 24 HIDDEN LAYERS, AND AN OUTPUT NORM TRANSFORM.

-	f32* embed                  : token embedding lookup table 
-	f32* final_norm             : final norm layer after the 24 decoder transformer layers
-	QWEN_LAYER* layers          : array of 24 transformer layers
*/
typedef struct QWEN {
	f32* embed                  ; 
	f32* final_norm             ;
	QWEN_LAYER* layers          ;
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
} QWEN;





/*
Struct defining the intermedate state during the forward pass of a token.

	-	f32* x: Residual stream, holds the token's hidden state across all 24 layers. It is read-only and operated upon
	-	f32* xb: Scratch for the normalized copy of QWEN_RUN_STATE->x
	-	f32* q: Current token's query: 
	-	f32* k:
	-	f32* v:
	-	f32* att:
	-	f32* hb:
	-	f32* hb2:
	-	f32* logits:
*/
typedef struct {
    f32* x;      // hidden_size             
    f32* xb;     // hidden_sizej
    f32* q;      // hidden_size
    f32* k;      // num_kv_heads * 64
    f32* v;      // num_kv_heads * 64
    f32* att;    // num_attention_heads * max_seq               
    f32* hb;     // 4864                
    f32* hb2;    // 4864     
    f32* logits; // 151936           
} QWEN_RUN_STATE;

/*
This function initializes QWEN_MODEL config with some defaults from config.json + sets the data buffers to nullptr
*/
[[nodiscard]] QWEN_STATUS qwen_model_init(QWEN* model);



/*
Loading the model weights from safetensors into QWEN_MODEL->QWEN_LAYER->f32 buffer.

Important: this function converts bfloat16 (the default datatype in this model.safetensors) to float32

-	QWEN_MODEL* model: pointer to the QWEN_MODEL in which the weights must be stored 
-	QWEN_MODEL_METADATA* metadata: table of tensor metadata extracted from model.safetensors
-	QWEN_ARENA* arena: memory arena in which the model weights will be stored


*/
[[nodiscard]] QWEN_STATUS qwen_model_load(QWEN* model, QWEN_MODEL_METADATA* metadata, QWEN_ARENA* arena);



/**********************************
QWEN FORWARD PASS 
**********************************/



//	gated logic for the attention sublayer in a decoder block
[[nodiscard]] QWEN_STATUS qwen_attention_forward();



//	Feed forward in a decoder block
[[nodiscard]] QWEN_STATUS qwen_ffn_forward();



[[nodiscard]] QWEN_STATUS qwen_decoder_forward(QWEN_LAYER* decoder_block, QWEN_RUN_STATE* input);











#endif
