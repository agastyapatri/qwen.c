/*
This file contains the interface for qwen.c 
-	model struct 
-	weight loading 
-	forward pass 
-	
*/
#pragma once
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




typedef struct { f32 prob;i32 idx;} QWEN_LOGITS;

/*
Struct defining the intermedate state during the forward pass of a token.

	-	f32* x: Read only residual stream: [n_tokens, 896]
	-	f32* h:	Scratch copy of the residual stream to be operated upon: [n_tokens, 896]
	-	f32* q: query projections: [n_tokens, 896]
	-	f32* k: KV cache, rotated keys: [num_layers, n_ctx, 128]
	-	f32* v: KV cache, values: [num_layers, n_ctx, 128]
	-	f32* att: attention scores
	-	f32* hb:  [n_tokens, 4864]
	-	f32* hb2: [n_tokens, 4864]
	-	f32* logits: [1, 151936]
	-	i32 n_ctx: capacity of the KV cache, in tokens
*/
typedef struct {
    f32* x;      
    f32* x_norm;     
    f32* q;      
    f32* k;      
    f32* v;      
	f32* o;
    f32* attn_scores;    
    f32* mlp_gate;     
    f32* mlp_up;    
    f32* logits; 
	i32 kv_dim;
	i32 n_ctx;
} QWEN_RUN_STATE;


/*
Allocating memory for and initializing a QWEN_RUN_STATE object
*/
[[nodiscard]] QWEN_STATUS qwen_runstate_alloc(QWEN_RUN_STATE* run_state, QWEN_ARENA* arena, const size_t n_ctx, const i32 num_layers, const i32 emb_dim, const i32 num_kv_heads, const i32 num_attention_heads,const i32 mlp_intermediate_size,const i32 vocab_size,const i32 head_dim);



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




/*
QWEN FORWARD PASS

-	QWEN* model: the initialized model, with loaded weights 
-	i32* token_ids: the new tokens only. Everything before them is read from the KV cache
-	i32 n_past: position of token_ids[0] in the sequence = number of tokens already in the KV cache
-	i32 n_tokens: number of new tokens
-	f32* out: output logits
*/
[[nodiscard]] QWEN_STATUS qwen_forward(const QWEN* restrict model, QWEN_RUN_STATE* restrict run_state, const i32* restrict token_ids, const i32 n_past, const i32 n_tokens, QWEN_ARENA* arena);





/*
Sampling from the output logits

1.	find the index of the largest logit -> token with the highest probability '

2.	if temp == 0
	-	return the index. 
		
3.	if temp != 0
	-	Apply top_k: select the K largest logits, with their indices, and ignore everything else
	-	scale them with 1.0/temp and exponentiate. This is their softmax, up to a constant factor
	-	Apply top_p: walk down the remaining tokens in descending probability order and keep the smallest set whose cumulative probability reaches the value "p"
	-	Draw one randomly from that final distribution 
	-	Return that final token
*/
i32 sample_token(f32* logits, const size_t vocab_size, const f32 temp, const i32 top_k, const f32 top_p, u64* rand_seed);







typedef void (*QWEN_ON_TOKEN)(i32 token_id, void* user_data);

/*
Generating up to max_new_tokens tokens. Stops early at EOS.

-	i32* token_ids: the prompt. The generated tokens are appended to it, so it needs room for *seq_len + max_new_tokens
-	i32* seq_len: length of the prompt on entry, prompt + generated tokens on return
-	i32 max_new_tokens: *seq_len + max_new_tokens cannot be larger than MAX_POSITION_EMBEDDINGS
*/
[[nodiscard]]QWEN_STATUS qwen_generate(QWEN* model, i32* token_ids, i32* seq_len, f32 temp, i32 top_k, f32 top_p, i32 max_new_tokens, u64* rand_seed, QWEN_ARENA* arena, QWEN_ON_TOKEN on_token, void* user_data);
