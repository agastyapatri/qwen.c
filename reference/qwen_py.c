// qwen_py.c: tiny wrapper so Python (ctypes) can call qwen_model_load().
// Build (Linux):  cc -std=c2x -O2 -shared -fPIC -Isrc src/qwen_py.c src/qwen.c -o libqwen_py.so
// Build (macOS):  same, but output libqwen_py.dylib
#define _DEFAULT_SOURCE             // clock_gettime + MAP_ANONYMOUS under -std=c2x on Linux
#define QWEN_UTILS_IMPLEMENTATION
#include "qwen.h"
#include <string.h>
#include <time.h>

static QWEN_ARENA          arena;
static const u8*           file_data;
static size_t              file_size;
static QWEN_MODEL_METADATA metadata;
static QWEN                model;

// Does everything main.c does (arena, mmap, header parse, weight load).
// Returns the seconds it took, or -1 on failure.
double qwen_py_load(const char* path){
	struct timespec t0, t1;
	clock_gettime(CLOCK_MONOTONIC, &t0);
	if(qwen_arena_init(&arena, 2*GiB) != QWEN_OK)                                    return -1;
	if(qwen_safetensors_open(path, &file_data, &file_size) != QWEN_OK)               return -1;
	if(qwen_safetensors_read_metadata(file_data, file_size, &metadata, &arena) != QWEN_OK) return -1;
	if(qwen_model_init(&model) != QWEN_OK)                                           return -1;
	if(qwen_model_load(&model, &metadata, &arena) != QWEN_OK)                        return -1;
	clock_gettime(CLOCK_MONOTONIC, &t1);
	return (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
}

void qwen_py_free(void){
	QWEN_STATUS s;
	if(file_data){ s = qwen_safetensors_close(file_data, file_size); (void)s; }
	if(arena.base){ s = qwen_arena_destroy(&arena); (void)s; }
	file_data = nullptr;
	file_size = 0;
	memset(&model, 0, sizeof(model));
	memset(&metadata, 0, sizeof(metadata));
}

// Returns the f32 buffer your loader produced for a safetensors tensor name, or NULL.
const f32* qwen_py_get(const char* name){
	if(!strcmp(name, "model.embed_tokens.weight")) return model.embed;
	if(!strcmp(name, "model.norm.weight"))         return model.final_norm;

	int l = 0, n = 0;
	if(sscanf(name, "model.layers.%d.%n", &l, &n) != 1 || n == 0) return nullptr;
	if(!model.layers || l < 0 || l >= model.num_hidden_layers)    return nullptr;
	const QWEN_LAYER* L = &model.layers[l];
	const char* s = name + n;

	if(!strcmp(s, "input_layernorm.weight"))          return L->attn_norm;
	if(!strcmp(s, "self_attn.q_proj.weight"))         return L->wq;
	if(!strcmp(s, "self_attn.q_proj.bias"))           return L->bq;
	if(!strcmp(s, "self_attn.k_proj.weight"))         return L->wk;
	if(!strcmp(s, "self_attn.k_proj.bias"))           return L->bk;
	if(!strcmp(s, "self_attn.v_proj.weight"))         return L->wv;
	if(!strcmp(s, "self_attn.v_proj.bias"))           return L->bv;
	if(!strcmp(s, "self_attn.o_proj.weight"))         return L->wo;
	if(!strcmp(s, "post_attention_layernorm.weight")) return L->ffn_norm;
	if(!strcmp(s, "mlp.gate_proj.weight"))            return L->w_gate;
	if(!strcmp(s, "mlp.up_proj.weight"))              return L->w_up;
	if(!strcmp(s, "mlp.down_proj.weight"))            return L->w_down;
	return nullptr;
}
