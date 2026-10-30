#ifndef QWEN_SRC_QWEN_H
#define QWEN_SRC_QWEN_H
#include <stdint.h>
#include <cblas.h>
#define ALIGNMENT 64
#define ATTENTION_DROPOUT 0.0
#define BOS_TOKEN_ID 151643
#define EOS_TOKEN_ID 151643
#define HIDDEN_ACT "silu"
#define HIDDEN_SIZE 896
#define INITIALIZER_RANGE 0.02
#define INTERMEDIATE_SIZE 4864
#define MAX_POSITION_EMBEDDINGS 32768
#define MAX_WINDOW_LAYERS 24
#define MODEL_TYPE "qwen2"
#define NUM_ATTENTION_HEADS 14
#define NUM_HIDDEN_LAYERS 24
#define NUM_KEY_VALUE_HEADS 2
#define RMS_NORM_EPS 1e-06
#define ROPE_THETA 1000000.0
#define SLIDING_WINDOW 32768
#define TIE_WORD_EMBEDDINGS true
#define TORCH_DTYPE "bfloat16"
#define TRANSFORMERS_VERSION "4.40.1"
#define USE_CACHE true
#define USE_MROPE false
#define USE_SLIDING_WINDOW false
#define VOCAB_SIZE 151936

typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t i32;
typedef int64_t i64;
typedef float f32;
typedef double f64;

//	purely manages the raw heap allocation lifetime
typedef struct float_data {
	u32 capacity; 
	u32* ref_count;
	f32* data; 
} float_data;


typedef struct tensor {
	u32 ndim;
	u32 size;
	u32 shape[4];
	u32 strides[4];
	float_data* store;
	f32* data;
} tensor;







void print();
#endif
