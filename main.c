#include "qwen.h"
#include <stddef.h>
#include <stdlib.h>
#include <time.h>

#define QWEN_UTILS_IMPLEMENTATION
#include "qwen_utils.h"

static constexpr char MODEL_SAFETENSOR_PATH[] = "src/assets/model.safetensors";


#define JSMN_STATIC
#include "jsmn.h"

[[nodiscard]]
QWEN_STATUS qwen_safetensors_read_metadata(const u8* base, size_t size, QWEN_MODEL_METADATA* metadata, QWEN_ARENA* arena);



int main(int argc, char* argv[]){
	char *help = "";
	QWEN_CONFIG config = {.temperature = 0.0f, .top_p = 0.9f, .top_k = 1, .input = "", .seed = 0};
	QWEN_OPTION options[] = {
		{.short_name = 'h', .long_name = "help",        .dtype = ARG_STR,  .help = "Print the usage of the qwen CLI", .target = &help},
		{.short_name = 't', .long_name = "temperature", .dtype = ARG_FLOAT,  .help = "Sampling temperature, default = 0.0f", .target = &(config.temperature)},
		{.short_name = 'p', .long_name = "top_p",       .dtype = ARG_FLOAT,  .help = "Top-P sampling value, default = 0.9f", .target = &(config.top_p)},
		{.short_name = 'k', .long_name = "top_k",       .dtype = ARG_INT,  .help = "Top-K sampling value, default = 0.9f", .target = &(config.top_k)},
		{.short_name = 'i', .long_name = "input",       .dtype = ARG_STR,  .help = "Input prompt, default = nullptr", .target = &(config.input)},
		{.short_name = 's', .long_name = "seed",        .dtype = ARG_INT,  .help = "Random seed, default = 0", .target = &(config.seed)},
	};


	constexpr i32 arg_count = (int)sizeof(options)/sizeof(options[0]);
	QWEN_STATUS status = QWEN_ARGPARSE(argc, argv, options, arg_count);
	if(status != QWEN_OK){
		QWEN_USAGE(options, arg_count);
		printf("\n");
		QWEN_FAIL(QWEN_ARG_FORMAT_ERROR, "qwen CLI error");
		return EXIT_FAILURE;
	}


	//	loading the memory arena 
	QWEN_ARENA arena; 
	status = qwen_arena_init(&arena, 2*GiB); //	2 * 1024 * 1024 * 1024 bytes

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
	status = qwen_safetensors_read_metadata(safetensor_data, file_size, &metadata, &arena);
	if(status != QWEN_OK)	QWEN_FAIL(status, "%s JSON header parsing failed", MODEL_SAFETENSOR_PATH);
	for(i32 i = 0; i < metadata.num_tensors; i++){
		printf("%d, %zu, %zu, %zu\n", metadata.tensors[i].ndim, metadata.tensors[i].shape[0], metadata.tensors[i].shape[1], metadata.tensors[i].nbytes);
	}



	
	status = qwen_safetensors_close(safetensor_data, file_size);
	if(status != QWEN_OK)	QWEN_FAIL(status, "%s closing failed", MODEL_SAFETENSOR_PATH);
	status = qwen_arena_destroy(&arena);
	return EXIT_SUCCESS;
}





/*	READING THE SAFETENSORS FILE 
 *	this function depends on jsmn.h (https://github.com/zserge/jsmn) 
 *
 *	A safetensors file is structured as : 
	 [ 8 bytes ][ N bytes][ rest of file]
	    |            |          |
	header size  JSON header  raw tensor bytes

 *	The JSON header looks like: 
{
  "__metadata__": {"format": "pt"},
  "model.layers.0.self_attn.q_proj.weight": {
	"dtype": "BF16",
	"shape": [896, 896],
	"data_offsets": [1234, 1622826]
  },
  ...
}
 *
 */
static bool tok_eq(const char* js, const jsmntok_t* t, const char* s){
	size_t n = strlen(s);
	return t->type == JSMN_STRING 
		&& (size_t)(t->end - t->start) == n
		&& memcmp(js + t->start, s, n) == 0;
}

static bool tok_u64(const char* js, const jsmntok_t* t, u64* out){
	if(t->type != JSMN_PRIMITIVE) return false; 
	u64 v = 0; 
	for(i32 p = t->start; p < t->end; p++){
		char c = js[p];
		if(c < '0' || c > '9') return false;
		v = v*10 + (u64)(c - '0');
	}
	*out = v;
	return true;
}

static inline char* tok_type(const jsmntok_t* t){
	switch (t->type) {
		case JSMN_PRIMITIVE:
			return "JSMN_PRIMITIVE";
		case JSMN_STRING:
			return "JSMN_STRING";
		case JSMN_ARRAY:
			return "JSMN_ARRAY";
		case JSMN_OBJECT:
			return "JSMN_OBJECT";
		case JSMN_UNDEFINED:
			return "JSMN_UNDEFINED";
	}
	return nullptr;
}



QWEN_STATUS qwen_safetensors_read_metadata(const u8* base, size_t size, QWEN_MODEL_METADATA* metadata, QWEN_ARENA* arena){
	// size_t offset = 0;
	if(!(base && metadata && arena))
		QWEN_FAIL(QWEN_NULLPTR_ERROR, "Argument(s) is NULL");
	//	the JSON header length is given by the first 8 bytes of the data buffer
	u64 N = 0;		
	memcpy(&N, base, sizeof(u64));
	if(8 + N >= size)
		QWEN_FAIL(QWEN_BOUNDS_ERROR, "size provided is smaller than sizeof(uint64_t): %zu > %zu", 8+N, size);


	//	loading the json parser via jsmn
	const char* json_data = (const char*)base + 8; 
	jsmn_parser parser;
	jsmn_init(&parser);

	//	counting the number of tokens 
	i32 num_tokens = jsmn_parse(&parser, json_data, (size_t)N, nullptr, 0);
	if(num_tokens < 1)
		QWEN_FAIL(QWEN_JSON_PARSE_ERROR, "JSON parsing failed in model.safetensors");

	//	tokenizing into a single flat buffer
	jsmntok_t tokens[num_tokens];
	jsmn_init(&parser);  
	i32 parsed = jsmn_parse(&parser, json_data, (size_t)N, tokens, num_tokens);
	if(parsed != num_tokens || tokens[0].type != JSMN_OBJECT)
		QWEN_FAIL(QWEN_JSON_PARSE_ERROR, "JSON parsing failed in model.safetensors");


	const i32 NUM_TENSORS = (tokens[0].type == JSMN_OBJECT) ? tokens[0].size - 1 : 0;
	const size_t entry_mark = qwen_arena_mark(arena); 	// bookmark for re-setting the arena offset upon a failed allocation
	#define FAIL_RESET(code, ...) do { \
		qwen_arena_reset_to(arena, entry_mark); \
		QWEN_FAIL((code), __VA_ARGS__); } while (0)

	//	allocating the array of tensors
	QWEN_TENSOR_DESC* _tensors = nullptr; // local variable for arena alloc
	QWEN_STATUS alloc_status = qwen_arena_alloc_u8(arena, (u8**)&_tensors, NUM_TENSORS * sizeof(QWEN_TENSOR_DESC));
	if(alloc_status != QWEN_OK){
		QWEN_FAIL(QWEN_ALLOC_ERROR, "Arena allocation failed for the QWEN_TENSOR_DESC array");
	} 

	//	reading the tensor info from the safetensors file into the metadata table.
	i32 idx = 0;		// 0 <= idx < 290
	for(i32 i = 0; i < num_tokens; i++){
		const jsmntok_t* current_token = &(tokens[i]); 
		if(tok_eq(json_data, current_token, "__metadata__") || 
			tok_eq(json_data, current_token, "format")      || 
			tok_eq(json_data, current_token, "pt")){
			continue;
		}


		//	check if the current token is a model tensor
		bool IS_CURRENT_MODEL_WEIGHT = false;
		if(current_token->type == JSMN_STRING){
			if(current_token->end - current_token->start < 0){
				FAIL_RESET(QWEN_JSON_PARSE_ERROR, "Invalid start / end offsets in safetensor JSON header");
			} 
			// create the name of the token here
			// for(i32 _k = current_token->start; _k < current_token->end; _k++){
			// 	name[i] =  *(json_data + _k);
			// }
			IS_CURRENT_MODEL_WEIGHT = !(memcmp(json_data + current_token->start, "model.", 6));
		}


		//	if it is a model weight, extract and increment i to the end of params
		if(!IS_CURRENT_MODEL_WEIGHT)	continue;
		if(idx >= NUM_TENSORS)
			FAIL_RESET(QWEN_JSON_PARSE_ERROR, "Found more tensors than the top level keys (%d)", NUM_TENSORS);
		/* 
		A typical model weight JSON object looks like this. Length can vary depending on the shape of the weight matrix. 
			JSMN_STRING
				JSMN_OBJECT
				JSMN_STRING
				JSMN_STRING
				JSMN_STRING
				JSMN_ARRAY
				JSMN_PRIMITIVE
				JSMN_PRIMITIVE
				JSMN_STRING
				JSMN_ARRAY
				JSMN_PRIMITIVE
				JSMN_PRIMITIVE
		I have to iterate through this array, extract all the info as i go along
		*/
		u64 tensor_shapes[4] = {0, 0, 0, 0};   // shape0, shape1, offset_start, offset_end
		i32 ndim = 0;
		bool ok = false;
		bool is_weight_2d = (tokens[i + 7].type == JSMN_PRIMITIVE);
		if(is_weight_2d){
			ndim = 2;
			const jsmntok_t* shape0 = &(tokens[i + 6]);
			const jsmntok_t* shape1 = &(tokens[i + 7]);
			const jsmntok_t* offset_start = &(tokens[i + 10]);
			const jsmntok_t* offset_end = &(tokens[i + 11]);

			// if the shape token contains corrupted / unexpected data, fail
			ok = tok_u64(json_data, shape0, &(tensor_shapes[0]))       && 
				 tok_u64(json_data, shape1, &(tensor_shapes[1]))       && 
				 tok_u64(json_data, offset_start, &(tensor_shapes[2])) && 
				 tok_u64(json_data, offset_end, &(tensor_shapes[3]));
			i+=11;

		}else{
			ndim  = 1;
			const jsmntok_t* shape0 = &(tokens[i + 6]);
			const jsmntok_t* offset_start = &(tokens[i + 9]);
			const jsmntok_t* offset_end = &(tokens[i + 10]);

			// if the shape token contains corrupted / unexpected data, fail
			ok = tok_u64(json_data, shape0, &(tensor_shapes[0]))       && 
				 tok_u64(json_data, offset_start, &(tensor_shapes[2])) && 
				 tok_u64(json_data, offset_end, &(tensor_shapes[3]));
			tensor_shapes[1] = 1;
			i+=10;
		}
		if(!ok)
			FAIL_RESET(QWEN_JSON_PARSE_ERROR, "tensor %d: non-numerical data shape or offest", idx);
		tensor_shapes[2] += 8 + N;
		tensor_shapes[3] += 8 + N;
		if(tensor_shapes[3] < tensor_shapes[2] || tensor_shapes[3] > size)
			FAIL_RESET(QWEN_BOUNDS_ERROR, "tensor %d: data offsets are outside the file", idx);
		if (tensor_shapes[3] - tensor_shapes[2] != 2*(tensor_shapes[0] * tensor_shapes[1]))
			FAIL_RESET(QWEN_BOUNDS_ERROR, "tensor %d: byte count does not match bf16 shape", idx);

		// populating the current entry of the tensor metadata table
		_tensors[idx].ndim     = ndim;
		_tensors[idx].shape[0] = tensor_shapes[0];
		_tensors[idx].shape[1] = tensor_shapes[1];
		_tensors[idx].nbytes   = tensor_shapes[3] - tensor_shapes[2];
		_tensors[idx].name_len = current_token->end - current_token->start;
		_tensors[idx].data     = (base + 8 + N + tensor_shapes[2]);




		idx++;
	}
	assert(idx == NUM_TENSORS);
	metadata->tensors = (QWEN_TENSOR_DESC*)_tensors;
	metadata->num_tensors = NUM_TENSORS;
	return QWEN_OK;
}

