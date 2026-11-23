#include "qwen.h"
#include <stddef.h>
#include <stdlib.h>

#define QWEN_UTILS_IMPLEMENTATION
#include "qwen_utils.h"

static constexpr char MODEL_SAFETENSOR_PATH[] = "src/assets/model.safetensors";


#define JSMN_STATIC
#include "jsmn.h"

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

static i32 tok_skip(const jsmntok_t* t, i32 i){
	i32 pending = i; 
	while(pending > 0){
		pending += t[i].size - 1;
		i++;
	}
	return i;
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

//	What do i want this function to do? 
static QWEN_STATUS qwen_read_safetensors(const u8* base, size_t size){
	// size_t offset = 0;
	if(!base)
		QWEN_FAIL(QWEN_NULLPTR_ERROR, "path_to_file is NULL");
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
	

	// for(i32 k = 0; k < tokens[0].size; k++){
	// 	const jsmntok_t* name = &tokens[i++]; //key, starting from i = 1
	// 	const jsmntok_t* obj  = &tokens[i];   //value, starting from i = 2
	// 	if(tok_eq(json_data, name, "__metadata__")){
	// 		i = tok_skip(tokens, i);
	// 		continue;
	// 	}
	// 	i32 nfields = obj->size;
	// 	i++;
	// 	for(i32 f = 0; f < nfields; f++){
	// 		const jsmntok_t* fkey = &tokens[i++];
	// 		const jsmntok_t* obj = &tokens[i];
	//
	//
	//
	// 	}
	// }
	// if(obj->type != JSMN_OBJECT)
	for(i32 i = 0; i < num_tokens; i++){
		const jsmntok_t current = tokens[i];
		const jsmntype_t type   = current.type; 
		const i32        start  = current.start;
		const i32        end    = current.end  ;
		const i32       size    = current.size  ;
		if(type == JSMN_STRING){
			i32 len = end - start;
			char tensor_name[len + 1];
			for(i32 j = start; j < end; j++)
				tensor_name[j] = *(json_data + j);
			// tensor_name[len] = '\0';
			printf("%s\n", tensor_name);
			

		}


	}







	

	




	return QWEN_OK;
}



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
	status = qwen_arena_init(&arena, 2*GiB); //	10 bytes


	//	loadin the safetensors file
	const u8* safetensor_data = nullptr;
	size_t file_size = 0;
	status = qwen_safetensors_open(MODEL_SAFETENSOR_PATH, &safetensor_data, &file_size);
	if(status != QWEN_OK){
		QWEN_FAIL(status, "%s opening failed", MODEL_SAFETENSOR_PATH);
	}

	//	READING THE SAFETENSOR DATA INTO THE MODEL
	//	1.	From the JSON header, get: 
	//		-	number of tensors
	//		-	shape, size, nbytes, etc. 
	//	2.	build the model?
	status = qwen_read_safetensors(safetensor_data, file_size);






















	status = qwen_safetensors_close(safetensor_data, file_size);
	if(status != QWEN_OK){
		QWEN_FAIL(status, "%s closing failed", MODEL_SAFETENSOR_PATH);
	}
	status = qwen_arena_destroy(&arena);
	return EXIT_SUCCESS;
}
