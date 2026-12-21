/*
Main target for the qwen.c project. 
*/
#include "qwen.h"
#include <stddef.h>
#include <stdlib.h>
#include <time.h>

#define QWEN_UTILS_IMPLEMENTATION
#include "qwen_utils.h"


static constexpr char MODEL_SAFETENSOR_PATH[] = "src/assets/model.safetensors";




#define DUMP_VECTOR(buffer, nels, path) do{\
	FILE* f = fopen(path, "wb");\
	if(!f){\
		fprintf(stderr, "%s not opened\n", path);\
		exit(0);\
	}\
	size_t written = fwrite(buffer, sizeof(f32), nels, f);\
	fclose(f);\
}while(0)



int main(int argc, char* argv[]){
	char *help = "";
	QWEN_CLI_CONFIG config = {.temperature = 0.0f, .top_p = 0.9f, .top_k = 1, .input = "", .seed = 0};
	QWEN_OPTION options[] = {
		{.short_name = 'h', .long_name = "help",        .dtype = ARG_STR,  .help = "Print the usage of the qwen CLI", .target = &help},
		{.short_name = 't', .long_name = "temperature", .dtype = ARG_FLOAT,  .help = "Sampling temperature, default = 0.0f", .target = &(config.temperature)},
		{.short_name = 'p', .long_name = "top_p",       .dtype = ARG_FLOAT,  .help = "Top-P sampling value, default = 0.9f", .target = &(config.top_p)},
		{.short_name = 'k', .long_name = "top_k",       .dtype = ARG_INT,  .help = "Top-K sampling value, default = 0.9f", .target = &(config.top_k)},
		{.short_name = 'i', .long_name = "input",       .dtype = ARG_STR,  .help = "Input prompt, default = nullptr", .target = &(config.input)},
		{.short_name = 's', .long_name = "seed",        .dtype = ARG_INT,  .help = "Random seed, default = 0", .target = &(config.seed)},
	};

	//	validating the CLI arguments
	constexpr i32 arg_count = (int)sizeof(options)/sizeof(options[0]);
	QWEN_STATUS status = QWEN_ARGPARSE(argc, argv, options, arg_count);
	if(status != QWEN_OK){
		QWEN_USAGE(options, arg_count);
		printf("\n");
		QWEN_FAIL(QWEN_ARG_FORMAT_ERROR, "qwen CLI error");
		return EXIT_FAILURE;
	}


	//	loading the memory arena 
	QWEN_ARENA ARENA; 
	status = qwen_arena_init(&ARENA, 2*GiB); //	2 * 1024 * 1024 * 1024 bytes
	if(status != QWEN_OK) QWEN_FAIL(status, "Metadata arena initialization failed");

	//	loading the safetensors file
	const u8* safetensor_data = nullptr;
	size_t file_size = 0;
	status = qwen_safetensors_open(MODEL_SAFETENSOR_PATH, &safetensor_data, &file_size);
	if(status != QWEN_OK)	QWEN_FAIL(status, "%s opening failed", MODEL_SAFETENSOR_PATH);

	//	reading the model metadata 
	QWEN_MODEL_METADATA metadata = {.num_tensors = 0, .tensors = nullptr};
	status = qwen_safetensors_read_metadata(safetensor_data, file_size, &metadata, &ARENA);
	if(status != QWEN_OK)	QWEN_FAIL(status, "%s JSON header parsing failed", MODEL_SAFETENSOR_PATH);


	//	TEMPORARY, this has to come from parsing and tokenizing the input text input to the CLI  
	const i32 tokens_1[]    = {9707};		//	"Hello"
	const i32 seq_len       = 1;




	//	declaring and allocating the model 
	size_t mark_pre_load = qwen_arena_mark(&ARENA);		// mark is the usage of the arena before model loading
	QWEN model;
	status = qwen_model_init(&model);
	if(status != QWEN_OK)	QWEN_FAIL(status, "Model init failed");
	status = qwen_model_load(&model, &metadata, &ARENA);
	if(status != QWEN_OK)	QWEN_FAIL(status, "Model load failed");
	size_t mark_post_load = qwen_arena_mark(&ARENA);		// mark is the usage of the arena after model loading

	// declaring and allocating the runstate of the model. 
	QWEN_RUN_STATE run_state = {}; 
	status = qwen_runstate_alloc(&run_state, &ARENA, seq_len, HIDDEN_SIZE, NUM_KV_HEADS, NUM_ATTENTION_HEADS, INTERMEDIATE_SIZE, VOCAB_SIZE, 64);
	if(status != QWEN_OK)	QWEN_FAIL(status, "qwen_runstate_alloc() failed");
	//	running the tokens through the model
	status = qwen_forward(&model, &run_state, tokens_1, seq_len, &ARENA);
	if(status != QWEN_OK)	QWEN_FAIL(status, "qwen_model_forward() failed");





	

	u64 rand_state = 1;
	i32 next_token = nucleus_sampling(run_state.logits, model.vocab_size, 0.9, 40, 0.9, &rand_state);

	printf("%d\n", next_token);




	//	releasing memory back to the OS 
	status = qwen_safetensors_close(safetensor_data, file_size);
	if(status != QWEN_OK)	QWEN_FAIL(status, "%s closing failed", MODEL_SAFETENSOR_PATH);
	status = qwen_arena_destroy(&ARENA);
	return EXIT_SUCCESS;
}
#undef DUMP_VECTOR



