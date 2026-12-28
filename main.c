/*
Main target for the qwen.c project. 
*/
#include "qwen.h"
#include <stddef.h>
#include <stdlib.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif 

#define QWEN_UTILS_IMPLEMENTATION
#include "qwen_utils.h"


static constexpr char MODEL_SAFETENSOR_PATH[] = "src/assets/model.safetensors";
static constexpr i32  MAX_POSSIBLE_SEQUENCE = 512; 



#define DUMP_VECTOR(buffer, nels, path) do{\
	FILE* f = fopen(path, "wb");\
	if(!f){\
		fprintf(stderr, "%s not opened\n", path);\
		exit(0);\
	}\
	size_t written = fwrite(buffer, sizeof(f32), nels, f);\
	if(written == 0){\
		fprintf(stderr, "%s failed write\n", path);\
		exit(0);\
	}\
	fclose(f);\
}while(0)



static void print_token(i32 token_id, void* user_data){
	(void)user_data; 
	printf("%d ", token_id);
	fflush(stdout);
}




int main(int argc, char* argv[]){
	char *help = "";
	QWEN_CLI_CONFIG config = {.temperature = 0.0f, .top_p = 0.9f, .top_k = 40, .input = "", .seed = 4096, .max_seq_len = 64, .threads = 4};
	QWEN_OPTION options[] = {
		{.short_name = 'h', .long_name = "help",        .dtype = ARG_STR,  .help = "Print the usage of the qwen CLI", .target = &help},
		{.short_name = 't', .long_name = "temperature", .dtype = ARG_FLOAT,  .help = "Sampling temperature, default = 0.0f", .target = &(config.temperature)},
		{.short_name = 'p', .long_name = "top_p",       .dtype = ARG_FLOAT,  .help = "Top-P sampling value, default = 0.9f", .target = &(config.top_p)},
		{.short_name = 'k', .long_name = "top_k",       .dtype = ARG_INT,  .help = "Top-K sampling value, default = 1", .target = &(config.top_k)},
		{.short_name = 'i', .long_name = "input",       .dtype = ARG_STR,  .help = "Input prompt, default = \'\'", .target = &(config.input)},
		{.short_name = 's', .long_name = "seed",        .dtype = ARG_INT,  .help = "Random seed, default = 4096", .target = &(config.seed)},
		{.short_name = 'l', .long_name = "max_seq",     .dtype = ARG_INT,  .help = "Maximum Sequence Length, default = 16", .target = &(config.max_seq_len)},
		{.short_name = 'n', .long_name = "threads",     .dtype = ARG_INT,  .help = "Number of OpenMP threads, default = 4", .target = &(config.threads)},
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
	if(config.threads < 1)
		QWEN_FAIL(QWEN_BOUNDS_ERROR, "OpenMP threads must be >=1; got %d\n", config.threads);
	#ifdef _OPENMP 
	omp_set_num_threads(config.threads);
	#endif 
	if(config.max_seq_len < 1 || config.max_seq_len > MAX_POSSIBLE_SEQUENCE)
		QWEN_FAIL(QWEN_BOUNDS_ERROR, "Qwen max_seq_len must be >= 1 and < %d; got %d\n", MAX_POSSIBLE_SEQUENCE, config.max_seq_len);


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






	//	declaring and allocating the model 
	QWEN model;
	status = qwen_model_init(&model);
	if(status != QWEN_OK)	QWEN_FAIL(status, "Model init failed");
	status = qwen_model_load(&model, &metadata, &ARENA);
	if(status != QWEN_OK)	QWEN_FAIL(status, "Model load failed");

	// i32 tokens[128]    = {9707,11,419,374,264,1273,315,279,2804,16948,45958};		//	"Hello, this is a test of the qwen tokenzier"
	// i32 seq_len         = 11;
	// i32 tokens[128]    = {9707};
	i32* tokens; 
	status      = qwen_arena_alloc_i32(&ARENA, &tokens, config.max_seq_len);
	if(status != QWEN_OK)	QWEN_FAIL(status, "qwen_arena_alloc_i32() allocation failed.");
	tokens[0]   = 9707;
	i32 seq_len = 1;



	//	TOKEN GENERATION LOOP 
	status = qwen_generate(&model, tokens, &seq_len, config.temperature, config.top_k, config.top_p, config.max_seq_len, &config.seed, &ARENA, &print_token, nullptr);
	if(status != QWEN_OK)	QWEN_FAIL(status, "qwen_generate() failed");

	DUMP_VECTOR(tokens, seq_len, "reference/tokens");






	//	releasing memory back to the OS 
	status = qwen_safetensors_close(safetensor_data, file_size);
	if(status != QWEN_OK)	QWEN_FAIL(status, "%s closing failed", MODEL_SAFETENSOR_PATH);
	status = qwen_arena_destroy(&ARENA);
	return EXIT_SUCCESS;
}
#undef DUMP_VECTOR



