#include "qwen.h"
#include <stdlib.h>
#define QWEN_UTIL_IMPLEMENTATION
#include "qwen_utils.h"
#include <sys/mman.h>
static constexpr char MODEL_SAFETENSOR_PATH[] = "src/assets/model.safetensors";





int main(int argc, char* argv[]){
	QWEN_CONFIG config = {.temperature = 0.0f, .top_p = 0.9f, .top_k = 0.9f, .input = nullptr, .seed = 0};
	QWEN_OPTION options[] = {
		{.short_name = 'h', .long_name = "help",        .dtype = ARG_STR,  .help = "Print the usage of the qwen CLI", .target = nullptr},
		{.short_name = 't', .long_name = "temperature", .dtype = ARG_FLOAT,  .help = "Sampling temperature, default = 0.0f", .target = &(config.temperature)},
		{.short_name = 'p', .long_name = "top_p",       .dtype = ARG_FLOAT,  .help = "Top-P sampling value, default = 0.9f", .target = &(config.top_p)},
		{.short_name = 'k', .long_name = "top_k",       .dtype = ARG_FLOAT,  .help = "Top-K sampling value, default = 0.9f", .target = &(config.top_k)},
		{.short_name = 'i', .long_name = "input",       .dtype = ARG_STR,  .help = "Input prompt, default = nullptr", .target = &(config.input)},
		{.short_name = 's', .long_name = "seed",        .dtype = ARG_INT,  .help = "Random seed, default = 0", .target = &(config.seed)},
	};


	constexpr i32 arg_count = (int)sizeof(options)/sizeof(options[0]);
	QWEN_STATUS status = QWEN_ARGPARSE(argc, argv, options, arg_count);
	if(status != QWEN_OK){
		QWEN_FAIL(QWEN_ARG_FORMAT_ERROR, "qwen CLI error");
		QWEN_USAGE(options, arg_count);
		return EXIT_FAILURE;
	}

	QWEN_ARENA arena; 
	status = qwen_arena_init(&arena, 10); //	10 bytes

	u8* safetensor_data = nullptr;
	i32 file_size = 0;
	status = qwen_safetensors_open(MODEL_SAFETENSOR_PATH, &safetensor_data, &file_size);
	printf("%zu\n", file_size/MiB);
	status = qwen_safetensors_close(safetensor_data, file_size);



	status = qwen_arena_destroy(&arena);
	return EXIT_SUCCESS;
}
