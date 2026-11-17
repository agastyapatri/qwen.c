#include "qwen.h"
#include <stdlib.h>
#include "utils.h"

int main(int argc, char* argv[]){
	QWEN_CONFIG config = {.temperature = 999.f, .top_p = 888.f, .top_k = 777.f, .input = "testprompt", .seed = 555};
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
		QWEN_ERROR(status);
		QWEN_USAGE(options, arg_count);
		return EXIT_FAILURE;
	}
	printf("%f\n", config.temperature);
	printf("%f\n", config.top_p);
	printf("%f\n", config.top_k);
	printf("%s\n", config.input);
	printf("%d\n", config.seed);





	printf("\n\nSTATUS: %d\n", status);





	return EXIT_SUCCESS;
}
