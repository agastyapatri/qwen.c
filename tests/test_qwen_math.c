#include <stdlib.h>
#define QWEN_MATH_IMPLEMENTATION
#include "qwen_math.h"
#define QWEN_UTILS_IMPLEMENTATION

#include "qwen_utils.h"
static constexpr size_t ARENA_SIZE = 512 * KiB;
static constexpr size_t PROMPT_MAX_LEN = 128;


int main(){
	QWEN_ARENA arena = {};
	QWEN_STATUS status = qwen_arena_init(&arena, ARENA_SIZE);
	if(status != QWEN_OK)	QWEN_FAIL(status, "arena init failed");

	const char prompt1[PROMPT_MAX_LEN] = "Hello";
	const size_t tokens1[PROMPT_MAX_LEN] = {9707};
	const char prompt2[PROMPT_MAX_LEN] = "Hello, this is a test of the qwen tokenizer";
	const size_t tokens2[PROMPT_MAX_LEN] = {9707,11,419,374,264,1273,315,279,2804,16948,45958};




	status = qwen_arena_destroy(&arena);
	if(status != QWEN_OK)	QWEN_FAIL(status, "arena release failed");
	return EXIT_SUCCESS;
}
