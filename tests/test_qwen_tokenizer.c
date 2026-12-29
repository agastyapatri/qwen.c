/*
Tests for the tokenizer: the ids must match the ones HuggingFace gives, and decoding them must give the text back
*/
#include "qwen_tokenizer.h"
#include <stdlib.h>

static const u8 vocab[] = {
	#embed "../src/assets/vocab.bin"
};

static constexpr i32 MAX_TOKENS = 64;

typedef struct {
	const char* text;
	i32 count;
	i32 ids[MAX_TOKENS];
} TEST_CASE;

//	expected ids: Tokenizer.from_file("src/assets/tokenizer.json").encode(text).ids
static const TEST_CASE CASES[] = {
	{"Hello", 1, {9707}},
	{"Hello, this is a test of the qwen tokenizer", 11, {9707, 11, 419, 374, 264, 1273, 315, 279, 2804, 16948, 45958}},
	{"It's 2026, and they'LL see", 13, {2132, 594, 220, 17, 15, 17, 21, 11, 323, 807, 6, 4086, 1490}},
	{"a  b   \n\n  c  ", 7, {64, 220, 293, 33933, 220, 272, 256}},
	{"x = foo(1);\r\n\treturn x;", 9, {87, 284, 15229, 7, 16, 736, 853, 856, 26}},
	{"na\303\257ve caf\303\251 \346\227\245\346\234\254\350\252\236 \360\237\231\202", 8, {3376, 37572, 586, 51950, 75402, 21894, 102819, 27484}},
	{"", 0, {}},
};

static bool check(const QWEN_TOKENIZER* tok, const TEST_CASE* test, QWEN_ARENA* arena){
	i32 ids[MAX_TOKENS];
	i32 count = 0;
	if(qwen_encode(tok, test->text, ids, MAX_TOKENS, &count, arena) != QWEN_OK)	return false;
	if(count != test->count || memcmp(ids, test->ids, count * sizeof(i32)) != 0)	return false;

	//	decoding: the bytes of the tokens, one after the other, are the text
	size_t pos = 0;
	for(i32 i = 0; i < count; i++){
		i32 len = 0;
		const u8* bytes = qwen_token_bytes(tok, ids[i], &len);
		if(!bytes || strncmp(test->text + pos, (const char*)bytes, len) != 0)	return false;
		pos += len;
	}
	return pos == strlen(test->text);
}

int main(){
	QWEN_ARENA arena;
	QWEN_STATUS status = qwen_arena_init(&arena, 4*MiB);
	if(status != QWEN_OK)	return EXIT_FAILURE;
	QWEN_TOKENIZER tok = {};
	status = qwen_tokenizer_init(&tok, vocab, sizeof(vocab), &arena);
	if(status != QWEN_OK)	return EXIT_FAILURE;

	const size_t num_cases = sizeof(CASES)/sizeof(CASES[0]);
	size_t failed = 0;
	for(size_t i = 0; i < num_cases; i++){
		if(!check(&tok, &CASES[i], &arena)){
			printf("FAILED: \"%s\"\n", CASES[i].text);
			failed++;
		}
	}

	//	a text that does not fit must be an error. This one prints a message to stderr
	i32 ids[2], count = 0;
	if(qwen_encode(&tok, "one two three", ids, 2, &count, &arena) != QWEN_BOUNDS_ERROR){
		printf("FAILED: no error for a text that does not fit\n");
		failed++;
	}

	printf("%zu of %zu tokenizer tests passed\n", num_cases + 1 - failed, num_cases + 1);
	status = qwen_arena_destroy(&arena);
	return (failed == 0 && status == QWEN_OK) ? EXIT_SUCCESS : EXIT_FAILURE;
}
