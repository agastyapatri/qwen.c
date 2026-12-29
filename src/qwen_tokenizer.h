/*
qwen_tokenizer.h is a small module to compute the following operations:

-	the input_words -> input_tokens 
-	output_tokenn   -> output_words 
*/
#pragma once 

#include "qwen_utils.h"
typedef struct {
	const u8* data;		//	contents of vocab.bin, embedded with #embed
	i32*   offsets;		//	offsets[id] is where the token "id"'s bytes start'
	i32*   table; 		//	hash table, bytes -> id, needed for the encoding
	i32    n_vocab;		//	151643
} QWEN_TOKENIZER;

void print_token(i32 token_id, void* user_data);
const u8* qwen_token_bytes(const QWEN_TOKENIZER* tok, i32 id, i32* len);


/*
Initializing the QWEN_TOKENIZER with the vocabulary binary. 


Note, This entire exercise hinges on reference/vocab.py being run on src/assets/vocab.json. 
*/
[[nodiscard]] QWEN_STATUS qwen_tokenizer_init(QWEN_TOKENIZER* tok, const u8* vocab_data, size_t vocab_size, QWEN_ARENA* arena);


/*
Encoding text into token ids: text -> chunks -> BPE on each chunk -> ids

-	const char* text: null terminated UTF-8. Special tokens such as <|im_end|> are treated as ordinary text
-	i32* out: the token ids
-	i32 max_tokens: number of ids that fit in out. It is an error if the text needs more
-	i32* n_tokens: number of ids written to out
-	QWEN_ARENA* arena: used for scratch space only, which is released before returning

Note: HuggingFace normalizes the text to NFC first. This function does not. 
*/
[[nodiscard]] QWEN_STATUS qwen_encode(const QWEN_TOKENIZER* tok, const char* text, i32* out, i32 max_tokens, i32* n_tokens, QWEN_ARENA* arena);

