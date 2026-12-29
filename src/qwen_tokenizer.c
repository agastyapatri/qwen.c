#include "qwen_tokenizer.h"
#include "qwen_utils.h"
#include "qwen_unicode.h"

//	slots in the hash table. A power of 2, and larger than the vocabulary so that empty slots always remain
static constexpr u32 TABLE_SIZE = 1u << 18;
static constexpr i32 EMPTY_SLOT = -1;


void print_token(i32 token_id, void* user_data){
	const QWEN_TOKENIZER* tok = user_data; 
	i32 len = 0;
	const u8* bytes = qwen_token_bytes(tok, token_id, &len);
	if(!bytes)	return;		//	special and padding ids have no text in vocab.bin
	fwrite(bytes, 1, len, stdout);
	fflush(stdout);
}

const u8* qwen_token_bytes(const QWEN_TOKENIZER* tok, i32 id, i32* len){
	*len = 0; 
	if(id < 0 || id >= tok->n_vocab)
		return nullptr; 
	const u8* bytes = tok->data + tok->offsets[id];
	u16 n; 
	memcpy(&n, bytes - 2, sizeof(n));
	*len = n; 
	return bytes;
}

/*
HASH TABLE: bytes -> id

A slot holds an id, or EMPTY_SLOT. If a slot is taken by another token, the next one is tried (linear probing).
*/
static u32 hash_bytes(const u8* bytes, i32 len){
	//	FNV-1a
	u32 hash = 2166136261u;
	for(i32 i = 0; i < len; i++){
		hash ^= bytes[i];
		hash *= 16777619u;
	}
	return hash & (TABLE_SIZE - 1);
}

//	returns the id of the token made of exactly these bytes, or -1 if there is none
static i32 vocab_lookup(const QWEN_TOKENIZER* tok, const u8* bytes, i32 len){
	for(u32 slot = hash_bytes(bytes, len); tok->table[slot] != EMPTY_SLOT; slot = (slot + 1) & (TABLE_SIZE - 1)){
		const i32 id = tok->table[slot];
		i32 n = 0;
		const u8* candidate = qwen_token_bytes(tok, id, &n);
		if(n == len && memcmp(candidate, bytes, len) == 0)	return id;
	}
	return -1;
}

static void vocab_insert(QWEN_TOKENIZER* tok, i32 id){
	i32 len = 0;
	const u8* bytes = qwen_token_bytes(tok, id, &len);
	u32 slot = hash_bytes(bytes, len);
	while(tok->table[slot] != EMPTY_SLOT)
		slot = (slot + 1) & (TABLE_SIZE - 1);
	tok->table[slot] = id;
}

[[nodiscard]] QWEN_STATUS qwen_tokenizer_init(QWEN_TOKENIZER* tok, const u8* vocab_data, size_t vocab_size, QWEN_ARENA* arena){
	if(!(tok && vocab_data && arena))
		QWEN_FAIL(QWEN_NULLPTR_ERROR, "nullptr argument(s) in qwen_tokenizer_init");
	if(vocab_size < 4)
		QWEN_FAIL(QWEN_BOUNDS_ERROR, "vocab.bin is too small");
	tok->data = vocab_data;

	//	reading the length of the tokenizer vocabulary. 
	//	even though the model card lists it to be 151936
	//	the actual words in the vocabulary are 151643. 
	//	The rest are 22 special tokens and 271 unused padding rows
	memcpy(&tok->n_vocab, vocab_data, 4);
	if(tok->n_vocab < 1 || tok->n_vocab >= (i32)TABLE_SIZE)
		QWEN_FAIL(QWEN_BOUNDS_ERROR, "vocab.bin has a bad token count: %d", tok->n_vocab);
	QWEN_STATUS status = qwen_arena_alloc_i32(arena, &(tok->offsets), tok->n_vocab);
	if(status != QWEN_OK) QWEN_FAIL(status, "tok->offsets allocation failed");

	size_t pos = 4; 
	for(i32 id = 0; id < tok->n_vocab; id++){
		u16 n; 
		if(pos + 2 > vocab_size)
			QWEN_FAIL(QWEN_BOUNDS_ERROR, "vocab.bin is truncated at token %d", id);
		memcpy(&n, tok->data + pos, sizeof(n));
		if(pos + 2 + n > vocab_size)
			QWEN_FAIL(QWEN_BOUNDS_ERROR, "vocab.bin is truncated at token %d", id);
		tok->offsets[id] = (i32)(pos + 2);	//	the bytes start just after the length
		pos += 2 + n;
	}

	//	building the hash table
	status = qwen_arena_alloc_i32(arena, &(tok->table), TABLE_SIZE);
	if(status != QWEN_OK) QWEN_FAIL(status, "tok->table allocation failed");
	for(u32 slot = 0; slot < TABLE_SIZE; slot++)
		tok->table[slot] = EMPTY_SLOT;
	for(i32 id = 0; id < tok->n_vocab; id++)
		vocab_insert(tok, id);
	return QWEN_OK;
}




/*
SCANNER: text -> chunks

It does the job of this regex, from tokenizer.json. BPE never merges across two chunks:
(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
*/
typedef enum {CHAR_LETTER, CHAR_NUMBER, CHAR_SPACE, CHAR_NEWLINE, CHAR_OTHER, CHAR_END} CHAR_TYPE;

static bool in_ranges(u32 cp, const u32 ranges[][2], i32 count){
	i32 low = 0, high = count - 1;
	while(low <= high){
		const i32 mid = low + (high - low)/2;
		if(cp < ranges[mid][0])			high = mid - 1;
		else if(cp > ranges[mid][1])	low = mid + 1;
		else							return true;
	}
	return false;
}

static CHAR_TYPE char_type(u32 cp){
	if(cp == '\r' || cp == '\n')	return CHAR_NEWLINE;
	if(cp == ' ' || (cp >= 0x09 && cp <= 0x0D) || cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A)
		|| cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000)
		return CHAR_SPACE;
	if(in_ranges(cp, UNICODE_LETTERS, sizeof(UNICODE_LETTERS)/sizeof(UNICODE_LETTERS[0])))	return CHAR_LETTER;
	if(in_ranges(cp, UNICODE_NUMBERS, sizeof(UNICODE_NUMBERS)/sizeof(UNICODE_NUMBERS[0])))	return CHAR_NUMBER;
	return CHAR_OTHER;
}

/*
Reads the UTF-8 character at text[pos]: returns its type, and its size in bytes through *size. 
A byte that is not valid UTF-8 is treated as a character of its own, of type CHAR_OTHER.
*/
static CHAR_TYPE read_char(const u8* text, i32 len, i32 pos, i32* size){
	*size = 0;
	if(pos >= len)	return CHAR_END;
	*size = 1;
	const u8 lead = text[pos];
	if(lead < 0x80)	return char_type(lead);

	i32 n;
	u32 cp, min;	//	min: smallest code point that needs n bytes
	if((lead & 0xE0) == 0xC0){		n = 2; cp = lead & 0x1F; min = 0x80; }
	else if((lead & 0xF0) == 0xE0){	n = 3; cp = lead & 0x0F; min = 0x800; }
	else if((lead & 0xF8) == 0xF0){	n = 4; cp = lead & 0x07; min = 0x10000; }
	else	return CHAR_OTHER;
	if(n > len - pos)	return CHAR_OTHER;
	for(i32 i = 1; i < n; i++){
		if((text[pos + i] & 0xC0) != 0x80)	return CHAR_OTHER;
		cp = (cp << 6) | (text[pos + i] & 0x3F);
	}
	if(cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))	return CHAR_OTHER;
	*size = n;
	return char_type(cp);
}

//	's 't 're 've 'm 'll 'd in any case. Returns the size of the contraction at text[pos], or 0
static i32 contraction_size(const u8* text, i32 len, i32 pos){
	static const char* const suffixes[] = {"s", "t", "re", "ve", "m", "ll", "d"};
	if(text[pos] != '\'')	return 0;
	for(size_t s = 0; s < sizeof(suffixes)/sizeof(suffixes[0]); s++){
		const i32 n = strlen(suffixes[s]);
		if(n > len - pos - 1)	continue;
		i32 i = 0;
		while(i < n && (text[pos + 1 + i] | 0x20) == suffixes[s][i])	i++;
		if(i == n)	return n + 1;
	}
	return 0;
}

//	returns the end of the chunk that starts at text[pos]. The first rule that matches wins
static i32 next_chunk(const u8* text, i32 len, i32 pos){
	i32 size = 0, next_size = 0;
	const CHAR_TYPE type = read_char(text, len, pos, &size);

	//	1. contractions
	const i32 contraction = contraction_size(text, len, pos);
	if(contraction > 0)	return pos + contraction;

	//	2. letters, with an optional single character before them that is not a letter, a number or a newline
	const CHAR_TYPE next_type = read_char(text, len, pos + size, &next_size);
	if(type == CHAR_LETTER || ((type == CHAR_SPACE || type == CHAR_OTHER) && next_type == CHAR_LETTER)){
		i32 end = pos + size;
		while(read_char(text, len, end, &size) == CHAR_LETTER)	end += size;
		return end;
	}

	//	3. a single number
	if(type == CHAR_NUMBER)	return pos + size;

	//	4. punctuation and symbols, with an optional ' ' before them, and any newlines right after them
	if(type == CHAR_OTHER || (text[pos] == ' ' && next_type == CHAR_OTHER)){
		i32 end = pos + size;
		while(read_char(text, len, end, &size) == CHAR_OTHER)	end += size;
		while(read_char(text, len, end, &size) == CHAR_NEWLINE)	end += size;
		return end;
	}

	/*
	Only whitespace is left. Looking at the whole run of it: 
	5. if it has newlines, stop after the last one 
	6. if it reaches the end of the text, take all of it. If not, leave its last character for the next chunk
	7. a single character is taken as it is
	*/
	i32 end = pos, last_char = pos, after_newline = -1;
	for(;;){
		const CHAR_TYPE t = read_char(text, len, end, &size);
		if(t != CHAR_SPACE && t != CHAR_NEWLINE)	break;
		last_char = end;
		end += size;
		if(t == CHAR_NEWLINE)	after_newline = end;
	}
	if(after_newline != -1)	return after_newline;
	if(end == len || last_char == pos)	return end;
	return last_char;
}




/*
BYTE PAIR ENCODING of a single chunk

Starts with one piece per byte, and keeps joining the two neighbours that make the token with the lowest id, until no two neighbours make a token.
ids are in the order in which the merges were learned, so the lowest id is the merge with the highest priority. 

-	i32* start: scratch space for len + 1 elements. Piece i is chunk[start[i]] up to chunk[start[i+1]]
-	returns the number of pieces 
*/
static i32 bpe(const QWEN_TOKENIZER* tok, const u8* chunk, i32 len, i32* start){
	i32 n = len;
	for(i32 i = 0; i <= len; i++)
		start[i] = i;

	while(n > 1){
		i32 best_id = INT32_MAX, best = -1;
		for(i32 i = 0; i < n - 1; i++){
			const i32 id = vocab_lookup(tok, chunk + start[i], start[i+2] - start[i]);
			if(id != -1 && id < best_id){
				best_id = id;
				best = i;
			}
		}
		if(best == -1)	break;
		//	joining best and best+1: the boundary between them goes away
		memmove(&start[best+1], &start[best+2], (n - best - 1) * sizeof(start[0]));
		n--;
	}
	return n;
}


[[nodiscard]] QWEN_STATUS qwen_encode(const QWEN_TOKENIZER* tok, const char* text, i32* out, i32 max_tokens, i32* n_tokens, QWEN_ARENA* arena){
	if(!(tok && tok->table && text && out && n_tokens && arena))
		QWEN_FAIL(QWEN_NULLPTR_ERROR, "nullptr argument(s) in qwen_encode");
	*n_tokens = 0;
	const size_t text_size = strlen(text);
	if(text_size >= INT32_MAX)
		QWEN_FAIL(QWEN_BOUNDS_ERROR, "text of %zu bytes is too long", text_size);
	const i32 len = (i32)text_size;
	const u8* bytes = (const u8*)text;

	//	scratch space, large enough for a chunk that spans the whole text
	const size_t mark = qwen_arena_mark(arena);
	i32* start = nullptr;
	QWEN_STATUS status = qwen_arena_alloc_i32(arena, &start, (size_t)len + 1);
	if(status != QWEN_OK)	QWEN_FAIL(status, "scratch allocation failed");

	i32 count = 0;
	for(i32 pos = 0; pos < len;){
		const i32 end = next_chunk(bytes, len, pos);
		const i32 pieces = bpe(tok, bytes + pos, end - pos, start);
		if(pieces > max_tokens - count){
			qwen_arena_reset_to(arena, mark);
			QWEN_FAIL(QWEN_BOUNDS_ERROR, "the text needs more than %d tokens", max_tokens);
		}
		for(i32 i = 0; i < pieces; i++){
			const i32 id = vocab_lookup(tok, bytes + pos + start[i], start[i+1] - start[i]);
			if(id == -1){
				qwen_arena_reset_to(arena, mark);
				QWEN_FAIL(QWEN_BOUNDS_ERROR, "byte 0x%02x is not in vocab.bin", bytes[pos + start[i]]);
			}
			out[count++] = id;
		}
		pos = end;
	}
	qwen_arena_reset_to(arena, mark);
	*n_tokens = count;
	return QWEN_OK;
}
