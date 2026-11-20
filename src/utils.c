#include "utils.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

QWEN_STATUS QWEN_ARGPARSE(int argc, char* argv[], QWEN_OPTION* options, size_t count){
	//	no CLI arguments are passed, the only entry to argv is the program name;
	if(argc == 1){
		return QWEN_OK;
	}
	for(int i = 1; i < argc; i++){
		char* arg = argv[i];
		if(strlen(arg) > QWEN_ARG_MAX_LENGTH)
			return QWEN_STR_BOUND_ERROR;
		bool is_long = (arg[1] == '-');
		bool is_short = !is_long;


		// checking the formatting of the argument. 
		if((is_short && strlen(arg)>2) || (is_long && strlen(arg)==3)){
			return QWEN_ARG_FORMAT_ERROR;
		} 

		//	if the user is asking for help, print qwen CLI usage.
		if(strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0){
			if(argv[i+1])
				return QWEN_ARG_FORMAT_ERROR;
			QWEN_USAGE(options, count);
			exit(0);
		}

		//	checking the option the current argument matches with
		bool matched = false; 
		for(int j = 0; j < count; j++){
			if(options[j].short_name == 'h' || !(strcmp(options[j].long_name, "help")))
				continue;
			bool name_match = is_long 
				? (options[j].long_name && strcmp(arg + 2, options[j].long_name) == 0)
				: (options[j].short_name && arg[1] == options[j].short_name && arg[2] == '\0');

			//	if the option has been found, extract the value of the option and store in the target config variable. 
			if(name_match){
				if(options[j].dtype == ARG_BOOL){
					*((bool*)options[j].target) = true;
				}
				else{
					if(i + 1 >= argc)
						return QWEN_ARG_FORMAT_ERROR;
					char* option_value = argv[++i];
					char* endptr;
					if(options[j].dtype == ARG_FLOAT){
						char* endptr;
						*((f32*)options[j].target) = strtof(option_value, &endptr);
						if((endptr == option_value) || (*endptr != '\0')){
							return QWEN_ARG_FORMAT_ERROR;
						}
					} 
					else if(options[j].dtype == ARG_INT){
						*((i32*)options[j].target) = (i32)strtol(option_value, &endptr, 10);
						if((endptr == option_value) || (*endptr != '\0')){
							return QWEN_ARG_FORMAT_ERROR;
						}
					}
					else if(options[j].dtype == ARG_STR){
						if(strlen(option_value) > QWEN_INPUT_LENGTH)
							return QWEN_STR_BOUND_ERROR;
						*((const char**)options[j].target) = option_value;

					}
				}

				matched = true; 
				break; 
			}
		}
		
		// if there is no option that matches with what the user provides, then return error.
		if(!matched)
			return QWEN_OPT_ERROR;
	}
	

	return QWEN_OK;
}

QWEN_STATUS   qwen_arena_init(QWEN_ARENA* arena, size_t capacity){
	CHECK_NULL(arena, QWEN_NULLPTR_ERROR);
	arena->base = (u8*)aligned_alloc(MEMORY_ALIGNMENT, capacity);
	CHECK_NULL(arena->base, QWEN_ALLOC_ERROR);
	arena->capacity = capacity;
	arena->offset = 0;
	arena->peak   = 0;
	return QWEN_OK;
}



size_t qwen_arena_mark(const QWEN_ARENA* arena){
	assert(arena);
	return arena->offset;
}

QWEN_STATUS   qwen_arena_destroy(QWEN_ARENA* arena){
	CHECK_NULL(arena, QWEN_NULLPTR_ERROR);
	CHECK_NULL(arena->base, QWEN_NULLPTR_ERROR);
	free(arena->base);
	arena->base = nullptr; 
	arena->offset = 0;
	arena->peak = 0; 
	arena->capacity = 0;
	return QWEN_OK;
}


QWEN_STATUS qwen_arena_reclaim(QWEN_ARENA* arena, size_t size){
	CHECK_NULL(arena, QWEN_NULLPTR_ERROR);
	CHECK_NULL(arena->base, QWEN_NULLPTR_ERROR);
	if(size > arena->offset)
		return QWEN_BOUNDS_ERROR;
	arena->offset -= size;
	return QWEN_OK;
}



QWEN_STATUS   qwen_arena_reset_to(QWEN_ARENA* arena, size_t mark){
	CHECK_NULL(arena, QWEN_NULLPTR_ERROR);
	CHECK_NULL(arena->base, QWEN_NULLPTR_ERROR);
	if(mark > arena->offset){
		QWEN_FAIL(QWEN_ARENA_INVALID_MARK, "Invalid mark: requested mark (%zu) > current offset (%zu)", mark, arena->offset);
	}
	arena->offset  = mark;
	return QWEN_OK;

}


//	Private type generic helper for retrieving the memory chunk 
//	Not to be used by user-facing code.
static QWEN_STATUS arena_alloc_bytes(QWEN_ARENA* arena, void** out, size_t size){
	CHECK_NULL(arena, QWEN_NULLPTR_ERROR);

	//	aligning the offset to the next compatible address.
	//	This op discards at maximum MEMORY_ALIGNMENT - 1 byte 
	size_t aligned_offset = (arena->offset + (MEMORY_ALIGNMENT - 1)) & ~(MEMORY_ALIGNMENT - 1);

	//	checking if the new offset is compatible with the memory in the arena 
	if((aligned_offset >= arena->capacity) || ((aligned_offset + size) > arena->capacity)){
		*out = nullptr;
		QWEN_FAIL(QWEN_ARENA_FULL, "Arena Full: %zu bytes requested, %zu bytes available", aligned_offset+size, arena->capacity);
	}

	//	bumping the offest to the nearest aligned value + extracting the memory address from that loc.
	arena->offset = aligned_offset;
	*out = arena->base + arena->offset;

	//	incrementing the offset and setting the peak usage 
	arena->offset += size; 
	if(arena->offset > arena->peak)
		arena->peak = arena->offset;
	return QWEN_OK;
}

QWEN_STATUS qwen_arena_alloc_f32(QWEN_ARENA* arena, f32** out, size_t num){
	if(!arena)
		return QWEN_NULLPTR_ERROR;
	if(num > (arena->capacity / sizeof(f32))){
		*out = nullptr;
		QWEN_FAIL(QWEN_ARENA_FULL, "Arena Full: %zu bytes requested, %zu bytes available", num*sizeof(f32), arena->capacity);
	}
	size_t size = num * sizeof(f32);
	void* _local_ptr = nullptr;
	QWEN_STATUS status = arena_alloc_bytes(arena, &_local_ptr, size);
	if(status != QWEN_OK){
		*out = nullptr;
		return status; 
	}
	*out = _local_ptr;
	return status;
}











