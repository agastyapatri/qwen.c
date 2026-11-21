#include "qwen_utils.h"
#include <assert.h>
#include <errno.h>
#include <float.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h> 
#include <unistd.h> 
#include <unistd.h> 


QWEN_STATUS QWEN_ARGPARSE(int argc, char* argv[], QWEN_OPTION* options, size_t count){
	//	no CLI arguments are passed, the only entry to argv is the program name;
	if(argc == 1){
		return QWEN_OK;
	}
	for(int i = 1; i < argc; i++){
		char* arg = argv[i];
		if(strlen(arg) > QWEN_ARG_MAX_LENGTH)
			QWEN_FAIL(QWEN_STR_BOUND_ERROR, "argument '%s' is %zu chars, max is %d", arg, strlen(arg), QWEN_ARG_MAX_LENGTH);
		bool is_long = (arg[1] == '-');
		bool is_short = !is_long;


		// checking the formatting of the argument. 
		if((strlen(arg) == 1) || (is_short && strlen(arg)>2) || (is_long && strlen(arg)==3)){
			QWEN_FAIL(QWEN_ARG_FORMAT_ERROR, "malformed option '%s': expected -x or --name", arg);
		} 

		//	if the user is asking for help, print qwen CLI usage.
		if(strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0){
			if(argv[i+1])
				QWEN_FAIL(QWEN_ARG_FORMAT_ERROR, "'%s' takes no further arguments, got '%s'", arg, argv[i+1]);
			QWEN_USAGE(options, count);
			exit(0);
		}

		//	checking the option the current argument matches with
		bool matched = false; 
		for(size_t j = 0; j < count; j++){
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
						QWEN_FAIL(QWEN_ARG_FORMAT_ERROR, "option '%s' expects a value", arg);
					char* option_value = argv[++i];
					char* endptr;
					if(options[j].dtype == ARG_FLOAT){
						f64 _option_value =  strtof(option_value, &endptr); 
						if(_option_value >= FLT_MAX)
							QWEN_FAIL(QWEN_BOUNDS_ERROR, "Option '%s' receieved an argument that was too large; %s > FLT_MAX", arg, option_value);
						*((f32*)options[j].target) = (f32)_option_value;
						if((endptr == option_value) || (*endptr != '\0')){
							QWEN_FAIL(QWEN_ARG_FORMAT_ERROR, "option '%s' expects a float, got '%s'", arg, option_value);
						}
					} 
					else if(options[j].dtype == ARG_INT){
						i64 _option_value =strtol(option_value, &endptr, 10); 
						if(_option_value >= INT32_MAX)
							QWEN_FAIL(QWEN_BOUNDS_ERROR, "Option '%s' receieved an argument that was too large; %s > INT32_MAX", arg, option_value);
						*((i32*)options[j].target) = (i32)_option_value;
						if((endptr == option_value) || (*endptr != '\0')){
							QWEN_FAIL(QWEN_ARG_FORMAT_ERROR, "option '%s' expects an integer, got '%s'", arg, option_value);
						}
					}
					else if(options[j].dtype == ARG_STR){
						if(strlen(option_value) > QWEN_INPUT_LENGTH)
							QWEN_FAIL(QWEN_STR_BOUND_ERROR, "value for '%s' is %zu chars, max is %d", arg, strlen(option_value), QWEN_INPUT_LENGTH);
						*((const char**)options[j].target) = option_value;

					}
				}

				matched = true; 
				break; 
			}
		}
		
		// if there is no option that matches with what the user provides, then return error.
		if(!matched)
			QWEN_FAIL(QWEN_OPT_ERROR, "unknown option '%s'", arg);
	}
	

	return QWEN_OK;
}



QWEN_STATUS   qwen_arena_init(QWEN_ARENA* arena, size_t capacity){
	if(!arena) QWEN_FAIL(QWEN_NULLPTR_ERROR, "arena is NULL");
	if(capacity == 0) QWEN_FAIL(QWEN_BOUNDS_ERROR, "arena capacity cannot be 0");
	if(capacity >= SIZE_MAX)
		QWEN_FAIL(QWEN_SIZE_OVERFLOW, "arena init failed: %zu >= SIZE_MAX", capacity);
	size_t page = (size_t)sysconf(_SC_PAGESIZE);
	size_t size = (capacity + page - 1) & ~(page - 1); // rounding capacity up to a multiple of the page size (4KB)
	void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if(p == MAP_FAILED){
		i32 err = errno;
		QWEN_FAIL(QWEN_ALLOC_ERROR, "mmap(%zu) failed: %s", size, strerror(err));
	} 
	arena->base = (u8*)p;
	arena->capacity = size;
	arena->offset = 0;
	arena->peak   = 0;
	return QWEN_OK;
}
 
 
 
size_t qwen_arena_mark(const QWEN_ARENA* arena){
	assert(arena);
	return arena->offset;
}
 
QWEN_STATUS   qwen_arena_destroy(QWEN_ARENA* arena){
	if(!arena) QWEN_FAIL(QWEN_NULLPTR_ERROR, "arena is NULL");
	if(!arena->base) QWEN_FAIL(QWEN_NULLPTR_ERROR, "arena->base is NULL (not initialized or already destroyed)");
	i32 _unmap_code = munmap(arena->base, arena->capacity);
	if(_unmap_code != 0){
		i32 err = errno;
		QWEN_FAIL(QWEN_ALLOC_ERROR, "munmap failed: %s", strerror(err));
	}
	arena->base = nullptr; 
	arena->offset = 0;
	arena->peak = 0; 
	arena->capacity = 0;
	return QWEN_OK;
}
 
 
QWEN_STATUS qwen_arena_reclaim(QWEN_ARENA* arena, size_t size){
	if(!arena) QWEN_FAIL(QWEN_NULLPTR_ERROR, "arena is NULL");
	if(!arena->base) QWEN_FAIL(QWEN_NULLPTR_ERROR, "arena->base is NULL (not initialized or already destroyed)");
	if(size > arena->offset)
		QWEN_FAIL(QWEN_BOUNDS_ERROR, "cannot reclaim %zu bytes: only %zu bytes in use", size, arena->offset);
	arena->offset -= size;
	return QWEN_OK;
}
 



QWEN_STATUS   qwen_arena_reset_to(QWEN_ARENA* arena, size_t mark){
	CHECK_NULL(arena, QWEN_NULLPTR_ERROR);
	CHECK_NULL(arena->base, QWEN_NULLPTR_ERROR);
	if(mark > arena->offset){
		QWEN_FAIL(QWEN_ARENA_INVALID_MARK_ERROR, "Invalid mark: requested mark (%zu) > current offset (%zu)", mark, arena->offset);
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
		QWEN_FAIL(QWEN_ARENA_FULL_ERROR, "Arena Full: %zu bytes requested, %zu bytes available", aligned_offset+size, arena->capacity);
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
		QWEN_FAIL(QWEN_ARENA_FULL_ERROR, "Arena Full: %zu bytes requested, %zu bytes available", num*sizeof(f32), arena->capacity);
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















