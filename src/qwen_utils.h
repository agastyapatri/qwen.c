/*
 *	utils.h is a stb-style header only library for: 
 *		-	CLI 
 *		-	arena allocation 
 *		-	file I/O
 */ 
#ifndef QWEN_UTILS_H
#define QWEN_UTILS_H
#include <stdarg.h> 
#include <stdbool.h> 
#include <stdint.h>
#include <stdio.h>


//	convenience typedefs 
typedef uint8_t  u8; 
typedef uint16_t u16; 
typedef uint32_t u32;
typedef uint64_t u64;
typedef int8_t   i8; 
typedef int16_t  i16; 
typedef int32_t  i32;
typedef int64_t  i64;
typedef float    f32;
typedef double   f64;
typedef _Float16 f16; 


//	buffer sizes to prevent overloads
static constexpr int QWEN_INPUT_LENGTH = 256; 
static constexpr int QWEN_ARG_MAX_LENGTH = 16; 


//	Apple M-series chips have differently sized cache lines than linux 
#ifdef __APPLE__
	static constexpr size_t MEMORY_ALIGNMENT =  128;
#elifdef __linux__
	static constexpr size_t MEMORY_ALIGNMENT =  64;
#else 
	#error "Unsupported Platform"
#endif


//	memory sizes for QWEN_ARENA
static constexpr size_t KiB = 1024;
static constexpr size_t MiB = 1024*KiB; 
static constexpr size_t GiB = 1024*MiB; 


//	convenience macros
#define CHECK_STATUS(expr) do { QWEN_STATUS s_ = (expr); if (s_ != QWEN_OK) { QWEN_ERROR(s_); return EXIT_FAILURE; } } while (0)
#define CHECK_NULL(ptr, error_code)	if(!ptr) return error_code;

// better error messages
#define QWEN_FAIL(code, ...) do { \
    fprintf(stderr, "%s:%d %s(): ", __FILE__, __LINE__, __func__); \
    fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); \
    return (code); } while (0)

//	error codes used throughout this project
typedef enum {
	QWEN_OK                      = 0,	// no error
	QWEN_ARG_FORMAT_ERROR        = -1,	// formatting issues with the way command line arguments are being provided
	QWEN_OPT_ERROR               = -2,	// user provided a CLI flag which is not supported.
	QWEN_STR_BOUND_ERROR         = -3,	// length of the string exceeds its expected bounds
	QWEN_ALLOC_ERROR             = -4, 	// memory allocation error for the arena
	QWEN_NULLPTR_ERROR           = -5,  // argument provided to the function is a NULL or a nullptr;
	QWEN_BOUNDS_ERROR            = -6,  // argument provided overflows / underflows a bound.
	QWEN_ARENA_FULL_ERROR        = -7, 	// the request does not fit in the remaining space of the arena 
	QWEN_ARENA_INVALID_MARK_ERROR= -8, 	// requested mark is beyond the current offset 
	QWEN_SIZE_OVERFLOW_ERROR     = -9,  // element_count x element_size does not fit in size_t 
	QWEN_FILE_OPEN_ERROR         = -10, // file opening error 
} QWEN_STATUS;

// static inline void QWEN_ERROR(QWEN_STATUS status){
// 	switch(status){
// 		case QWEN_ARG_FORMAT_ERROR: 
// 			fprintf(stderr, "QWEN ERROR %d: qwen CLI arguments are formatted incorrectly\n", status);
// 			break;
// 		case QWEN_OPT_ERROR:        
// 			fprintf(stderr, "QWEN ERROR %d: Invalid / No option provided to the qwen CLI\n", status);
// 			break;
// 		case QWEN_STR_BOUND_ERROR:        
// 			fprintf(stderr, "QWEN ERROR %d: Length of the string exceeds its expected bounds\n", status);
// 			break;
// 		case QWEN_ALLOC_ERROR: 
// 			fprintf(stderr, "QWEN ERROR %d: Memory allocation error\n", status);
// 			break;
// 		case QWEN_NULLPTR_ERROR: 
// 			fprintf(stderr, "QWEN ERROR %d: Argument provided is NULL / nullptr\n", status);
// 			break;
// 		case QWEN_BOUNDS_ERROR: 
// 			fprintf(stderr, "QWEN ERROR %d: Argument provided overflows / underflows a bound\n", status);
// 			break;
// 		case QWEN_ARENA_FULL_ERROR: 	
// 			fprintf(stderr, "QWEN_ERROR %d: Request does not fit in the remaining space of the arena memory pool\n", status);
// 			break;
// 		case QWEN_ARENA_INVALID_MARK_ERROR: 	
// 			fprintf(stderr, "QWEN_ERROR %d: Requested mark is beyond the current offset\n", status);
// 			break;
// 		case QWEN_SIZE_OVERFLOW_ERROR:   
// 			fprintf(stderr, "QWEN_ERROR %d: element_size does not fit in size_t\n", status);
// 			break;
// 		case QWEN_OK: 
// 			break;
// 	}
// }






//	possible datatypes for qwen CLI options
typedef enum {ARG_BOOL, ARG_INT, ARG_FLOAT, ARG_STR} QWEN_ARG_TYPE;


//	qwen inference parameters
typedef struct {
	f32 temperature;
	f32 top_p;
	f32 top_k;
	char* input;
	i32 steps;
	i32 seed;
} QWEN_CONFIG;


//	qwen CLI option struct
typedef struct {
	char short_name;		// e.g 'v' for -v. 0 if not applicable
	const char* long_name;  // e.g 'verbose' for '--verbose'. nullptr if not applicable
	QWEN_ARG_TYPE dtype;	// e.g ARG_STR for string 
	const char* help; 		// description for --help
	void* target;			// target variable to store the CLI option value in 
}QWEN_OPTION;

//	printing the qwen CLI usage; generated upon incorrect options or formatting errors
static inline void QWEN_USAGE(QWEN_OPTION* options, size_t count){
	fprintf(stdout, "Usage: qwen [OPTIONS] [ARGS ...]\n\nOptions:\n");
	fprintf(stdout, "\t-h, --help: Show qwen usage and exit\n");
	for(size_t i = 0; i < count; i++){
		fprintf(stdout, "\t");
		fprintf(stdout, "-%c", options[i].short_name);
		fprintf(stdout, ", ");
		fprintf(stdout, "--%s:", options[i].long_name);
		switch(options[i].dtype){
			case ARG_BOOL:
				fprintf(stdout, " <bool>");
				break;
			case ARG_INT:
				fprintf(stdout, " <int>");
				break;
			case ARG_FLOAT:
				fprintf(stdout, " <float>");
				break;
			case ARG_STR:
				fprintf(stdout, " <string>");
				break;
		}
		if(options[i].help){
			fprintf(stdout, " ");
			fprintf(stdout, "%s", options[i].help);
		}else{
			fprintf(stdout, "");
		}
		fprintf(stdout, "\n");
	}
}


/*	qwen CLI option parsing utility. 
 *	Available options: 
 *		- f32 temperature 
 *		- f32 top_p 
 *		- f32 top_k 
 *		- i32 num_steps 
 *		- char* input
 *
 *   Allowed CLI option formats: -short_name <value>, --long_name <value>| 
 *   Incorrect format: -long_name, --short_name
 *
 *
 *   If the CLI option is boolean, then the correct format is --long_name | -short_name
 *
 *   If no option is provided, the CLI will continue with the defaults. Viewing the defaults is as simple as ./build/main --help
 */
[[nodiscard("qwen status code is being discarded")]]
QWEN_STATUS QWEN_ARGPARSE(int argc, char* argv[], QWEN_OPTION* options, size_t count);




/*
 * qwen arena allocator
 *
 * base    : pointer to the start of the memory pool
 * capacity: amount of memory in the pool 
 * offset  : tracker for the amount of memory currently  in use.
 * peak    : maximum amount of memory used in the pool 
 */
typedef struct {
	u8*    base;	//  pointer to an array of bytes. Each increment is exactly a 1 byte bump
	size_t capacity;
	size_t offset  ;
	size_t peak    ;
} QWEN_ARENA;



//	Initializing a memory arena and allocating the memory pool
[[nodiscard]]
QWEN_STATUS   qwen_arena_init(QWEN_ARENA* arena, size_t capacity);


//	getting the current location of the arena offset
size_t qwen_arena_mark(const QWEN_ARENA* arena);


/*
Reclaiming 'size' bytes from the arena
Example: reclaiming the memory of an array of N f32s: qwen_arena_reclaim(&arena, sizeof(f32)*N)
*/
[[nodiscard]]
QWEN_STATUS qwen_arena_reclaim(QWEN_ARENA* arena, size_t size);



/*
resetting the offset to a location; all memory after mark will be overwritten.

mark is an earlier offset value which has been saved by the user.
*/
[[nodiscard]]
QWEN_STATUS   qwen_arena_reset_to(QWEN_ARENA* arena, size_t mark);

//	releasing the memory pool
[[nodiscard]]
QWEN_STATUS   qwen_arena_destroy(QWEN_ARENA* arena);


/*
 * typed wrapper for 32 bit floats over the private _qwen_arena_alloc
 *
 * -	QWEN_ARENA* arena: address to the arena being queried
 * -	f32** out: pointer to the location of the target buffer 
 * - 	size_t num: number of elements of f32 that the buffer is equalling / size of the f32 array needed.
*/
[[nodiscard]] 
QWEN_STATUS qwen_arena_alloc_f32(QWEN_ARENA* arena, f32** out, size_t num);



/*
 * typed wrapper for 8 bit unsigned integers over the private _qwen_arena_alloc
 *
 * -	QWEN_ARENA* arena: address to the arena being queried
 * -	u8** out: pointer to the location of the target buffer 
 * - 	size_t num: number of elements of u8 that the buffer is equalling / size of the u8 array needed.
*/
[[nodiscard]] 
QWEN_STATUS qwen_arena_alloc_u8(QWEN_ARENA* arena, u8** out, size_t num);







/*
 *	memory mapped opening of a safetensor file
 */
[[nodiscard]]
QWEN_STATUS qwen_safetensors_open(const char* path_to_file, u8** file_data, i32* file_size);


/*
 *	closing the safetensor file	
 */
[[nodiscard]]
QWEN_STATUS qwen_safetensors_close(u8* file_data, i32 file_size);


[[nodiscard]] 
QWEN_STATUS qwen_safetensors_read(const char* path_to_file);







#endif

#ifdef QWEN_UTIL_IMPLEMENTATION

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
#include <sys/stat.h>
#include <sys/types.h>
#include <fcntl.h>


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
		QWEN_FAIL(QWEN_SIZE_OVERFLOW_ERROR, "arena init failed: %zu >= SIZE_MAX", capacity);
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

QWEN_STATUS qwen_arena_alloc_u8(QWEN_ARENA* arena, u8** out, size_t num){
	if(!arena)
		return QWEN_NULLPTR_ERROR;
	if(num > (arena->capacity / sizeof(u8))){
		*out = nullptr;
		QWEN_FAIL(QWEN_ARENA_FULL_ERROR, "Arena Full: %zu bytes requested, %zu bytes available", num*sizeof(u8), arena->capacity);
	}
	size_t size = num * sizeof(u8);
	void* _local_ptr = nullptr;
	QWEN_STATUS status = arena_alloc_bytes(arena, &_local_ptr, size);
	if(status != QWEN_OK){
		*out = nullptr;
		return status; 
	}
	*out = _local_ptr;
	return status;
}


QWEN_STATUS qwen_safetensors_open(const char* path_to_file, u8** file_data, i32* file_size){
	i32 fd = open(path_to_file, O_RDONLY);
	if(fd == -1)
		QWEN_FAIL(QWEN_FILE_OPEN_ERROR, "File opening failed: %s", path_to_file);
	struct stat st;
	i32 fstat_out = fstat(fd, &st);
	if(fstat_out == -1)
		QWEN_FAIL(QWEN_FILE_OPEN_ERROR, "File opening failed: %s", path_to_file);
	if(st.st_size == 0)
		QWEN_FAIL(QWEN_BOUNDS_ERROR, "File provided is empty: %s", path_to_file);
	u8* data = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
	if(data == MAP_FAILED){
		i32 err = errno;
		QWEN_FAIL(QWEN_ALLOC_ERROR, "mmap() failed on file %s: %s", path_to_file, strerror(err));
	}
	*file_data = data;
	*file_size = st.st_size;
	close(fd);
	return QWEN_OK;
}

QWEN_STATUS qwen_safetensors_close(u8* file_data, i32 file_size){
	i32 _unmap_code = munmap((void*)file_data, file_size);
	if(_unmap_code != 0){
		i32 err = errno;
		QWEN_FAIL(QWEN_ALLOC_ERROR, "munmap failed: %s", strerror(err));
	}
	return QWEN_OK;
}





#endif
