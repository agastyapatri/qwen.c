/*
 *	qwen_utils.h is a stb-style header only library for: 
 *		-	CLI 
 *		-	arena allocation 
 *		-	file I/O
 *		- 	other misc operations
 */ 
#ifndef QWEN_UTILS_H
#define QWEN_UTILS_H
#include <stdarg.h> 
#include <stdbool.h> 
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>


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


static inline f32 bf16_to_f32(uint16_t h) {
    uint32_t bits = (uint32_t)h << 16;
    f32 f; 
	memcpy(&f, &bits, 4);
    return f;
}


typedef enum {
	QWEN_UNKNOWN,
	QWEN_BOOL   , 
    QWEN_U8     ,
    QWEN_U16    ,
    QWEN_U32    ,
    QWEN_U64    ,
    QWEN_I8     ,
    QWEN_I16    ,
    QWEN_I32    ,
    QWEN_I64    ,
	QWEN_F16    ,
    QWEN_F32    ,
    QWEN_F64    ,
} QWEN_DTYPE;


//	buffer sizes to prevent overloads
static constexpr i32 QWEN_INPUT_LENGTH = 256; 
static constexpr i32 QWEN_ARG_MAX_LENGTH = 16; 

//	memory sizes for QWEN_ARENA
static constexpr size_t KiB = 1024;
static constexpr size_t MiB = 1024*KiB; 
static constexpr size_t GiB = 1024*MiB; 


//	Apple M-series chips have differently sized cache lines than linux 
#ifdef __APPLE__
	static constexpr size_t MEMORY_ALIGNMENT =  128;
#elifdef __linux__
	static constexpr size_t MEMORY_ALIGNMENT =  64;
#else 
	#error "Unsupported Platform"
#endif




//	checking NULL and exiting if true
#define CHECK_NULL(ptr, error_code) do { \
    if (!(ptr)) QWEN_FAIL((error_code), "%s is NULL", #ptr); } while (0)

// better error messages
#define QWEN_FAIL(code, ...) do { \
    fprintf(stderr, "%s:%d %s(): ", __FILE__, __LINE__, __func__); \
    fprintf(stderr, __VA_ARGS__);\
	fprintf(stderr, "\n"); \
    return (code); } while (0)


//	error codes used throughout this project
typedef enum {
	QWEN_OK                      = 0,	 // no error
	QWEN_ARG_FORMAT_ERROR        = -1,	 // formatting issues with the way command line arguments are being provided
	QWEN_OPT_ERROR               = -2,	 // user provided a CLI flag which is not supported.
	QWEN_STR_BOUND_ERROR         = -3,	 // length of the string exceeds its expected bounds
	QWEN_ALLOC_ERROR             = -4, 	 // memory allocation error for the arena
	QWEN_NULLPTR_ERROR           = -5,   // argument provided to the function is a NULL or a nullptr;
	QWEN_BOUNDS_ERROR            = -6,   // argument provided overflows / underflows a bound.
	QWEN_ARENA_FULL_ERROR        = -7, 	 // the request does not fit in the remaining space of the arena 
	QWEN_ARENA_INVALID_MARK_ERROR= -8, 	 // requested mark is beyond the current offset 
	QWEN_SIZE_OVERFLOW_ERROR     = -9,   // element_count x element_size does not fit in size_t 
	QWEN_FILE_OPEN_ERROR         = -10,  // file opening error 
	QWEN_MMAP_ERROR              = -11,  // mmap-ing failed during file loading / arena allocation
	QWEN_NAN_ERROR               = -12,  // NAN appared somewhere in the calculatoin 
	QWEN_JSON_PARSE_ERROR        = -13,  // safetensor JSON header could not be parsed
} QWEN_STATUS;


//	possible datatypes for qwen CLI options
typedef enum {ARG_BOOL, ARG_INT, ARG_FLOAT, ARG_STR} QWEN_ARG_TYPE;



//	qwen inference parameters
typedef struct {
	f32          temperature;
	f32          top_p;
	i32          top_k;
	const char*  input;
	i32          steps;
	i32          seed;
} QWEN_CLI_CONFIG;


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
		if(options[i].short_name)
			fprintf(stdout, "-%c", options[i].short_name);
		if(options[i].short_name && options[i].long_name)
			fprintf(stdout, ", ");
		if(options[i].long_name)
			fprintf(stdout, "--%s", options[i].long_name);
		fprintf(stdout, ":");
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
			fprintf(stdout, " %s", options[i].help);
		}else{
			fprintf(stdout, "");
		}
		fprintf(stdout, "\n");
	}
}


/*	qwen CLI option parsing utility.
 *
 *	Formats:  -x <value>   --name <value>   (value-taking options)
 *	          -x           --name           (ARG_BOOL options: sets target to true)
 *	Rejected: -name, --x, positional arguments, -xVALUE, --name=value
 *
 *	Each QWEN_OPTION needs a short_name, a long_name, or both, and a non-NULL
 *	target. The table is validated before any argument is read.
 *
 *	ARG_FLOAT values must be finite and >= 0. ARG_INT values must fit in i32.
 *	Options not given on the command line keep whatever value their target
 *	already holds, so set your defaults before calling.
 *
 *	-h / --help prints usage and exits the process.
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
resetting the offset to a location; all memory after mark will be overwritten.

mark is an earlier offset value which has been saved by the user.
*/
void qwen_arena_reset_to(QWEN_ARENA* arena, size_t mark);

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
[[nodiscard]] QWEN_STATUS qwen_arena_alloc_u8(QWEN_ARENA* arena, u8** out, size_t num);



typedef struct {
	const char* name; 	       // points into the mmaped JSON. Not a copy
	i32 name_len; 		       // JSON strings are not null terminated
	i32 ndim; 			       // 1 or 2 for the weights of this model
	u64 shape[2];		       // [dim0, 1] for rank 1 matrices
	const u8* data_offset;		// base + 8 + N + data_offsets[0] into the safetensor buffer
	size_t nbytes; 		        // data_offsets[1] - data_offsets[0]
} QWEN_TENSOR_DESC;

//	Struct to track the model weight shapes and offsets
typedef struct{
	i32 num_tensors;
	QWEN_TENSOR_DESC* tensors;
} QWEN_MODEL_METADATA;


/*
 *	MEMORY MAPPED OPENING OF A SAFETENSOR FILE
 */
[[nodiscard]]
QWEN_STATUS qwen_safetensors_open(const char* path_to_file, const u8** file_data, size_t* file_size);

/*
 *	CLOSING THE SAFETENSOR FILE	
 */
[[nodiscard]]
QWEN_STATUS qwen_safetensors_close(const u8* file_data, size_t file_size);

/*
 * RETRIEVING THE WEIGHT MATRIX SHAPES, DATA OFFSETS FROM THE SAFETENSOR JSON HEADER.
 *
 * This function reads ONLY the JSON header from the safetensors file and 
 * stores for each tensor, the shape and data offsets. 
 *
 * THIS FUNCTION DOES NOT ACTUALLY STORE THE RAW TENSOR DATA. That will come later.
 *
 * -	const u8* base: address to the beginning of the safetensors file
 * -	size_t size: number of bytes in that file
 * -	QWEN_MODEL_METADATA* metadata: pointer to the struct which stores the tensor metadata.
 * -	QWEN_ARENA* arena: allowing for dynamic allocation within the function that outlasts the scope of its stack frame
 */
[[nodiscard]]
QWEN_STATUS qwen_safetensors_read_metadata(const u8* base, size_t size, QWEN_MODEL_METADATA* metadata, QWEN_ARENA* arena);







#endif		// QWEN_UTILS_H

#ifdef QWEN_UTILS_IMPLEMENTATION
#ifndef QWEN_UTILS_IMPLEMENTATION_GUARD
#define QWEN_UTILS_IMPLEMENTATION_GUARD
#define JSMN_STATIC
#include "jsmn.h"
#include <assert.h>
#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h> 
#include <unistd.h> 
#include <sys/stat.h>
#include <sys/types.h>
#include <fcntl.h>


QWEN_STATUS QWEN_ARGPARSE(int argc, char* argv[], QWEN_OPTION* options, size_t count){
	// validating argc and argv
	if(!argv || (count > 0 && !options))
		QWEN_FAIL(QWEN_NULLPTR_ERROR, "argv or options is NULL");


	// validating the options table before reading argv
	for(size_t j = 0; j < count; j++){
		if(!options[j].short_name && !options[j].long_name)
			QWEN_FAIL(QWEN_NULLPTR_ERROR, "option %zu has neither a long name or a short name", j);
		if(!options[j].target)
			QWEN_FAIL(QWEN_NULLPTR_ERROR, "option %zu has a NULL target", j);
	}

	//	no CLI arguments are passed, the only entry to argv is the program name and there is nothing to read
	if(argc == 1){
		return QWEN_OK;
	}

	//	stepping through the user provided arguments / values
	for(int i = 1; i < argc; i++){
		char* arg = argv[i];

		//	each CLI argument must begin with eitehr '-' or '--'
		if(arg[0] != '-')
			QWEN_FAIL(QWEN_ARG_FORMAT_ERROR, "Argument '%s' must begin with -", arg);

		//	validating the length of the argument provided
		size_t arg_len = strlen(arg);
		if(arg_len > QWEN_ARG_MAX_LENGTH)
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
			
			//	if one of the arguments is '-h' or '--help', ignore 
			if(options[j].short_name == 'h' || (options[j].long_name && !(strcmp(options[j].long_name, "help"))))
				continue;

			//	checking if the name of the argument provided matches with the current option name. If not, continue 
			bool name_match = is_long 
				? (options[j].long_name && strcmp(arg + 2, options[j].long_name) == 0)
				: (options[j].short_name && arg[1] == options[j].short_name && arg[2] == '\0');
			if(!name_match)	
				continue;



			//	IF THE OPTION HAS BEEN FOUND, EXTRACT THE VALUE OF THE OPTION AND STORE IN THE TARGET CONFIG VARIABLE. 
			if(options[j].dtype == ARG_BOOL){
				*((bool*)options[j].target) = true;
			}
			else{
				if(i + 1 >= argc)
					QWEN_FAIL(QWEN_ARG_FORMAT_ERROR, "option '%s' expects a value", arg);
				char* option_value = argv[++i];
				char* endptr = nullptr;

				if(options[j].dtype == ARG_FLOAT){
					f64 value =  strtof(option_value, &endptr); 
					
					//	checking the formatting of the argument. Must be --<flag> <value>
					if((endptr == option_value) || (*endptr != '\0')){
						QWEN_FAIL(QWEN_ARG_FORMAT_ERROR, "option '%s' expects a float, got '%s'", arg, option_value);
					}
					
					//	checking for NaN's and inf's 
					if(isnan(value))
						QWEN_FAIL(QWEN_NAN_ERROR, "option '%s' got a NaN", arg);
					if(isinf(value))
						QWEN_FAIL(QWEN_BOUNDS_ERROR, "option '%s': %s is outside the f32 range", arg, option_value);
					if(value < 0.0f)
						QWEN_FAIL(QWEN_BOUNDS_ERROR, "option '%s' must be >=0, got '%s'", arg, option_value);


					//	extracting the value
					*((f32*)options[j].target) = (f32)value;
				} 

				else if(options[j].dtype == ARG_INT){
					errno = 0;
					i64 value = strtol(option_value, &endptr, 10); 
					if((endptr == option_value) || (*endptr != '\0')){
						QWEN_FAIL(QWEN_ARG_FORMAT_ERROR, "option '%s' expects an integer, got '%s'", arg, option_value);
					}
					if(errno == ERANGE || value < INT32_MIN || value > INT32_MAX)
						QWEN_FAIL(QWEN_BOUNDS_ERROR, "option '%s': '%s' is outside the i32 range [%d, %d]", arg, option_value, INT32_MIN, INT32_MAX);

					*((i32*)options[j].target) = (i32)value;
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
		
		// if there is no option that matches with what the user provides, then return error.
		if(!matched)
			QWEN_FAIL(QWEN_OPT_ERROR, "unknown option '%s'", arg);
	}
	

	return QWEN_OK;
}



QWEN_STATUS   qwen_arena_init(QWEN_ARENA* arena, size_t capacity){
	if(!arena)        QWEN_FAIL(QWEN_NULLPTR_ERROR, "arena is NULL");
	if(capacity == 0) QWEN_FAIL(QWEN_BOUNDS_ERROR, "arena capacity cannot be 0");
	errno = 0;
	long page_l = sysconf(_SC_PAGESIZE);
	if(page_l < 0){
		i32 err = errno;
		QWEN_FAIL(QWEN_ALLOC_ERROR, "sysconf(_SC_PAGESIZE) failed: %s", err ? strerror(err) : "no page size reported");
	}
	size_t page = page_l;
	if(capacity > SIZE_MAX - (page - 1))
		QWEN_FAIL(QWEN_SIZE_OVERFLOW_ERROR, "arena capacity %zu overflows when roundign up the page size", capacity);
	size_t size = (capacity + page - 1) & ~(page - 1); // rounding capacity up to a multiple of the page size (4KB)
	void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

	//	beaming huge pages - 2MiB - instead of 4KiB ones.
	// #ifdef __linux__
	// 	madvise(p, size, MADV_HUGEPAGE);
	// #endif

	if(p == MAP_FAILED){
		i32 err = errno;
		QWEN_FAIL(QWEN_ALLOC_ERROR, "mmap(%zu) failed: %s", size, strerror(err));
	} 
	assert(((uintptr_t)p % MEMORY_ALIGNMENT) == 0);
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
 
 


void qwen_arena_reset_to(QWEN_ARENA* arena, size_t mark){
	if(!(arena && arena->base)){
		fprintf(stderr, "Argument(s) are NULL in qwen_arena_reset_to()");
		exit(EXIT_FAILURE);
	}
	if(mark > arena->offset){
		fprintf(stderr, "Provided mark > offset in qwen_arena_reset_to()");
		exit(EXIT_FAILURE);
	}
	arena->offset  = mark;
}


//	Private type generic helper for retrieving the memory chunk 
//	Not to be used by user-facing code.
static QWEN_STATUS arena_alloc_bytes(QWEN_ARENA* arena, void** out, size_t size){
	if(!(arena && arena->base) || !out)
		QWEN_FAIL(QWEN_NULLPTR_ERROR, "Argument(s) are NULL");
	*out = nullptr;
	if(size > arena->capacity){
		QWEN_FAIL(QWEN_BOUNDS_ERROR, "Size (%zu) > Capacity (%zu)", size, arena->capacity);
	}

	//	aligning the offset to the next compatible address.
	//	This op discards at maximum MEMORY_ALIGNMENT - 1 byte 
	size_t aligned_offset = (arena->offset + (MEMORY_ALIGNMENT - 1)) & ~(MEMORY_ALIGNMENT - 1);
	size_t available = (aligned_offset < arena->capacity) ? arena->capacity - aligned_offset : 0;

	//	checking if the new offset + size requested is compatible with the memory in the arena 
	if(size > available){
		QWEN_FAIL(QWEN_ARENA_FULL_ERROR, "Arena Full: %zu bytes requested, %zu bytes available", size, available);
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
	if(!(arena && arena->base) || !out){
		QWEN_FAIL(QWEN_NULLPTR_ERROR, "Argument(s) are NULL");
	}
	if(num > (SIZE_MAX / sizeof(f32))){
		if(out)	*out = nullptr;
		QWEN_FAIL(QWEN_SIZE_OVERFLOW_ERROR, "%zu elements x %zu element_size, overflows size_t", num, sizeof(f32));
	}
	size_t size = num * sizeof(f32);
	void* _local_ptr = nullptr;
	QWEN_STATUS status = arena_alloc_bytes(arena, &_local_ptr, size);
	if(status != QWEN_OK){
		*out = nullptr;
		return status; 
	}
	*out = (f32*)_local_ptr;
	return status;
}

QWEN_STATUS qwen_arena_alloc_u8(QWEN_ARENA* arena, u8** out, size_t num){
	if(!(arena && arena->base) || !out){
		QWEN_FAIL(QWEN_NULLPTR_ERROR, "Argument(s) are NULL");
	}
	if(num > (SIZE_MAX / sizeof(u8))){
		if(out)	*out = nullptr;
		QWEN_FAIL(QWEN_SIZE_OVERFLOW_ERROR, "%zu elements x %zu element_size overflows size_t", num, sizeof(u8));
	}
	size_t size = num * sizeof(u8);
	void* _local_ptr = nullptr;
	QWEN_STATUS status = arena_alloc_bytes(arena, &_local_ptr, size);
	if(status != QWEN_OK){
		*out = nullptr;
		return status; 
	}
	*out = (u8*)_local_ptr;
	return status;
}


QWEN_STATUS qwen_safetensors_open(const char* path_to_file, const u8** file_data, size_t* file_size){
	//	invalid  / NULL arguments 
	if(!(path_to_file && file_data && file_size)){
		QWEN_FAIL(QWEN_NULLPTR_ERROR, "Arguments provided are nullptr");
	}

	//	checking that the file path provided has a .safetensors extension
	const char* target_extension = ".safetensors";
	size_t len = strlen(path_to_file);
	size_t ext_len = strlen(target_extension);
	if((len < ext_len) || (strcmp(path_to_file + len - ext_len, target_extension) != 0))
		QWEN_FAIL(QWEN_FILE_OPEN_ERROR, "Invalid file provided; <filename>.safetensors expected");

	//	opening the file 
	i32 fd = open(path_to_file, O_RDONLY);
	if(fd == -1){
		i32 err = errno;
		QWEN_FAIL(QWEN_FILE_OPEN_ERROR, "File open failed on %s: ERROR %s", path_to_file, strerror(err));
	}

	//	getting the size of the opened file in bytes
	struct stat st;
	i32 fstat_out = fstat(fd, &st);
	if(fstat_out == -1){
		i32 err = errno;
		close(fd);
		QWEN_FAIL(QWEN_FILE_OPEN_ERROR, "fstat failed on %s: ERROR %s", path_to_file, strerror(err));
	}

	//	if the file is empty, close the file and return error 
	if(st.st_size == 0){
		close(fd);
		QWEN_FAIL(QWEN_BOUNDS_ERROR, "Empty file %s", path_to_file);
	}


	//	mmap-ing the file 
	const u8* data = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
	if(data == MAP_FAILED){
		i32 err = errno;
		close(fd);
		QWEN_FAIL(QWEN_MMAP_ERROR, "mmap() failed on file %s: ERROR %s", path_to_file, strerror(err));
	}

	//	saving the pointer to the file + it's size after mmap-ing the file 
	*file_data = data;
	*file_size = (size_t)st.st_size;

	// closing the file 
	close(fd);
	return QWEN_OK;
}





QWEN_STATUS qwen_safetensors_close(const u8* file_data, size_t file_size){
	//	invalid / NULL argumetns 
	if(!file_data)
		QWEN_FAIL(QWEN_NULLPTR_ERROR, "Arguments provided are nullptr");
	if(file_size == 0){
		QWEN_FAIL(QWEN_BOUNDS_ERROR, "File size cannot be 0");
	}

	//	unmapping the file 
	i32 _unmap_code = munmap((void*)file_data, file_size);
	if(_unmap_code != 0){
		i32 err = errno;
		QWEN_FAIL(QWEN_MMAP_ERROR, "munmap failed: %s", strerror(err));
	}
	return QWEN_OK;
}



static bool tok_eq(const char* js, const jsmntok_t* t, const char* s){
	size_t n = strlen(s);
	return t->type == JSMN_STRING 
		&& (size_t)(t->end - t->start) == n
		&& memcmp(js + t->start, s, n) == 0;
}

static bool tok_u64(const char* js, const jsmntok_t* t, u64* out){
	if(t->type != JSMN_PRIMITIVE) return false; 
	u64 v = 0; 
	for(i32 p = t->start; p < t->end; p++){
		char c = js[p];
		if(c < '0' || c > '9') return false;
		v = v*10 + (u64)(c - '0');
	}
	*out = v;
	return true;
}


/*	READING THE SAFETENSORS FILE 
 *	this function depends on jsmn.h (https://github.com/zserge/jsmn) 
 *
 *	A safetensors file is structured as : 
	 [ 8 bytes ][ N bytes][ rest of file]
	    |            |          |
	header size  JSON header  raw tensor bytes

 *	The JSON header looks like: 
{
  "__metadata__": {"format": "pt"},
  "model.layers.0.self_attn.q_proj.weight": {
	"dtype": "BF16",
	"shape": [896, 896],
	"data_offsets": [1234, 1622826]
  },
  ...
}
 *
 */

QWEN_STATUS qwen_safetensors_read_metadata(const u8* base, size_t size, QWEN_MODEL_METADATA* metadata, QWEN_ARENA* arena){
	// size_t offset = 0;
	if(!(base && metadata && arena))
		QWEN_FAIL(QWEN_NULLPTR_ERROR, "Argument(s) is NULL");
	//	the JSON header length is given by the first 8 bytes of the data buffer
	u64 N = 0;		
	if(size < 8)
		QWEN_FAIL(QWEN_BOUNDS_ERROR, "size provided is smaller than 8 bytes");
	memcpy(&N, base, sizeof(u64));
	if(N >= size - 8)
		QWEN_FAIL(QWEN_BOUNDS_ERROR, "size provided is smaller than sizeof(uint64_t): %zu > %zu", 8+N, size);


	//	loading the json parser via jsmn
	const char* json_data = (const char*)base + 8; 
	jsmn_parser parser;
	jsmn_init(&parser);

	//	counting the number of tokens 
	i32 num_tokens = jsmn_parse(&parser, json_data, (size_t)N, nullptr, 0);
	if(num_tokens < 1)
		QWEN_FAIL(QWEN_JSON_PARSE_ERROR, "JSON parsing failed in model.safetensors");

	//	tokenizing into a single flat buffer
	jsmntok_t tokens[num_tokens];
	jsmn_init(&parser);  
	i32 parsed = jsmn_parse(&parser, json_data, (size_t)N, tokens, num_tokens);
	if(parsed != num_tokens || tokens[0].type != JSMN_OBJECT)
		QWEN_FAIL(QWEN_JSON_PARSE_ERROR, "JSON parsing failed in model.safetensors");


	const i32 NUM_TENSORS = (tokens[0].type == JSMN_OBJECT) ? tokens[0].size - 1 : 0;
	const size_t entry_mark = qwen_arena_mark(arena); 	// bookmark for re-setting the arena offset upon a failed allocation
	#define FAIL_RESET(code, ...) do { \
		qwen_arena_reset_to(arena, entry_mark); \
		QWEN_FAIL((code), __VA_ARGS__); } while (0)

	//	allocating the array of tensors
	QWEN_TENSOR_DESC* _tensors = nullptr; // local variable for arena alloc
	QWEN_STATUS alloc_status = qwen_arena_alloc_u8(arena, (u8**)&_tensors, NUM_TENSORS * sizeof(QWEN_TENSOR_DESC));
	if(alloc_status != QWEN_OK){
		QWEN_FAIL(QWEN_ALLOC_ERROR, "Arena allocation failed for the QWEN_TENSOR_DESC array");
	} 

	//	reading the tensor info from the safetensors file into the metadata table.
	i32 idx = 0;		// 0 <= idx < 290
	for(i32 i = 0; i < num_tokens; i++){
		const jsmntok_t* current_token = &(tokens[i]); 
		if(tok_eq(json_data, current_token, "__metadata__") || 
			tok_eq(json_data, current_token, "format")      || 
			tok_eq(json_data, current_token, "pt")){
			continue;
		}

		//	check if the current token is a model tensor
		bool IS_CURRENT_MODEL_WEIGHT = false;
		if(current_token->type == JSMN_STRING){
			if(current_token->end - current_token->start < 0){
				FAIL_RESET(QWEN_JSON_PARSE_ERROR, "Invalid start / end offsets in safetensor JSON header");
			} 
			IS_CURRENT_MODEL_WEIGHT = !(memcmp(json_data + current_token->start, "model.", 6));
		}


		//	if it is a model weight, extract and increment i to the end of params
		if(!IS_CURRENT_MODEL_WEIGHT)	continue;

		if(idx >= NUM_TENSORS)
			FAIL_RESET(QWEN_JSON_PARSE_ERROR, "Found more tensors than the top level keys (%d)", NUM_TENSORS);

		// extracting the name of the tensor 







		/* 
		A typical model weight JSON object looks like this. Length can vary depending on the shape of the weight matrix. 
			JSMN_STRING
				JSMN_OBJECT
				JSMN_STRING
				JSMN_STRING
				JSMN_STRING
				JSMN_ARRAY
				JSMN_PRIMITIVE
				JSMN_PRIMITIVE
				JSMN_STRING
				JSMN_ARRAY
				JSMN_PRIMITIVE
				JSMN_PRIMITIVE
		I have to iterate through this array, extract all the info as i go along
		*/
		u64 tensor_shapes[4] = {0, 0, 0, 0};   // shape0, shape1, offset_start, offset_end
		i32 ndim = 0;
		bool ok = false;
		bool is_weight_2d = (tokens[i + 7].type == JSMN_PRIMITIVE);
		if(is_weight_2d){
			ndim = 2;
			const jsmntok_t* shape0 = &(tokens[i + 6]);
			const jsmntok_t* shape1 = &(tokens[i + 7]);
			const jsmntok_t* offset_start = &(tokens[i + 10]);
			const jsmntok_t* offset_end = &(tokens[i + 11]);

			// if the shape token contains corrupted / unexpected data, fail
			ok = tok_u64(json_data, shape0, &(tensor_shapes[0]))       && 
				 tok_u64(json_data, shape1, &(tensor_shapes[1]))       && 
				 tok_u64(json_data, offset_start, &(tensor_shapes[2])) && 
				 tok_u64(json_data, offset_end, &(tensor_shapes[3]));
			i+=11;

		}else{
			ndim  = 1;
			const jsmntok_t* shape0 = &(tokens[i + 6]);
			const jsmntok_t* offset_start = &(tokens[i + 9]);
			const jsmntok_t* offset_end = &(tokens[i + 10]);

			// if the shape token contains corrupted / unexpected data, fail
			ok = tok_u64(json_data, shape0, &(tensor_shapes[0]))       && 
				 tok_u64(json_data, offset_start, &(tensor_shapes[2])) && 
				 tok_u64(json_data, offset_end, &(tensor_shapes[3]));
			tensor_shapes[1] = 1;
			i+=10;
		}
		if(!ok)
			FAIL_RESET(QWEN_JSON_PARSE_ERROR, "tensor %d: non-numerical data shape or offest", idx);
		tensor_shapes[2] += 8 + N;
		tensor_shapes[3] += 8 + N;
		if(tensor_shapes[3] < tensor_shapes[2] || tensor_shapes[3] > size)
			FAIL_RESET(QWEN_BOUNDS_ERROR, "tensor %d: data offsets are outside the file", idx);
		if (tensor_shapes[3] - tensor_shapes[2] != 2*(tensor_shapes[0] * tensor_shapes[1]))
			FAIL_RESET(QWEN_BOUNDS_ERROR, "tensor %d: byte count does not match bf16 shape", idx);

		// populating the current entry of the tensor metadata table
		_tensors[idx].ndim        = ndim;
		_tensors[idx].shape[0]    = tensor_shapes[0];
		_tensors[idx].shape[1]    = tensor_shapes[1];
		_tensors[idx].nbytes      = tensor_shapes[3] - tensor_shapes[2];
		_tensors[idx].data_offset = (base + tensor_shapes[2]);
		_tensors[idx].name        = json_data + current_token->start;
		_tensors[idx].name_len    = current_token->end - current_token->start;



		idx++;
	}
	if(idx != NUM_TENSORS)	FAIL_RESET(QWEN_JSON_PARSE_ERROR, "Found %d tensors when %d were expected", idx, NUM_TENSORS);
	#undef FAIL_RESET
	metadata->tensors = (QWEN_TENSOR_DESC*)_tensors;
	metadata->num_tensors = NUM_TENSORS;
	return QWEN_OK;
}

 








#endif // QWEN_UTILS_IMPLEMENTATION_GUARD
#endif // QWEN_UTILS_IMPLEMENTATION
