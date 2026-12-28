/*
 *	qwen_utils.h is a stb-style header only library for: 
 *		-	CLI 
 *		-	arena allocation 
 *		-	weight loading 
 *		-	metadata loading
 *		.....other misc operations
 */ 
#pragma once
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
	u64          seed;
	i32			 max_seq_len;
	i32			 threads;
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


/*
 * typed wrapper for 32 bit integers over the private _qwen_arena_alloc
 *
 * -	QWEN_ARENA* arena: address to the arena being queried
 * -	f32** out: pointer to the location of the target buffer 
 * - 	size_t num: number of elements of f32 that the buffer is equalling / size of the f32 array needed.
*/
[[nodiscard]] 
QWEN_STATUS qwen_arena_alloc_i32(QWEN_ARENA* arena, i32** out, size_t num);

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





