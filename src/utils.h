#ifndef QWEN_SRC_UTILS_H
#define QWEN_SRC_UTILS_H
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
	QWEN_OK                 = 0,		// no error
	QWEN_ARG_FORMAT_ERROR   = -1,	// formatting issues with the way command line arguments are being provided
	QWEN_OPT_ERROR          = -2,	// user provided a CLI flag which is not supported.
	QWEN_STR_BOUND_ERROR    = -3,	// length of the string exceeds its expected bounds
	QWEN_ALLOC_ERROR        = -4, 	// memory allocation error for the arena
	QWEN_NULLPTR_ERROR      = -5,    // argument provided to the function is a NULL or a nullptr;
	QWEN_BOUNDS_ERROR       = -6,    // argument provided overflows / underflows a bound.
	QWEN_ARENA_FULL         = -7, 	// the request does not fit in the remaining space of the arena 
	QWEN_ARENA_INVALID_MARK = -8, 	// requested mark is beyond the current offset 
	QWEN_SIZE_OVERFLOW      = -9,    // element_count x element_size does not fit in size_t 
} QWEN_STATUS;

static inline void QWEN_ERROR(QWEN_STATUS status){
	switch(status){
		case QWEN_ARG_FORMAT_ERROR: 
			fprintf(stderr, "QWEN ERROR %d: qwen CLI arguments are formatted incorrectly\n", status);
			break;
		case QWEN_OPT_ERROR:        
			fprintf(stderr, "QWEN ERROR %d: Invalid / No option provided to the qwen CLI\n", status);
			break;
		case QWEN_STR_BOUND_ERROR:        
			fprintf(stderr, "QWEN ERROR %d: Length of the string exceeds its expected bounds\n", status);
			break;
		case QWEN_ALLOC_ERROR: 
			fprintf(stderr, "QWEN ERROR %d: Memory allocation error\n", status);
			break;
		case QWEN_NULLPTR_ERROR: 
			fprintf(stderr, "QWEN ERROR %d: Argument provided is NULL / nullptr\n", status);
			break;
		case QWEN_BOUNDS_ERROR: 
			fprintf(stderr, "QWEN ERROR %d: Argument provided overflows / underflows a bound\n", status);
			break;
		case QWEN_ARENA_FULL: 	
			fprintf(stderr, "QWEN_ERROR %d: Request does not fit in the remaining space of the arena memory pool\n", status);
			break;
		case QWEN_ARENA_INVALID_MARK: 	
			fprintf(stderr, "QWEN_ERROR %d: Requested mark is beyond the current offset\n", status);
			break;
		case QWEN_SIZE_OVERFLOW:   
			fprintf(stderr, "QWEN_ERROR %d: element_size does not fit in size_t\n", status);
			break;
		case QWEN_OK: 
			break;
	}
}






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
[[nodiscard]] QWEN_STATUS qwen_arena_alloc_f32(QWEN_ARENA* arena, f32** out, size_t num);

#endif
