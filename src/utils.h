#ifndef QWEN_SRC_UTILS_H
#define QWEN_SRC_UTILS_H
#include <stdarg.h> 
#include <stdbool.h> 
#include <stdint.h>
#include <stdio.h>


//	convenience typedefs for commonly used datatypes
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
static constexpr int QWEN_INPUT_LENGTH = 256; 
static constexpr int QWEN_ARG_MAX_LENGTH = 16; 

//	error codes used throughout this project
typedef enum {
	QWEN_OK              ,		// no error
	QWEN_ARG_FORMAT_ERROR,		// formatting issues with the way command line arguments are being provided
	QWEN_OPT_ERROR       ,		// user provided a CLI flag which is not supported.
	QWEN_STR_BOUND_ERROR ,		// length of the string exceeds its expected bounds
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
 */
[[nodiscard("qwen status code is being discarded")]]
QWEN_STATUS QWEN_ARGPARSE(int argc, char* argv[], QWEN_OPTION* options, size_t count);




#endif
