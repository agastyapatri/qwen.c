#include "utils.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>

QWEN_STATUS QWEN_ARGPARSE(int argc, char* argv[], QWEN_OPTION* options, size_t count){
	//	no CLI arguments are passed, the only entry to argv is the program name;
	if(argc == 1){
		return QWEN_OPT_ERROR;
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

