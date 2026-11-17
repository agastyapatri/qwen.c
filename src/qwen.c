#include "qwen.h" 
#include <stdio.h>
void read_safetensor(char* path_to_file){
/*	The first 8 bytes are a u64 giving the header length in bytes: N
 *	The next N bytes is the JSON header in UTF-8 
	{
		"__metadata__": {"format": "pt"},
		"model.layers.0.self_attn.q_proj.weight": {
		   "dtype": "BF16",
		   "shape": [896, 896],
		   "data_offsets": [1234, 1622826]
		},
	 ...
	}	
 *	The rest of the file is the data buffer.
 */ 
}



void print(){
	printf("Hello world\n");
}
