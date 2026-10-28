#ifndef QWEN_SRC_QWEN_H
#define QWEN_SRC_QWEN_H

#include <cblas.h>
typedef struct tensor {
	int shape[4];
	float* data;
} tensor;







void print();
#endif
