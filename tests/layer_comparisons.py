"""
this file tests the correctness of the layer outputs between the reference huggingface / torch tensor dump in reference/intermediate_tenosrs and qwen.c

This file contains:

1.  comparison metrics (MAE, MSE, relative error, etc.)
2.  Layer-by-layer checks for a certain token / array of tokens
3.  comparing the logit vector, top-k, top-p
4.  multi-token prompts


Strategy:
the actual comparison metrics will be carried out in python, the most important things to focus on are the per-layer correctness within a tight tolerance + exact token output on argmax.

This should be done on both single and multi token prompts. For a single token prompt (9707), we got the same token output as HF, but not for a prompt with 11 tokens. That is something we must investigate.

To compare the per-layer correctness, I will dump the per-layer output to .bin in C, load it in python along with the .pt reference tensors, and compare the raw data.


EVENTUALLY, THIS IS WHAT I WANT FROM THIS FILE:

1.  Give a prompt: "Hello..."
2.  Tokenize it with the huggingface tokenizer
3.  Pass the tokens to qwen.c and huggingface
4.  Dump the per-layer outputs
5.  Compare and report errors
"""

import torch
import numpy as np
import os

EMB_DIM: int = 896
SEQ_LEN: int = 1
PATH_TO_QWENC_OUTPUTS = "reference/intermediate_tensors"


if __name__ == "__main__":
    prompt = "hello"
    for _file in os.listdir(os.path.join(PATH_TO_QWENC_OUTPUTS, "output")):
        layer_name = "_".join(_file.split("_")[1:])
        data = np.fromfile(
            os.path.join(PATH_TO_QWENC_OUTPUTS, "output", _file), dtype=np.float32
        )
        data = data.reshape((SEQ_LEN, EMB_DIM))
        print(layer_name, ":\t", data.mean(), data.std(), data.max(), data.min())
        # break
