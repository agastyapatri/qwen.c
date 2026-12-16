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
from argparse import ArgumentParser
import os

EMB_DIM: int = 896
PATH_TO_QWENC_OUTPUTS = "reference/intermediate_tensors"

parser = ArgumentParser()
parser.add_argument("--seq_len", type=int, default=1)


args = parser.parse_args()


def MeanAbsErr(ref_tensor: np.ndarray, out_tensor: np.ndarray) -> np.float32:
    return np.float32(np.mean(np.abs(ref_tensor - out_tensor)))


def MaxAbsErr(ref_tensor: np.ndarray, out_tensor: np.ndarray) -> np.float32:
    return np.float32(np.max(np.abs(ref_tensor - out_tensor)))


def NormRelErr(ref_tensor: np.ndarray, out_tensor: np.ndarray) -> np.float32:
    return np.float32(
        np.linalg.norm(ref_tensor - out_tensor) / np.linalg.norm(ref_tensor)
    )


if __name__ == "__main__":
    prompt = "hello"
    i: int = 0
    for _file in sorted(os.listdir(os.path.join(PATH_TO_QWENC_OUTPUTS, "output"))):
        components = _file.split("_")
        prompt_idx = components[0]
        layer_name = "_".join(components[1:])
        prompt_idx = "prompt2"

        qwenc_data = np.fromfile(
            os.path.join(PATH_TO_QWENC_OUTPUTS, "output", _file), dtype=np.float32
        )
        qwenc_data = qwenc_data.reshape((args.seq_len, EMB_DIM))
        torch_tensor_name = f"{prompt_idx}_{layer_name}.pt"
        ref_data = (
            torch.load(
                os.path.join(PATH_TO_QWENC_OUTPUTS, "hf", torch_tensor_name),
            )
            .squeeze(0)
            .numpy()
        )
        print(
            f"{layer_name} MeanAbsErr: {MeanAbsErr(ref_data, qwenc_data)}, MaxAbsErr: {MaxAbsErr(ref_data, qwenc_data)}, NormRelErr: {NormRelErr(ref_data, qwenc_data)}"
        )
