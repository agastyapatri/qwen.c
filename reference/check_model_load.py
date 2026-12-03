#!/usr/bin/env python3
"""Time qwen_model_load() against PyTorch / HuggingFace, then check every tensor matches.

1. Build the C wrapper (run from the repo root):
       cc -std=c2x -O2 -shared -fPIC -Isrc src/qwen_py.c src/qwen.c -o libqwen_py.so
2. Run:
       python check_load.py
"""

import argparse
import ctypes
import os
import tempfile
import time

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

p = argparse.ArgumentParser()
p.add_argument("--weights", default="src/assets/model.safetensors")
p.add_argument("--config", default="src/assets/config.json")
p.add_argument("--lib", default="./reference/libqwen_py.so")
p.add_argument(
    "--runs",
    type=int,
    default=3,
    help="timing runs per loader; the best one is reported",
)
args = p.parse_args()

lib = ctypes.CDLL(os.path.abspath(args.lib))
lib.qwen_py_load.argtypes = [ctypes.c_char_p]
lib.qwen_py_load.restype = ctypes.c_double
lib.qwen_py_get.argtypes = [ctypes.c_char_p]
lib.qwen_py_get.restype = ctypes.POINTER(ctypes.c_float)
lib.qwen_py_free.restype = None


def c_load():
    t = lib.qwen_py_load(args.weights.encode())
    if t < 0:
        lib.qwen_py_free()
        raise SystemExit("qwen_py_load failed (see the error printed above)")
    return t


# ---------------------------------------------------------------- timing
def time_c():
    t = c_load()
    lib.qwen_py_free()
    return t


def time_torch():
    # Same work as your loader: read the bf16 tensors, convert each to fp32.
    t0 = time.perf_counter()
    weights = {name: w.float() for name, w in load_file(args.weights).items()}
    t = time.perf_counter() - t0
    del weights
    return t


def time_hf(model_dir):
    # Full HF load: builds the Qwen2 model object as well as loading the weights.
    # On transformers older than 4.56, change dtype= to torch_dtype=.
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    t = time.perf_counter() - t0
    del model
    return t


# from_pretrained wants config.json and model.safetensors in one folder, so symlink them.
with tempfile.TemporaryDirectory() as model_dir:
    os.symlink(os.path.abspath(args.config), os.path.join(model_dir, "config.json"))
    os.symlink(
        os.path.abspath(args.weights), os.path.join(model_dir, "model.safetensors")
    )

    results = {
        "qwen_model_load (C)": min(time_c() for _ in range(args.runs)),
        "safetensors + torch .float()": min(time_torch() for _ in range(args.runs)),
        "HF from_pretrained (fp32)": min(time_hf(model_dir) for _ in range(args.runs)),
    }

c_time = results["qwen_model_load (C)"]
print(f"\nLoad time, best of {args.runs} runs:")
for name, t in results.items():
    print(f"  {name:30s} {t:7.3f} s   ({t / c_time:5.2f}x the C time)")


# ---------------------------------------------------------------- correctness
# bf16 -> fp32 is exact, so every value your loader produced must equal PyTorch's bit for bit.
print("\nComparing every tensor against PyTorch:")
c_load()
bad = 0
with safe_open(args.weights, framework="pt") as f:
    names = sorted(f.keys())
    for name in names:
        ref = f.get_tensor(name).float().numpy()
        ptr = lib.qwen_py_get(name.encode())
        if not ptr:
            print(f"  MISSING   {name}")
            bad += 1
            continue
        mine = np.ctypeslib.as_array(ptr, shape=ref.shape)
        if np.array_equal(mine, ref):
            continue
        wrong = mine != ref
        i = int(np.argmax(wrong.ravel()))
        print(
            f"  MISMATCH  {name}: {int(wrong.sum())}/{ref.size} values differ, "
            f"max |diff| = {np.abs(mine - ref).max():.3e}, "
            f"first at index {i}: got {mine.ravel()[i]}, expected {ref.ravel()[i]}"
        )
        bad += 1
lib.qwen_py_free()

print(f"\n{len(names) - bad}/{len(names)} tensors match exactly.")
raise SystemExit(1 if bad else 0)
