```
  ████████ █████ ███ █████  ██████  ████████       ██████ 
 ███▒▒███ ▒▒███ ▒███▒▒███  ███▒▒███▒▒███▒▒███     ███▒▒███
▒███ ▒███  ▒███ ▒███ ▒███ ▒███████  ▒███ ▒███    ▒███ ▒▒▒ 
▒███ ▒███  ▒▒███████████  ▒███▒▒▒   ▒███ ▒███    ▒███  ███
▒▒███████   ▒▒████▒████   ▒▒██████  ████ █████ ██▒▒██████ 
 ▒▒▒▒▒███    ▒▒▒▒ ▒▒▒▒     ▒▒▒▒▒▒  ▒▒▒▒ ▒▒▒▒▒ ▒▒  ▒▒▒▒▒▒  
     ▒███                                                 
     █████                                                
    ▒▒▒▒▒                                                 
```
This is an almost-from-scratch, autodidactic implementation of `alibaba/qwen2.5-0.5B` inference in C23. This project was inspired by similar educational engines like [karpathy's llama.c](https://github.com/karpathy/llama2.c) 

### Some Features
*   KV Cache 
*   Multithreading with OpenMP
*   Top-K with a min-heap
*   Memory mapped weight loading and arena allocation
*   BPE tokenizer

### Performance
| Version | Threads | Prefill (tok/s) | Decode (tok/s) | Total time (s) |
|:---|---:|---:|---:|---:|
| Baseline, no KV cache | 1 | 134.9 | 1.51 | 84.15 |
| Current | 1 | 115.2 | 13.05 | 10.02 |
| Current | 4 (default) | **265.1** | 18.66 | 6.93 |
| Current | 16 | 192.9 | **20.92** | **6.45** |

Measured on an i5-1240P with [`bench/bench.c`](bench/bench.c); values are medians. Prefill is for a 128-token prompt. Decode and total time are for 128 greedy tokens after an 11-token prompt. Peak memory use is about 2.8 GiB. To run it yourself: `make bench && ./build/bench --threads 4`.

The KV cache does not affect prefill; the single-thread difference is run-to-run variation.

*   _Note 1: This project is under very active development, things might change at a moment's notice_
*   _Note 2: This project heavily uses POSIX specific features -- `mmap` and `libomp` being the most significant. **This will not build on windows**_
*   _Note 3: I built and tested this project with clang on fedora linux, i've not yet tested how, or if, this builds on other systems_

##  Building and Using this Project
To actually run the project, first make sure that the required model assets are located at `path/to/qwen.c/src/assets` ([see below](#assets-and-dependencies) ). Then: 
```bash
cd path/to/qwen.c
mkdir -p build 
make release 
./build/qwen --temperature 1.0 --top_k 64 --top_p 0.9 --threads 4 --max_new_tokens 4096 --input "Hey what is going on yall"   
```
In action: 



https://github.com/user-attachments/assets/eb78839b-5f39-4015-9f5a-de733262b8d8




I also plan to provide a more robust build solution with CMake, with targeted builds on Apple and linux.







### Usage
You can play with some common inference parameters to see exactly how the output changes:
```bash
❯ ./build/qwen --help                                                                                           
Usage: qwen [OPTIONS] [ARGS ...]

Options:
        -h, --help: <string> Print the usage of the qwen CLI
        -t, --temperature: <float> Sampling temperature, default = 0.0f
        -p, --top_p: <float> Top-P sampling value, default = 0.9f
        -k, --top_k: <int> Top-K sampling value, default = 40
        -i, --input: <string> Input prompt, default = ''
        -s, --seed: <int> Random seed, default = 4096
        -m, --max_new_tokens: <int> Maximum number of tokens to generate, default = 64
        -n, --threads: <int> Number of OpenMP threads, default = 4
```




##  Assets and Dependencies
`qwen.c` relies on assets downloaded from [the huggingface repository for Qwen2.5/0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B).
The assets are: 
-   The model config: `config.json` 
-   vocbulary: `vocab.json`
-   model weights: `model.safetensors`
-   tokenizer configuration: `tokenizer_config.json`
-   the tokenizer itself: `tokenizer.json`
-   BPE merges: `merges.txt`

These assets are expected to be stored at `src/assets`. To populate your own copy of `qwen.c`, I recommend that you use the huggingface CLI. Downloading the raw files works too.

```bash 
uv pip install -U "huggingface_hub"
cd path/to/qwen.c           // replace with the actual directory location
mkdir -p src/assets
hf download Qwen/Qwen2.5-0.5B --local-dir src/assets
uv run reference/vocab.py   // converting the vocab.json file to a binary 
```

### A note on dependencies
I've tried to keep the dependencies minimal. The key libraries I use are: 
1.  BLAS via OpenBLAS for `cblas_sgemm`, `cblas_sgemv` and in the future, `cblas_bgemm`. I also plan to support BLIS, which has a similar `cblas_*` interface. 
2.  [jsmn](https://github.com/zserge/jsmn) for ultra lightweight JSON tokenization, this is included in the project source code under the MIT license
3.  OpenMP for multithreaded builds

