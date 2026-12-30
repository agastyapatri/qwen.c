

https://github.com/user-attachments/assets/d5f46e20-4b03-4492-846a-87837198e199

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
This is an almost-from-scratch, autodidactic implementation of `alibaba/qwen2.5-0.5B` inference in C23.
![A schematic of an arena allocator](/docs/qwen25_05b_forward_pass.svg)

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
        -h, --help: Show qwen usage and exit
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

