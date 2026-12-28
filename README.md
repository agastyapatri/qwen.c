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
*   _Note 2: This project heavily uses POSIX specific features -- `mmap` being the most significant. **This will not build on windows**_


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
```

### A note on dependencies
I've tried to keep the dependencies minimal. The key libraries I use are: 
1.  BLAS via OpenBLAS for `cblas_sgemm`, `cblas_sgemv` and in the future, `cblas_bgemm`. I also plan to support BLIS, which has a similar `cblas_*` interface. 
2.  [jsmn](https://github.com/zserge/jsmn) for ultra lightweight JSON tokenization. 
One could count OpenMP as a dependency as well, but I also plan on supporting single-threaded builds later.

##  Building this project 
To actually run the project: 
```bash
cd path/to/qwen.c
mkdir -p build 
make release 
./build/main --help //to print usage.
```
I also plan to provide a more robust build solution with CMake, with targeted builds on Apple and linux.


-------------------

##  Current Pursuit 
The token generation loop is written. What is left to be done: 
1.  CLI `--input` flag -> `input_token_ids` -> `qwen_generate()`
2.  ~Initial benchmarking~
3.  KV Cache
4.  `QWEN_RUN_STATE->logits` must have an index associated with it, the sorting strategy needs to change in `nucleus_sampling`
5.  Multithreading 
6.  Fixing the weight loading strategy: do not copy bf16->fp32







