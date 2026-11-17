#   huggingface `safetensors`
`safetensors` is a format for storing tensors safely, that does away with older, pickle based formats like `.pt`, or `.npz`. 
It is an extremely fast format to load and write to disk. The speedup is possible because the huggingface library is able to skip unnecessary CPU allocations. The library works by memory mapping the file, creating the tensor empty with pytorch and using `cudaMemcpy` directly to move the tensor to the GPU. 

##  Format
-   the first 8 bytes is a u64 containing the size of the header (N).
-   the next N bytes contains a JSON utf-8 string representing the header of the tensors 
    ```json 
	{
		"__metadata__": {"format": "pt"},
		"model.layers.0.self_attn.q_proj.weight": {
		   "dtype": "BF16",
		   "shape": [896, 896],
		   "data_offsets": [1234, 1622826]
		},
	 ...
	}	
    ```
-   the rest of the file contains the raw tensor data. `data_offsets` are [begin, end] from the start of the buffer. `__metadata__` can be skipped.
-   The tensor bytes start from the memory location (starting_loc + 8 + N + begin). The data is row-major and little-endian with now per-tensor headers or padding.

##  Loading the `model.safetensors` in C.
1.  `mmap` the whole file instead of `fread`. Use `open` -> `fstat` for the size -> `mmap(PROT_READ, MAP_PRIVATE)`. Each tensor is then just a pointer into the mapping, with no copying and no allocation. The OS pages the data in lazily as it is needed.
2.  Read the header length. `memcpy` the first 8 bytes into a `uint64_t`, since x86 and ARM are both little-endian. Sanity check that `8 + N < file_size` 
3.  Parse the JSON:
    -   **jsmn**: a single header tokenizer that does not allocate any memory. You walk the token array yourself.
    -   **cJSON**: easier to use because it builds a tree, but it relies heavily on `malloc` 
    -   Hand-rolled JSON parsing: the structure of the JSON in safetensors is fixed, `object -> string_key -> object with dtype, shape, data_offsets`
4.  Build a tensor table. Make one struct per tensor, then look up tensors by name. A linear scan with `strcmp` is fine because there are only about 290 tensors, and they are looked up only once at startup.
5.  Convert the dtype from BF16 to F32 for BLAS compatibility.




##  memory mapped file reading; `mmap()`
User code (any .c file, for instance) **does not interact with physical RAM chips directly.** Instead, the Operating System creates a giant illusion for every running program called the **Virtual Address Space**. 


