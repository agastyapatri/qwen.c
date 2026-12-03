#   Memory Management in `qwen.c`
1.  Write about why arena allocation was used
    -   Highlight the downsides of using `malloc` for this. 
    -   Highlight how engines like `llama.cpp` use arena allocation 
2.  Dive into how arena allocation was implemented
    -   mention `mmap()` and `munmap()`
3.  Highlight the similarities and differences between `QWEN_ARENA` and the `llama.cpp` allocation strategy
4.  Example: allocating a 2 GiB f32 buffer.

















## The strategy

`qwen` never calls `malloc()` or `free()` for model data. Everything long-lived goes into a single **arena** (bump allocator), `QWEN_ARENA` in `src/qwen_utils.h`:

```c
typedef struct { u8* base; size_t capacity; size_t offset; size_t peak; } QWEN_ARENA;
```

- **Reservation.** `qwen_arena_init()` rounds the capacity up to the page size and calls `mmap(MAP_PRIVATE | MAP_ANONYMOUS)`. `main.c` reserves 2 GiB. Pages are zeroed and committed lazily, so only memory that is actually touched costs RAM.
- **Allocation.** `arena_alloc_bytes()` rounds `offset` up to `MEMORY_ALIGNMENT` (64 bytes on Linux, 128 on Apple Silicon, one cache line), returns `base + offset` and bumps the offset. `peak` records the high-water mark, which is used to size the arena.
- **Rollback.** Individual frees are not supported. Functions take a `qwen_arena_mark()` on entry. If anything fails, `FAIL_RESET` calls `qwen_arena_reset_to(mark)`, so a failed load leaves no half-built state behind.
- **Release.** `qwen_arena_destroy()` returns the whole block with one `munmap()`.
- **Errors.** Runtime failures (the `mmap` fails, the arena is full) return a `QWEN_STATUS`. Bugs are caught by asserts.

The arena is laid out in load order:

```
[tensor metadata][QWEN_LAYER x 24][embed][layer 0..23 weights][final_norm]
```

The `model.safetensors` file is `mmap`ed read-only as a separate mapping. `qwen_safetensors_read_metadata()` builds the `QWEN_TENSOR_DESC` table in the arena. Each table entry holds pointers (`name`, `data_offset`) into the mapped file rather than copies. `qwen_model_load()` then converts every bf16 weight into an f32 buffer in the arena. That conversion is why the arena needs roughly 2 GB for 0.5B parameters.

## Comparison with llama.cpp

**Similarities**

- **Up-front pools, not per-tensor heap calls.** A `ggml_context` is itself a linear allocator over a fixed buffer: tensor headers are bumped into it, and the context is freed all at once.
- **The model file is `mmap`ed.** Both projects map the weight file instead of `read()`ing it.
- **Aligned tensor data.** ggml backend buffers also align every tensor.
- **Measuring before sizing.** ggml's graph allocator can run a measure pass to find the worst-case compute buffer. `peak` plays the same role here.

**Differences**

| | `qwen` | llama.cpp |
|---|---|---|
| Weights | Copied out of the mapping and widened to f32 | Used **in place** from the mapped GGUF file (zero-copy), kept quantized and dequantized inside kernels |
| Pools | One arena for metadata and weights | Separate buffers: a `no_alloc` metadata context, weight buffers, a KV cache buffer and a compute buffer |
| Activations | Not yet allocated | `ggml_gallocr` analyses tensor lifetimes across the compute graph and reuses memory for intermediates |
| Devices | CPU only | Backend buffers (CPU, CUDA, Metal, Vulkan…), with layers split across devices |
| Failure cleanup | Mark/reset rollback | Free the context or buffer |

The trade-off: widening to f32 keeps the kernels simple, but costs memory. llama.cpp holds the same model in about 1 GB (bf16) or less when quantized, while `qwen` needs about 2 GB.
