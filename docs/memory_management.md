#   Memory management in `qwen`
This project uses an **arena allocator** to ensure maximum cache locality + hits, without pesky `malloc()` and `free()` use.

An arena allocator (also called a bump or a linear allocator) is one large block of memory that is reserved up front, plus an offset that marks how much of it is used.

- **Allocating** means rounding the offset up to the alignment that is needed, handing out a pointer at that position and advancing the offset by the requested size. There is no searching, no free lists  and no per-allocation headers.
- **Freeing a single allocation** is not supported. Everything in the arena is released together, either by resetting the offset to zero or by returning the whole block to the OS. 

This trades flexibility for simplicity. Every item in an arena shares a lifetime, which is suitable when all the



##  Design Decisions
The memory pool comes from `mmap(NULL, cap, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0)` returns a page aligned (4KiB or 16KiB on apple silicon), zeroed, lazily committed memory. This is the natural fit for the weight arena.

Make the base aligned to the largest alignment that you'll ever request. Once the base is aligned, aligning the offset is enough and you'll never need to look at the actual address.
`aligned = (offset + (a - 1)) & ~(a - 1);`

The default alignment for x86 cache lines is chosen to be 64. 

#### What happens on overflow 
For this inference engine, running out of space is a bug in the size calculation, not a runtime condition to recover from, where `malloc` returns a NULL and the program crashes at an arbitrary location. This adds a _ton_ of predictability and debuggability.

Tentatively: 

```c
typedef struct {
    u8* base;
    size_t capacity; 
    size_t offset; 
    size_t peak;        // high water mark for the largest offset ever reached. This tells us how to size the arena.
} QWEN_ARENA;


void qwen_arena_init(QWEN_ARENA *arena, size_t capacity); // reserve the backing block of memory, offset is set to 0;

void*  qwen_arena_alloc(QWEN_ARENA* arena, size_t size, size_t align);
size_t qwen_arena_mark(const QWEN_ARENA* arena);
void   qwen_arena_reset_to(QWEN_ARENA* arena, size_t mark);
void   qwen_arena_destroy(QWEN_ARENA* arena)





```



##  Why does alignment matter 
Alignment matters because hardware moves memory in fixed size, fixed-boundary chunks. Data that sits neatly inside those chunks is cheaper to load and sometimes required in order to be legal at all. 

Arena allocators need alignment within them because allocations are packed back to back. An allocation begins where the previous one ended. Inevitably, a portion of memory will need to be allocated which **does not move the offset cleanly to the next aligned location (a multiple of 4).** 

The arena has no idea what is going to be stored, so one has to pass in the alignment that is needed and the alignment step up adds the padding. 

###  The three levels where it will matter. 
1. **Correctness:** C requires a `f32` to sit at a 4 byte aligned address. Reading one through a misaligned `float*` is undefined behaviour. The compiler is allowed to assume alignment when it auto-vectorizes scalar loops. A misaligned pointer can then produce wrong results or a crash that has nothing to do with the actual math. 
**Alignment must be the minimum quality that an arena allocator has to guarantee** 

2.  **SIMD Loads** 
On modern CPUs, unaligned laod instructions run at full speed when the data happens to be aligned. So the instruction choice is not the real cost. 

3.  **Cache lines, 64 bytes on x86, 128 bytes on Apple M** 
The CPU fetches memory in whole cache lines. A vector load that straddles two lines, 





##   Designing an API around error codes 
1.  **Use error codes only for failures that can happen**: Split failures into two kinds: Runtime errors and Programmer errors. 
    -   Runtime failures are conditions that can occur even when the code is correct: The OS refuses the memory, or the arena runs out of space because the user asked for a `max_seq_len` too large for the capacity computed. These get error codes. 
    -   Programmer errors are bugs: `NULL` arena, `mark > offset`, allocating from a destroyed arena, an alignment that isnt a power of two. No caller can sensibly recover from these, so they get asserts or static asserts depending on when the check can occur. 

    | Function  | Can it fail at runtime  | Signature      |
    | --------  | -------                 | -------        |
    | `init`    | Yes, with OS alloc fails| `QWEN_STATUS`  |
    | `alloc`   | Yes, out of space       | `QWEN_STATUS`  |
    | `mark`    | No                      | `return size_t`|
    | `reset_to`| No, a bad mark is a bug | `void`         |
    | `destroy` | No, free cannot fail    | `void`         |


### `mmap()` and virtual memory
A program's process does not touch physical RAM addresses directly. Each process gets it's own virtual address space, a range of memory addresses that only belong to that process. A data structure called the page table, maintained by the OS kernel, maps the addresses in virtual memory to those in physical memory, and the CPU's memory management unit (MMU) translates the virtual addresses to physical addresses.  

This translation happens in fixed chunks called **page tables**, 4KiB on Linux and 16KiB on Apple Silicon. A virtual page either points to a physical page of memory or nothing at all. 

For each process, the kernel maintains a list of **mappings**, each of which are a record of three things: 
-   A range of virtual addresses 
-   Its permissions: Read, write, execute
-   What backs it: zeroed memory or a region of a file. 
`mmap()` and `munmap()` are functions that add or remove these records.

####    [mmap()](https://man7.org/linux/man-pages/man2/mmap.2.html)
`mmap` creates a new mapping and returns it's starting address. It does not allocate physical memory. It reserves virtual memory and records what should back them. 
```c
void* mmap(void* addr, size_t length, int prot, int flags, int fd, off_t offset);
```
-   `addr`: a suggested starting address for the new mapping. `addr = nullptr` makes the kernel choose the page aligned address at which to create a mapping. 
-   `length`: the size in bytes of the virtual memory requested. The kernel rounds up the argument provided to the nearest multiple of the page size. 
-   `prot`: the desired memory protection of the mapping. Options are: 
    -   `PROT_NONE`: Pages may not be accessed 
    -   `PROT_EXEC`: Pages may be executed 
    -   `PROT_READ`: Pages may be read 
    -   `PROT_WRITE`: Pages may be written
-   `flags`: describing the kind of mapping that is opened: 
    -   `MAP_ANONYMOUS`: no file behind the mapping, the memory is zero-initialized
    -   `MAP_PRIVATE`: Writes are only visible to the process. For a file this means a copy-on-write without changing the file on disk 
    -   `MAP_SHARED`: Writes are visible to other processes mapping the same thing and are written back to the file on disk.
    -   `fd
    -   `fd, offset`: which file to map and where in it to start. `offset` must be a multiple of the page size.
`mmap` returns the starting virtual address of the mapping. 

#### **What happens when the memory is touched** 
Right after `mmap` returns, none of the pages have physical memory behind them. When the code first reads or writes to a page: 
1.  the MMU raises a page fault because it cannot find a translation map between the virtual addresses and a physical address. 
2.  the kernel looks up the mapping that covers the address, which also confirms that the process is allowed.
3.  the kernel supplies a physical page of memory: 
    -   anonymous mapping fills the physical page of memory with zeros
    -   file mapping finds a part of the file in the page cache, reading it from disk if needed.
4.  the translation in the page table is installed 
















### Advantages of `mmap` for an arena allocator
-   Page alignement is guaranteed, 64 / 128 byte memory alignment is always met. 
-   Lazy commit: Only the amount of memory touched is used.
-   memory is zeroed at no extra cost. 
-   memory goes back to the OS as soon as it is 









































