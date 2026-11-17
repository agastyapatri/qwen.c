#   Streaming SIMD Extentions
SSE is a single instruction multiple data instruction set extension for the x86 computer architecture. 
SIMD allows a single CPU instruction to perform the exact same mathematical or logical operation on multiple data pieces simultaneously. SSE added eight 128 bit XMM registers, focusing on supporting single precision floating point values. 

The C headers `<xmmintrin.h>, <emmintrin.h>, <immintrin.h>` contain C functions that map directly to SSE assembly instructions while allowing the compiler to manage register allocation and optimization. 

The most basic data type for the original SSE is `__m128`; this is a 128 bit register that holds exactly four f32 numbers. To use SSE, one must arrange their data so that four operations can happen simultaneously.



