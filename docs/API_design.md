#   Designing an API around error codes 
1.  **Use error codes only for failures that can happen**: Split failures into two kinds: Runtime errors and Programmer errors. 
    -   Runtime failures are conditions that can occur even when the code is correct: The OS refuses the memory, or the arena runs out of space because the user asked for a `max_new_tokens` too large for the capacity computed. These get error codes. 
    -   Programmer errors are bugs: `NULL` arena, `mark > offset`, allocating from a destroyed arena, an alignment that isnt a power of two. No caller can sensibly recover from these, so they get asserts or static asserts depending on when the check can occur. 
