`qwen` is layered like an onion: 
-   The user interacts with the outermost layer, the CLI: **LAYER 3** 
-   The CLI interfaces with the inference engine: architecture, forward pass, token outputs, metrics, eval suite, etc: **LAYER 2** 
-   The inference engine interacts with the compute kernels: **LAYER 0** 
