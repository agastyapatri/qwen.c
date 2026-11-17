#   Understanding the `qwen2.5-0.5B` architecture
![Qwen 2.5 0.5B Architecture, SVG from Opus 5.5](qwen25_05b_forward_pass.svg)
<img src="qwen25_05b_forward_pass.svg" alt="Qwen 2.5 0.5B Architecture, SVG from Opus 5.5" width="500" />

Qwen2.5-0.5B is a decoder only transformer. The best way to picture it is as one residual stream: a [T, 896] matrix holding one 896-dim vector per token. 

The stream enters at the embedding and leaves at the `lm_head`. Each of the 24 blocks never replaces that stream. It reads a normalized copy, computes something, and adds the results back - **The Pre Norm Design.** 
```c
x = x + Attention(RMSNorm(x))
x = x + MLP(RMSNorm(x))
```
With pre-norm, the stream itself is never normalized inside the blocks, so there's a clean path of additions from input to output. That keeps the training stable at depth. It's also why the model needs one final RMSNorm after the last block: the stream's magnitude has been grouwing through 48 additions and has to be normed before the output projection.


```c 
RMSNorm 
y_i = x_i / sqrt(mean(x*x) + 1e-6)*g_i
```
Compared with LayerNorm,it skips the mean subtraction and hads no bias. It only rescales each vector to unit RMS and then applies a learened pre channel gain. 

##  Attention in Qwen 
For each token's normlized vector `h`, 896 dim: 
-   Projections, with bias 
-   RoPE on q and k only 
-   Grouped Query Attention 
-   Concatenate the 14 head outputs.




