from transformers import AutoTokenizer
import numpy as np

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")

if __name__ == "__main__":
    tokens = np.fromfile("reference/tokens", dtype=np.int32)
    print(tok.decode(tokens))
