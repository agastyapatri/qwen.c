import numpy as np
import matplotlib.pyplot as plt


def nucleus_sampling(
    logits: np.ndarray, temp: float, top_k: int, top_p: float
) -> np.ndarray:
    sorted_indices = np.argsort(logits)[::-1]
    logits = logits[sorted_indices]
    max = np.max(logits)
    logits = logits - max
    logits = logits / temp
    logits = np.exp(logits)
    probs = logits / np.sum(logits)
    probs[top_k:] = 0.0
    sum: float = 0
    for i in range(len(probs)):
        sum += probs[i]
        if sum >= top_p:
            break
    probs = probs[:i]
    # probs = probs / np.sum(logits)
    return logits


if __name__ == "__main__":
    top_k = 40
    top_p = 0.99
    before_temp = np.fromfile("reference/before_temp", dtype=np.float32)
    after_softmax = nucleus_sampling(before_temp, 0.5, top_k, top_p)
    x_axis = np.linspace(0, len(after_softmax), len(after_softmax), dtype=np.int32)
    plt.scatter(x_axis, after_softmax, color="r")
    plt.grid()
    plt.show()
