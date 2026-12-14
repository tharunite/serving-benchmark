"""A small MLP in plain numpy: parameters, forward pass, save/load.

The same weights are used by every serving variant, so the benchmark compares
serving stacks and runtimes, never two different models.
"""
from __future__ import annotations

import numpy as np


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class MLP:
    def __init__(self, sizes, rng: np.random.Generator | None = None):
        rng = rng or np.random.default_rng(0)
        self.sizes = list(sizes)
        self.params = {}
        for i, (fan_in, fan_out) in enumerate(zip(self.sizes[:-1], self.sizes[1:]), start=1):
            # He initialisation, appropriate for ReLU hidden layers.
            self.params[f"W{i}"] = (rng.standard_normal((fan_in, fan_out)) * np.sqrt(2.0 / fan_in)).astype(np.float32)
            self.params[f"b{i}"] = np.zeros(fan_out, dtype=np.float32)
        self.n_layers = len(self.sizes) - 1

    def forward(self, x: np.ndarray):
        """Returns (logits, cache) for backprop."""
        h = x
        cache = [x]
        for i in range(1, self.n_layers):
            h = np.maximum(h @ self.params[f"W{i}"] + self.params[f"b{i}"], 0.0)
            cache.append(h)
        logits = h @ self.params[f"W{self.n_layers}"] + self.params[f"b{self.n_layers}"]
        return logits, cache

    def probs(self, x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        logits, _ = self.forward(x)
        return softmax(logits)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.probs(x).argmax(axis=1)

    def n_params(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def save(self, path: str) -> None:
        np.savez(path, sizes=np.array(self.sizes), **self.params)

    @classmethod
    def load(cls, path: str) -> "MLP":
        z = np.load(path)
        m = cls.__new__(cls)
        m.sizes = [int(s) for s in z["sizes"]]
        m.params = {k: z[k] for k in z.files if k != "sizes"}
        m.n_layers = len(m.sizes) - 1
        return m
