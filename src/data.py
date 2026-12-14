"""MNIST loader.

Reads the original idx files directly with numpy so that nothing in the training
path depends on a machine-learning framework. Files are downloaded on first use
into data/ and cached there.
"""
from __future__ import annotations

import gzip
import os
import urllib.request

import numpy as np

BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _fetch(name: str, root: str) -> str:
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, name)
    if not os.path.exists(path):
        url = BASE_URL + name
        print(f"downloading {url}")
        with urllib.request.urlopen(url, timeout=120) as r, open(path, "wb") as f:
            f.write(r.read())
    return path


def _read_idx(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        data = f.read()
    magic = int.from_bytes(data[0:4], "big")
    ndim = magic & 0xFF
    dims = [int.from_bytes(data[4 + 4 * i:8 + 4 * i], "big") for i in range(ndim)]
    arr = np.frombuffer(data[4 + 4 * ndim:], dtype=np.uint8)
    return arr.reshape(dims)


def load_mnist(root: str = "data"):
    """Returns (x_train, y_train, x_test, y_test) with x in [0, 1] float32, shape (n, 784)."""
    paths = {k: _fetch(v, root) for k, v in FILES.items()}
    x_train = _read_idx(paths["train_images"]).reshape(-1, 784).astype(np.float32) / 255.0
    y_train = _read_idx(paths["train_labels"]).astype(np.int64)
    x_test = _read_idx(paths["test_images"]).reshape(-1, 784).astype(np.float32) / 255.0
    y_test = _read_idx(paths["test_labels"]).astype(np.int64)
    return x_train, y_train, x_test, y_test
