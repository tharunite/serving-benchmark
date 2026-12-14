"""The two inference runtimes, behind one interface.

Both are given exactly the same weights: numpy runtime reads model/mnist_mlp.npz,
the ONNX runtime reads model/mnist_mlp.onnx, which was exported from that same
npz (see src/export_onnx.py and model/onnx_parity.json).
"""
from __future__ import annotations

import numpy as np

from src.model import MLP


class NumpyRuntime:
    name = "numpy"

    def __init__(self, model_path: str = "model/mnist_mlp.npz"):
        self.model = MLP.load(model_path)

    def predict_batch(self, x: np.ndarray) -> np.ndarray:
        return self.model.probs(x)


class OnnxRuntime:
    name = "onnxruntime"

    def __init__(self, model_path: str = "model/mnist_mlp.onnx", threads: int = 1):
        import onnxruntime as ort

        so = ort.SessionOptions()
        # Pinned to one thread on purpose: the box has one vCPU, so extra threads
        # would only add contention. It also keeps the comparison deterministic.
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict_batch(self, x: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: np.asarray(x, dtype=np.float32)})[0]


def get_runtime(name: str, threads: int = 1):
    name = name.lower()
    if name in ("numpy", "np"):
        return NumpyRuntime()
    if name in ("onnx", "onnxruntime", "ort"):
        return OnnxRuntime(threads=threads)
    raise SystemExit(f"unknown runtime: {name}")
