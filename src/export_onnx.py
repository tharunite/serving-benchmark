"""Build the ONNX graph from the trained numpy weights and verify it matches.

The MLP is small enough that the graph is written out by hand with onnx.helper:
MatMul -> Add -> ReLU per hidden layer, then Softmax. No framework is needed to
export it, and every weight comes straight from model/mnist_mlp.npz.
"""
from __future__ import annotations

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from src.data import load_mnist
from src.model import MLP


def build_onnx(model: MLP, path: str) -> None:
    nodes, inits = [], []
    prev = "image"
    last = model.n_layers
    for i in range(1, last + 1):
        w = model.params[f"W{i}"].astype(np.float32)
        b = model.params[f"b{i}"].astype(np.float32)
        inits.append(numpy_helper.from_array(w, f"W{i}"))
        inits.append(numpy_helper.from_array(b, f"b{i}"))
        nodes.append(helper.make_node("MatMul", [prev, f"W{i}"], [f"mm{i}"]))
        nodes.append(helper.make_node("Add", [f"mm{i}", f"b{i}"], [f"a{i}"]))
        out = f"h{i}" if i < last else "logits"
        if i < last:
            nodes.append(helper.make_node("Relu", [f"a{i}"], [out]))
        else:
            nodes.append(helper.make_node("Identity", [f"a{i}"], [out]))
        prev = out
    nodes.append(helper.make_node("Softmax", ["logits"], ["probs"], axis=1))

    graph = helper.make_graph(
        nodes,
        "mnist_mlp",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, ["batch", model.sizes[0]])],
        [helper.make_tensor_value_info("probs", TensorProto.FLOAT, ["batch", model.sizes[-1]])],
        inits,
    )
    m = helper.make_model(graph, producer_name="model-serving-benchmark",
                          opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, path)


def verify(model: MLP, path: str, n: int = 2000) -> dict:
    _, _, x_test, _ = load_mnist("data")
    x = x_test[:n]
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    onnx_probs = sess.run(None, {"image": x})[0]
    np_probs = model.probs(x)
    return {
        "samples": n,
        "max_abs_diff": float(np.abs(onnx_probs - np_probs).max()),
        "mean_abs_diff": float(np.abs(onnx_probs - np_probs).mean()),
        "argmax_agreement": float((onnx_probs.argmax(1) == np_probs.argmax(1)).mean()),
    }


if __name__ == "__main__":
    model = MLP.load("model/mnist_mlp.npz")
    build_onnx(model, "model/mnist_mlp.onnx")
    stats = verify(model, "model/mnist_mlp.onnx")
    print("parity check:", stats)
    import json, os
    os.makedirs("model", exist_ok=True)
    with open("model/onnx_parity.json", "w") as f:
        json.dump(stats, f, indent=2)
