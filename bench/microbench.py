"""In-process component timings, to explain where a single request's time goes.

No HTTP here: this times the pieces (JSON decode, array conversion, numpy
forward pass, ONNX Runtime inference) so the server numbers can be attributed.
"""
from __future__ import annotations

import json
import statistics
import time

import numpy as np

from src.data import load_mnist
from src.payload import predict as full_handler
from src.runtimes import OnnxRuntime, NumpyRuntime


def timeit(fn, n=1200, warmup=150):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e3)
    return {"median_ms": round(statistics.median(samples), 4),
            "p99_ms": round(sorted(samples)[int(0.99 * n)], 4)}


def main() -> None:
    _, _, x_test, _ = load_mnist("data")
    body = json.dumps({"image": x_test[0].round(4).tolist()}).encode()
    x = x_test[0:1].copy()
    np_rt = NumpyRuntime()
    onnx_rt = OnnxRuntime()

    results = {
        "json_decode_784_floats": timeit(lambda: json.loads(body)),
        "to_float32_array": timeit(lambda: np.asarray(json.loads(body)["image"], dtype=np.float32).reshape(1, 784)),
        "numpy_forward": timeit(lambda: np_rt.predict_batch(x)),
        "onnxruntime_run": timeit(lambda: onnx_rt.predict_batch(x)),
        "full_predict_handler_numpy": timeit(lambda: full_handler(np_rt, body)),
        "full_predict_handler_onnx": timeit(lambda: full_handler(onnx_rt, body)),
        "response_json_encode": timeit(lambda: json.dumps({"label": 7, "confidence": 0.999979}).encode()),
    }
    # batch scaling: where the runtime choice starts to matter
    batch = {}
    for bs in (1, 8, 32):
        xb = np.repeat(x, bs, axis=0).copy()
        np_ms = timeit(lambda: np_rt.predict_batch(xb), n=400, warmup=60)["median_ms"]
        on_ms = timeit(lambda: onnx_rt.predict_batch(xb), n=400, warmup=60)["median_ms"]
        batch[f"batch_{bs}"] = {
            "numpy_ms_per_batch": round(np_ms, 4), "onnx_ms_per_batch": round(on_ms, 4),
            "numpy_us_per_sample": round(np_ms * 1000 / bs, 2),
            "onnx_us_per_sample": round(on_ms * 1000 / bs, 2),
        }
    results["batch_scaling"] = batch
    print(json.dumps(results, indent=2))
    with open("results/microbench.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
