"""The request/response contract shared by every server variant.

POST /predict  {"image": [784 floats in 0..1]}
            -> {"label": <int 0-9>, "confidence": <float>}
GET  /health  -> {"ok": true}   (no inference; used to measure stack overhead)
"""
from __future__ import annotations

import json

import numpy as np


def parse_image(raw: bytes) -> np.ndarray:
    payload = json.loads(raw)
    image = payload["image"]
    if len(image) != 784:
        raise ValueError(f"expected 784 values, got {len(image)}")
    return np.asarray(image, dtype=np.float32).reshape(1, 784)


def predict(runtime, raw: bytes) -> bytes:
    probs = runtime.predict_batch(parse_image(raw))
    label = int(probs[0].argmax())
    return json.dumps({"label": label, "confidence": round(float(probs[0, label]), 6)}).encode()
