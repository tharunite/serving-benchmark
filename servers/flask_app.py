"""Serving variant: Flask behind gunicorn.

  RUNTIME=numpy gunicorn -w 1 -k gthread --threads 8 -b 127.0.0.1:8003 servers.flask_app:app

gunicorn is the WSGI server in both flask variants, with identical worker
settings, so flask-numpy vs flask-onnx differs only in the inference runtime.
"""
from __future__ import annotations

import os

from flask import Flask, Response, request

from src.payload import predict
from src.runtimes import get_runtime

app = Flask(__name__)
app.logger.disabled = True
_runtime = None


def runtime():
    global _runtime
    if _runtime is None:
        _runtime = get_runtime(os.environ.get("RUNTIME", "numpy"))
    return _runtime


@app.get("/health")
def health():
    return Response('{"ok": true}', mimetype="application/json")


@app.post("/predict")
def predict_route():
    try:
        return Response(predict(runtime(), request.get_data()), mimetype="application/json")
    except Exception as exc:
        return Response(f'{{"error": "{exc}"}}', status=400, mimetype="application/json")
