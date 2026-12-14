"""Train the MLP with Adam on MNIST and write model/mnist_mlp.npz + model/train_metrics.json."""
from __future__ import annotations

import json
import time

import numpy as np

from src.data import load_mnist
from src.model import MLP, softmax


def main(epochs: int = 4, batch_size: int = 128, lr: float = 1e-3, seed: int = 0) -> None:
    x_train, y_train, x_test, y_test = load_mnist("data")
    rng = np.random.default_rng(seed)
    model = MLP([784, 512, 256, 10], rng)

    keys = list(model.params)
    m = {k: np.zeros_like(model.params[k]) for k in keys}
    v = {k: np.zeros_like(model.params[k]) for k in keys}
    b1, b2, eps, t = 0.9, 0.999, 1e-8, 0

    n = len(x_train)
    history = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n)
        epoch_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb, yb = x_train[idx], y_train[idx]
            bs = len(idx)

            logits, cache = model.forward(xb)
            p = softmax(logits)
            loss = float(-np.log(p[np.arange(bs), yb] + 1e-12).mean())
            epoch_loss += loss * bs

            # backward
            dz = p.copy()
            dz[np.arange(bs), yb] -= 1.0
            dz /= bs
            grads = {}
            last = model.n_layers
            grads[f"W{last}"] = cache[-1].T @ dz
            grads[f"b{last}"] = dz.sum(axis=0)
            dh = dz @ model.params[f"W{last}"].T
            for i in range(last - 1, 0, -1):
                da = dh * (cache[i] > 0)
                grads[f"W{i}"] = cache[i - 1].T @ da
                grads[f"b{i}"] = da.sum(axis=0)
                dh = da @ model.params[f"W{i}"].T

            t += 1
            for k in keys:
                g = grads[k].astype(np.float32)
                m[k] = b1 * m[k] + (1 - b1) * g
                v[k] = b2 * v[k] + (1 - b2) * (g * g)
                mhat = m[k] / (1 - b1 ** t)
                vhat = v[k] / (1 - b2 ** t)
                model.params[k] -= (lr * mhat / (np.sqrt(vhat) + eps)).astype(np.float32)

        train_acc = float((model.predict(x_train[:10000]) == y_train[:10000]).mean())
        test_acc = float((model.predict(x_test) == y_test).mean())
        history.append({"epoch": epoch, "train_loss": epoch_loss / n,
                        "train_acc_10k": train_acc, "test_acc": test_acc})
        print(f"epoch {epoch}: loss {epoch_loss / n:.4f} train_acc {train_acc:.4f} test_acc {test_acc:.4f}", flush=True)

    elapsed = time.perf_counter() - started
    model.save("model/mnist_mlp.npz")
    metrics = {
        "architecture": model.sizes,
        "n_params": model.n_params(),
        "epochs": epochs,
        "batch_size": batch_size,
        "optimizer": f"Adam(lr={lr})",
        "train_seconds": round(elapsed, 2),
        "final_test_acc": history[-1]["test_acc"],
        "history": history,
    }
    with open("model/train_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"saved model/mnist_mlp.npz ({model.n_params()} params), trained in {elapsed:.1f}s, test acc {history[-1]['test_acc']:.4f}")


if __name__ == "__main__":
    main()
