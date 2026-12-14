"""Charts from results/summary.csv and results/raw/*.csv."""
from __future__ import annotations

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CONFIGS = ["numpy-http", "onnx-http", "flask-numpy", "flask-onnx"]
COLORS = {"numpy-http": "#4C72B0", "onnx-http": "#DD8452", "flask-numpy": "#55A868", "flask-onnx": "#C44E52"}
MARKERS = {"numpy-http": "o", "onnx-http": "s", "flask-numpy": "^", "flask-onnx": "D"}
SHORT = {"numpy-http": "stdlib http.server + numpy", "onnx-http": "stdlib http.server + ONNX RT",
         "flask-numpy": "Flask/gunicorn + numpy", "flask-onnx": "Flask/gunicorn + ONNX RT"}
OUT = "results/charts"
HW = "1 vCPU Intel Xeon 6975P, 2 GB RAM, loopback HTTP, batch size 1, 10 s measured per point"


def load():
    rows = list(csv.DictReader(open("results/summary.csv")))
    for r in rows:
        for k in ("concurrency", "requests", "errors"):
            r[k] = int(r[k])
        for k in ("throughput_rps", "p50_ms", "p90_ms", "p99_ms", "mean_ms", "server_cpu_ms_per_req"):
            r[k] = float(r[k]) if r[k] not in ("", None) else float("nan")
    return rows


def series(rows, config, endpoint="predict"):
    pts = sorted([r for r in rows if r["config"] == config and r["endpoint"] == endpoint],
                 key=lambda r: r["concurrency"])
    return [p["concurrency"] for p in pts], pts


def style(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11, loc="left")
    ax.grid(alpha=0.25)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = load()
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 11})

    # 1. latency percentiles vs concurrency
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, key, title in ((axes[0], "p50_ms", "Median latency (p50)"),
                           (axes[1], "p99_ms", "Tail latency (p99)")):
        for c in CONFIGS:
            xs, pts = series(rows, c)
            ax.plot(xs, [p[key] for p in pts], marker=MARKERS[c], color=COLORS[c], label=SHORT[c], lw=1.6, ms=5)
        style(ax, "concurrent clients", "latency (ms)", title)
        ax.set_yscale("log")
        ax.set_yticklabels([f"{v:g}" for v in ax.get_yticks()])
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Request latency under closed-loop load", fontsize=12, x=0.01, ha="left")
    fig.text(0.01, 0.005, HW, fontsize=7, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(f"{OUT}/latency_vs_concurrency.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # 2. throughput vs concurrency, with the no-inference health baseline
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for c in CONFIGS:
        xs, pts = series(rows, c)
        ax.plot(xs, [p["throughput_rps"] for p in pts], marker=MARKERS[c], color=COLORS[c], label=SHORT[c], lw=1.6, ms=5)
        hx, hpts = series(rows, c, "health")
        ax.plot(hx, [p["throughput_rps"] for p in hpts], color=COLORS[c], alpha=0.35, ls=":", lw=1.2)
    ax.plot([], [], color="#999", ls=":", lw=1.2, label="same server, /health (no inference)")
    style(ax, "concurrent clients", "requests per second", "Throughput vs concurrency")
    ax.set_yscale("log")
    ax.set_yticks([3000, 10000, 20000, 30000])
    ax.set_yticklabels(["3k", "10k", "20k", "30k"])
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.text(0.01, 0.01, HW, fontsize=7, color="#555")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(f"{OUT}/throughput_vs_concurrency.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # 3. latency CDF at concurrency 8
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for c in CONFIGS:
        path = f"results/raw/{c}__predict__c8.csv"
        if not os.path.exists(path):
            continue
        lat = np.loadtxt(path, skiprows=1)
        lat.sort()
        ax.plot(lat, np.arange(1, lat.size + 1) / lat.size * 100, color=COLORS[c], label=SHORT[c], lw=1.6)
    ax.set_xscale("log")
    ax.set_xlabel("latency (ms)")
    ax.set_ylabel("percent of requests at or below (%)")
    ax.set_title("Latency distribution at 8 concurrent clients", fontsize=11, loc="left")
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.text(0.01, 0.01, HW, fontsize=7, color="#555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(f"{OUT}/latency_cdf_c8.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # 4. CPU cost per request, the clearest single comparison
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    width = 0.2
    levels = [1, 2, 4, 8, 16, 32]
    for i, c in enumerate(CONFIGS):
        xs, pts = series(rows, c)
        vals = [p["server_cpu_ms_per_req"] for p in pts]
        ax.bar([x + (i - 1.5) * width for x in range(len(levels))], vals, width,
               color=COLORS[c], label=SHORT[c])
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels([str(v) for v in levels])
    ax.set_xlabel("concurrent clients")
    ax.set_ylabel("server CPU per request (ms)")
    ax.set_title("Server CPU spent per request", fontsize=11, loc="left")
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.text(0.01, 0.01, HW, fontsize=7, color="#555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(f"{OUT}/cpu_per_request.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("charts written:", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
