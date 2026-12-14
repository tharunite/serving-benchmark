"""Orchestrates the benchmark: start a server, drive load at each concurrency
level, stop it, repeat. Writes results/raw/*.csv and results/summary.csv.

  python -m bench.run_bench --configs numpy-http --duration 10 --warmup 2
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import signal
import subprocess
import sys
import time
import urllib.request

from bench.loadgen import build_bodies, run_cell, tree_cpu_seconds

HOST = "127.0.0.1"
PYTHON = sys.executable
GUNICORN = os.path.join(os.path.dirname(sys.executable), "gunicorn")
PORTS = {"numpy-http": 8001, "onnx-http": 8002, "flask-numpy": 8003, "flask-onnx": 8004}

CONFIGS = {
    "numpy-http": {
        "cmd": [PYTHON, "-m", "servers.stdlib_server", "--runtime", "numpy"],
        "env": {},
        "label": "stdlib http.server + numpy",
    },
    "onnx-http": {
        "cmd": [PYTHON, "-m", "servers.stdlib_server", "--runtime", "onnx"],
        "env": {},
        "label": "stdlib http.server + ONNX Runtime",
    },
    "flask-numpy": {
        "cmd": [GUNICORN, "-w", "1", "-k", "gthread", "--threads", "32",
                "--log-level", "error", "--access-logfile", "/dev/null",
                "-b", f"{HOST}:{PORTS['flask-numpy']}", "servers.flask_app:app"],
        "env": {"RUNTIME": "numpy"},
        "label": "Flask + gunicorn (1 worker, 32 threads) + numpy",
    },
    "flask-onnx": {
        "cmd": [GUNICORN, "-w", "1", "-k", "gthread", "--threads", "32",
                "--log-level", "error", "--access-logfile", "/dev/null",
                "-b", f"{HOST}:{PORTS['flask-onnx']}", "servers.flask_app:app"],
        "env": {"RUNTIME": "onnx"},
        "label": "Flask + gunicorn (1 worker, 32 threads) + ONNX Runtime",
    },
}

FIELDS = ["config", "label", "endpoint", "concurrency", "requests", "errors", "wall_s",
          "throughput_rps", "mean_ms", "p50_ms", "p90_ms", "p99_ms", "max_ms",
          "server_cpu_s", "server_cpu_ms_per_req", "client_cpu_s", "client_cpu_pct"]


def wait_ready(port: int, timeout: float = 40.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://{HOST}:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.2)
    raise RuntimeError(f"server on port {port} did not become ready")


def environment() -> dict:
    import numpy, onnx, onnxruntime
    cpu = ""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    mem_kb = 0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    mem_kb = int(line.split()[1])
    except OSError:
        pass
    return {
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": platform.node(),
        "cpu_model": cpu,
        "vcpus_visible": os.cpu_count(),
        "mem_total_mb": round(mem_kb / 1024),
        "kernel": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "onnxruntime": onnxruntime.__version__,
        "onnx": onnx.__version__,
        "loadavg_at_start": os.getloadavg(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--levels", default="1,2,4,8,16,32")
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--warmup", type=float, default=2.0)
    ap.add_argument("--health-duration", type=float, default=6.0)
    ap.add_argument("--append", action="store_true", help="append to summary.csv instead of overwriting")
    args = ap.parse_args()

    os.makedirs("results/raw", exist_ok=True)
    levels = [int(x) for x in args.levels.split(",")]
    names = [x.strip() for x in args.configs.split(",") if x.strip()]

    with open("results/environment.json", "w") as f:
        json.dump(environment(), f, indent=2)

    bodies = build_bodies()
    mode = "a" if args.append else "w"
    with open("results/summary.csv", mode, newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if mode == "w":
            writer.writeheader()

        for name in names:
            cfg = CONFIGS[name]
            port = PORTS[name]
            env = dict(os.environ, **cfg["env"])
            cmd = cfg["cmd"] + (["--port", str(port)] if name.endswith("-http") else [])
            print(f"\n=== {name}: {cfg['label']}", flush=True)
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            try:
                wait_ready(port)
                time.sleep(1.0)

                cells = [("health", "/health", "GET", 1, args.health_duration, 1.0),
                         ("health", "/health", "GET", 8, args.health_duration, 1.0)]
                cells += [("predict", "/predict", "POST", c, args.duration, args.warmup) for c in levels]

                for endpoint, path, method, conc, dur, warm in cells:
                    stats, lat = run_cell(HOST, port, path, bodies, conc, warm, dur,
                                          method=method, server_pid=proc.pid)
                    server_cpu = stats["server_cpu_s"]
                    row = {
                        "config": name, "label": cfg["label"], "endpoint": endpoint,
                        "server_cpu_s": round(server_cpu, 3),
                        "server_cpu_ms_per_req": round(1000 * server_cpu / stats["requests"], 3) if stats["requests"] else "",
                        "client_cpu_pct": round(100 * stats["client_cpu_s"] / stats["wall_s"], 1) if stats["wall_s"] else "",
                        **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in stats.items()},
                    }
                    writer.writerow({k: row.get(k, "") for k in FIELDS})
                    fh.flush()
                    print(f"  {endpoint:7s} c={conc:2d}  {stats['throughput_rps']:8.1f} req/s  "
                          f"p50 {row.get('p50_ms', float('nan')):7.2f}  p99 {row.get('p99_ms', float('nan')):8.2f} ms  "
                          f"errs {stats['errors']}  srv_cpu {row['server_cpu_ms_per_req']} ms/req  "
                          f"client {row['client_cpu_pct']}%", flush=True)
                    if lat.size:
                        with open(f"results/raw/{name}__{endpoint}__c{conc}.csv", "w") as out:
                            out.write("latency_ms\n")
                            out.write("\n".join(f"{v * 1e3:.4f}" for v in lat))
                            out.write("\n")
                    time.sleep(0.5)
            finally:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                err = proc.stderr.read().decode()[-800:] if proc.stderr else ""
                if err.strip():
                    print(f"  [server stderr] {err.strip()[:400]}", flush=True)
                time.sleep(0.5)


if __name__ == "__main__":
    main()
