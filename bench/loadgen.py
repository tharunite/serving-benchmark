"""Closed-loop load generator.

Each concurrent worker owns one keep-alive HTTP connection and sends requests
back to back, recording the wall time of every request. That is the standard
closed-loop model: concurrency is the number of clients in flight, and latency
includes everything between writing the request and reading the full response
(client serialisation of the response body included).

Run as a library from bench/run_bench.py.
"""
from __future__ import annotations

import http.client
import json
import os
import socket
import threading
import time

import numpy as np


def tree_cpu_seconds(root_pid: int) -> float:
    """Total CPU seconds (user+sys) used by a process and all its descendants."""
    children = {}
    total = 0.0
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", "rb") as f:
                fields = f.read().rsplit(b")", 1)[1].split()
            ppid = int(fields[1])
            utime = int(fields[11]) / os.sysconf("SC_CLK_TCK")
            stime = int(fields[12]) / os.sysconf("SC_CLK_TCK")
        except (FileNotFoundError, ProcessLookupError, IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(entry))
        children[int(entry)] = children.get(int(entry), [])
        children[("cpu", int(entry))] = utime + stime
    stack = [root_pid]
    while stack:
        pid = stack.pop()
        total += children.get(("cpu", pid), 0.0)
        stack.extend(children.get(pid, []))
    return total


class RawClient:
    """Minimal keep-alive HTTP/1.1 client over a raw socket.

    http.client parses response headers with email.parser, which costs more CPU
    than the servers spend on inference. Since the client shares the single vCPU
    with the server, that cost would show up as fake latency. This client builds
    the request bytes once and reads until Content-Length is satisfied, nothing
    more.
    """

    def __init__(self, host: str, port: int, timeout: float = 30.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.buf = b""

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass

    def _read_response(self) -> int:
        while b"\r\n\r\n" not in self.buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("connection closed")
            self.buf += chunk
        head, _, rest = self.buf.partition(b"\r\n\r\n")
        length = 0
        for line in head.split(b"\r\n")[1:]:
            if line[:15].lower() == b"content-length:":
                length = int(line[15:])
                break
        while len(rest) < length:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("connection closed mid-body")
            rest += chunk
        self.buf = rest[length:]
        return int(head.split(b" ")[1])

    def request(self, raw: bytes):
        t0 = time.perf_counter()
        self.sock.sendall(raw)
        status = self._read_response()
        return status, t0, time.perf_counter()


def build_request(method: str, path: str, host: str, body: bytes | None) -> bytes:
    lines = [f"{method} {path} HTTP/1.1", f"Host: {host}", "Connection: keep-alive"]
    if body is not None:
        lines += ["Content-Type: application/json", f"Content-Length: {len(body)}"]
    return ("\r\n".join(lines) + "\r\n\r\n").encode() + (body or b"")


def run_cell(host: str, port: int, path: str, bodies: list[bytes], concurrency: int,
             warmup_s: float, duration_s: float, timeout: float = 30.0,
             method: str = "POST", server_pid: int | None = None) -> dict:
    """Drive `concurrency` keep-alive clients for `duration_s` and report stats.

    Closed loop: each client sends its next request as soon as the previous
    response has been read. Warm-up requests are discarded.
    """
    latencies: list[list[float]] = [[] for _ in range(concurrency)]
    errors = [0] * concurrency
    window = {"first": float("inf"), "last": 0.0}
    lock = threading.Lock()
    start_barrier = threading.Barrier(concurrency + 1)
    warm_barrier = threading.Barrier(concurrency + 1)
    payloads = [bodies[i % len(bodies)] for i in range(concurrency)]
    raw_requests = [build_request(method, path, host, None if method == "GET" else payloads[i])
                    for i in range(concurrency)]

    def worker(tid: int) -> None:
        client = RawClient(host, port, timeout)
        raw = raw_requests[tid]
        local = latencies[tid]
        try:
            start_barrier.wait()
            stop = time.perf_counter() + warmup_s
            while time.perf_counter() < stop:
                try:
                    client.request(raw)
                except Exception:
                    client.close()
                    client = RawClient(host, port, timeout)
            warm_barrier.wait()
            stop = time.perf_counter() + duration_s
            while time.perf_counter() < stop:
                try:
                    status, t0, t1 = client.request(raw)
                except Exception:
                    errors[tid] += 1
                    client.close()
                    client = RawClient(host, port, timeout)
                    continue
                if status != 200:
                    errors[tid] += 1
                    continue
                local.append(t1 - t0)
                with lock:
                    window["first"] = min(window["first"], t0)
                    window["last"] = max(window["last"], t1)
        finally:
            client.close()

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(concurrency)]
    cpu0 = os.times()
    for t in threads:
        t.start()
    start_barrier.wait()
    warm_barrier.wait()
    # CPU is sampled around the measured window only, so warm-up does not inflate it.
    srv_cpu0 = tree_cpu_seconds(server_pid) if server_pid else 0.0
    for t in threads:
        t.join(timeout=duration_s + timeout + 10)
    cpu1 = os.times()
    srv_cpu1 = tree_cpu_seconds(server_pid) if server_pid else 0.0
    client_cpu = (cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)

    all_lat = np.concatenate([np.array(x) for x in latencies]) if any(latencies) else np.array([])
    wall = max(window["last"] - window["first"], 1e-9)
    out = {
        "concurrency": concurrency,
        "requests": int(all_lat.size),
        "errors": int(sum(errors)),
        "wall_s": wall,
        "throughput_rps": (all_lat.size / wall) if all_lat.size else 0.0,
        "client_cpu_s": client_cpu,
        "server_cpu_s": srv_cpu1 - srv_cpu0,
    }
    if all_lat.size:
        out.update({
            "mean_ms": float(all_lat.mean() * 1e3),
            "p50_ms": float(np.percentile(all_lat, 50) * 1e3),
            "p90_ms": float(np.percentile(all_lat, 90) * 1e3),
            "p99_ms": float(np.percentile(all_lat, 99) * 1e3),
            "max_ms": float(all_lat.max() * 1e3),
        })
    return out, all_lat


def build_bodies(n: int = 8, seed: int = 0) -> list[bytes]:
    """Pre-serialised predict requests built from real test images."""
    from src.data import load_mnist

    _, _, x_test, _ = load_mnist("data")
    idx = np.random.default_rng(seed).choice(len(x_test), size=n, replace=False)
    return [json.dumps({"image": x_test[i].round(4).tolist()}).encode() for i in idx]
