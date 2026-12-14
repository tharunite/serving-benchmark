# One model, four serving stacks

I trained one small neural network on MNIST, then served it four ways on the same machine and measured what each stack actually costs:

1. plain Python (`http.server`) with a numpy forward pass
2. plain Python with ONNX Runtime
3. Flask behind gunicorn with a numpy forward pass
4. Flask behind gunicorn with ONNX Runtime

The point is not to find a winner. It is to separate the three things people usually lump together when they say "the model is slow": the HTTP stack, the request handling, and the inference itself.

**Headline result: on a 535k-parameter model at batch size 1, the serving stack mattered about 2.5x and the inference runtime did not matter at all.** The same weights through ONNX Runtime were indistinguishable from numpy at the request level, because inference was under a quarter of the work per request. The runtime gap only appears once requests are batched.

| configuration | throughput at 1 client | p50 latency at 1 client | throughput at 32 clients | p99 at 32 clients |
|---|---|---|---|---|
| stdlib `http.server` + numpy | 3,280 req/s | 0.30 ms | 3,103 req/s | 24.2 ms |
| stdlib `http.server` + ONNX RT | 3,267 req/s | 0.30 ms | 3,029 req/s | 25.7 ms |
| Flask/gunicorn + numpy | 1,325 req/s | 0.74 ms | 1,410 req/s | 70.6 ms |
| Flask/gunicorn + ONNX RT | 1,325 req/s | 0.74 ms | 1,406 req/s | 71.3 ms |

All numbers in this README come from runs on the machine described at the bottom. Nothing here is estimated.

## Results

![throughput](results/charts/throughput_vs_concurrency.png)

![latency](results/charts/latency_vs_concurrency.png)

![cdf](results/charts/latency_cdf_c8.png)

![cpu](results/charts/cpu_per_request.png)

The dotted lines in the throughput chart are the same server answering `GET /health`, which does no inference. That is the ceiling of the HTTP stack alone, and it is what makes the rest of the chart readable:

| | `/health` throughput | `/predict` throughput | server CPU per `/health` request | server CPU per `/predict` request |
|---|---|---|---|---|
| stdlib `http.server` | 22,800 req/s | 3,280 req/s | 0.035 ms | 0.28 ms |
| Flask + gunicorn | 3,451 req/s | 1,325 req/s | 0.27 ms | 0.69 ms |

Serving an empty JSON object through Flask costs 8x the CPU of serving it through `http.server`. Adding the model on top of that costs 0.25 ms in the first case and 0.42 ms in the second.

Full per-level numbers are in [`results/summary.csv`](results/summary.csv). The per-request latency files (8 MB of individual samples) are not committed; `make bench` writes them to `results/raw/`.

## The model

A 784-512-256-10 MLP written in plain numpy: 535,818 parameters, ReLU hidden layers, softmax output, Adam, 4 epochs, batch 128.

- test accuracy 98.13% (trained in 11.4 s on one vCPU)
- weights: `model/mnist_mlp.npz`, trained from the raw MNIST idx files with no ML framework in the training path
- ONNX: `model/mnist_mlp.onnx`, built with `onnx.helper` straight from those numpy weights

The ONNX graph is verified against the numpy forward pass on 2,000 test images: max absolute difference 7.5e-07, argmax agreement 100% (`model/onnx_parity.json`). Every server returns the same answer, which is the first thing a benchmark like this has to prove and the first thing that is easy to get wrong.

The weights are not committed (2 MB each). `make train` regenerates both files in about 15 seconds.

## Why these four configurations

The two variables are the HTTP stack and the inference runtime, and I ran all four combinations so each variable can be read on its own:

- **stdlib + numpy vs stdlib + ONNX**: same server code, only the runtime changes.
- **Flask + numpy vs Flask + ONNX**: same, with a real WSGI stack in front.
- **stdlib + numpy vs Flask + numpy**: same runtime, only the HTTP stack changes.

A benchmark that changes both at once cannot tell you which one it measured. That is the mistake this design exists to avoid.

One deliberate choice in the Flask variant: gunicorn runs one worker with a 32-thread `gthread` pool. One worker because the box has one vCPU and more workers would just take turns; 32 threads because the highest concurrency tested is 32, so the pool is never the thing being measured. A production deployment would use several workers, and that is a different experiment.

## How the benchmark works

`bench/run_bench.py` starts a server, waits for `/health`, then drives load at 1, 2, 4, 8, 16 and 32 concurrent clients, then stops the server. Per configuration, in this order:

- `GET /health` at 1 and 8 clients, 6 s measured, to get the no-inference ceiling
- `POST /predict` at each concurrency level, 2 s warm-up discarded, 10 s measured

The load generator is closed-loop: each client has one keep-alive connection and sends its next request the moment the previous response is fully read. Concurrency is therefore the number of requests in flight, not a thread count that may or may not be busy.

Two details that changed the numbers by more than an order of magnitude, both of which are easy to miss:

- **TCP_NODELAY on both ends.** With Nagle on the client and delayed ACKs on the server, every request picked up a flat ~44 ms. The first run of this benchmark measured that timer, not the servers. `http.server` needs `disable_nagle_algorithm = True`; the client sets the socket option explicitly.
- **A raw-socket client.** `http.client` parses response headers with `email.parser`, which cost more CPU than the servers spend on inference. Since the client shares the single vCPU with the server, that showed up as latency the servers did not cause. The client now builds the request bytes once and reads until `Content-Length` is satisfied.

Latency is measured as wall time from writing the request to reading the last byte of the response, on the client, so it includes the kernel loopback path, the server's accept, the JSON decode, the inference, and the response encode.

Percentiles are computed over every request in the measured window, typically 13,000 to 33,000 samples per point. Throughput is requests divided by the wall-clock window of the measurement, not by a thread's idea of how long it ran.

CPU is read from `/proc` for the server's whole process tree, sampled only around the measured window so warm-up is excluded. It is reported as milliseconds of CPU per request, which on a one-core box is the most honest capacity number available.

## What is and is not a fair comparison

Fair, and verified:

- **Same weights everywhere.** One `.npz`, one ONNX export from it, parity checked numerically. No configuration was trained or tuned separately.
- **Same request and response**, byte-identical payloads built from real test images, eight of them cycled across clients so nothing can be cached per-input.
- **Same machine, same kernel, same Python**, one server at a time, nothing else running.
- **Same measurement code** for every configuration.

Not fair, and worth saying plainly:

- **The client and the server share one vCPU.** Every request in this benchmark costs the client CPU as well as the server CPU, and they compete. The client used 4 to 9% of the core during `/predict` runs and 23% during `/health` runs (where it is the bottleneck), so the throughput ceiling here is lower than the servers could reach with a separate load generator. The `/health` baseline is the honest upper bound for this harness, not for the servers.
- **One vCPU means concurrency does not add capacity.** From 1 to 32 clients, throughput is flat and latency grows linearly: 0.30 ms to 9.85 ms for the stdlib server, 0.74 ms to 19.6 ms for Flask. That is queueing, not a scaling curve. The same experiment on 8 cores would say something different about every configuration.
- **Batch size 1 is the least favourable case for an optimised runtime.** The model is small enough that per-call dispatch overhead dominates. Batched inference is measured separately below, and the ranking changes.
- **No network.** Loopback only, so no TLS, no real RTT, no packet loss, no connection setup cost after warm-up. On a real network, latency would be dominated by the network and the gaps between these stacks would shrink in relative terms.
- **Flask's development server is not used, and gunicorn's defaults are not tuned.** No keep-alive tuning, no `preload_app`, no response caching. A tuned deployment would close some of the gap to `http.server`.
- **A JSON float array is a poor wire format for an image** (784 numbers as text, about 12 KB per request). It is used here because it is identical across all four stacks and it is what a lot of real APIs actually do. A binary format would shift the balance toward the runtime that does not pay the Python decode cost.
- **ONNX Runtime is pinned to one thread** (`intra_op_num_threads=1`), which is the correct setting on one vCPU but not a general one.

So: this compares four specific stacks under one specific, deliberately constrained setup. It does not rank ONNX Runtime against numpy in general, and it does not predict what any of this does on a server with more cores.

## Where the time goes

`bench/microbench.py` times the pieces in-process, with no HTTP (`results/microbench.json`):

| step | median |
|---|---|
| `json.loads` of a 784-float payload | 0.051 ms |
| decode plus conversion to a float32 array | 0.065 ms |
| numpy forward pass | 0.057 ms |
| ONNX Runtime `run` | 0.044 ms |
| full predict handler, numpy | 0.143 ms |
| full predict handler, ONNX | 0.137 ms |
| response encode | 0.002 ms |

Inference is about 40% of the in-process handler and well under a fifth of a real request once the HTTP stack is included. That is the whole explanation for the flat runtime comparison.

Batch size is where the runtime starts to matter. Same weights, same machine, per-sample cost:

| batch | numpy | ONNX Runtime |
|---|---|---|
| 1 | 56.6 us/sample | 43.9 us/sample |
| 8 | 34.4 us/sample | 10.1 us/sample |
| 32 | 13.4 us/sample | 5.9 us/sample |

At batch 1 the runtime is 22% faster. At batch 32 it is 2.3x faster, and batching itself bought numpy 4.2x per sample. If this service had to handle 3,000 requests per second on one core, the answer is not a faster runtime, it is fewer, larger calls.

## What this means

- For a small model behind a single-request API, the framework is the cost centre. Flask costs about 0.4 ms of CPU per request more than `http.server` here, which is more than the entire inference.
- Choosing an optimised runtime does nothing measurable until the work per call grows or calls get batched. The 2.3x at batch 32 is real; the 0% at batch 1 is just as real.
- Throughput per core, not latency in isolation, is what to design against. On one core, all four stacks saturate at the same latency curve shape, and the only difference is where the curve starts.
- The measurement is easier to get wrong than the serving. Two bugs in this harness (Nagle, and an expensive client) each produced a bigger error than any difference between the four configurations.

## What I learned

I expected ONNX Runtime to win and it did not, at least not at batch size 1, and finding out why was more useful than the result. The model was simply too small for the runtime to matter next to JSON decoding and Python function calls.

The 44 ms I measured in my first run was not the servers at all. It was Nagle's algorithm and delayed ACKs on loopback, and it was 100x the real cost of inference. I only found it because the latency was suspiciously constant across concurrency levels, which is not how queueing behaves. Now I check for flat latency before believing any number.

Writing the load generator was harder than writing the servers. My first client used `http.client` and ate a third of the core, so I was partly measuring my own test code. Measuring the same server's `/health` endpoint turned out to be the cheapest way to see how much of a number belongs to the harness.

I also learned that a benchmark needs its own correctness check. The parity test between the numpy forward pass and the ONNX graph is the reason I can say the four configurations serve the same model, and it would have caught a silently wrong export before any of the timings meant anything.

## Reproduce

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
make train        # downloads MNIST, trains, exports ONNX, checks parity
make bench        # all four configurations, about 7 minutes
make microbench   # in-process component timings
```

To serve one configuration by hand:

```bash
make serve-onnx   # http://127.0.0.1:8002/predict
curl -s localhost:8002/predict -H 'Content-Type: application/json' \
  -d "{\"image\": $(python3 -c 'import json,numpy as np;print(json.dumps(np.zeros(784).tolist()))')}"
```

## Layout

```
src/data.py        MNIST idx reader (downloads on first use)
src/model.py       MLP: parameters, forward pass, save/load
src/train.py       Adam training loop, writes model/mnist_mlp.npz
src/export_onnx.py builds the ONNX graph and checks it against numpy
src/runtimes.py    the two runtimes behind one predict_batch() interface
src/payload.py     the request/response contract shared by all servers
servers/stdlib_server.py   http.server, threaded, --runtime numpy|onnx
servers/flask_app.py       Flask app, RUNTIME=numpy|onnx, run under gunicorn
bench/loadgen.py   closed-loop raw-socket client, CPU sampling
bench/run_bench.py starts servers, drives load, writes results/
bench/microbench.py in-process component timings
bench/plot.py      the four charts
```

## Environment

Everything below was measured on this machine, captured at run time in `results/environment.json`:

- Intel Xeon 6975P, 1 vCPU visible to the guest (KVM), 2 GB RAM, no GPU
- Linux (see `results/environment.json` for the kernel string), Python 3.10.12
- numpy 2.2.6, ONNX Runtime 1.23.2, onnx 1.23.2, Flask 3.1.3, gunicorn 27.0.1
- server and load generator on the same host, loopback, one server running at a time
- 10 s measured per point after a 2 s warm-up, 6 s for the `/health` baseline
