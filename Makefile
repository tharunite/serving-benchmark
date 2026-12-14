PY ?= python3

train:            ## download MNIST, train the MLP (about 12 s on one vCPU), save weights
	$(PY) -m src.train
	$(PY) -m src.export_onnx

serve-numpy:      ## plain Python server, numpy runtime
	$(PY) -m servers.stdlib_server --runtime numpy --port 8001

serve-onnx:       ## plain Python server, ONNX Runtime
	$(PY) -m servers.stdlib_server --runtime onnx --port 8002

serve-flask-numpy: ## Flask behind gunicorn, numpy runtime
	RUNTIME=numpy gunicorn -w 1 -k gthread --threads 32 -b 127.0.0.1:8003 servers.flask_app:app

serve-flask-onnx: ## Flask behind gunicorn, ONNX Runtime
	RUNTIME=onnx gunicorn -w 1 -k gthread --threads 32 -b 127.0.0.1:8004 servers.flask_app:app

bench:            ## run every configuration, then rebuild the charts
	$(PY) -m bench.run_bench
	$(PY) -m bench.plot

microbench:
	$(PY) -m bench.microbench

.PHONY: train serve-numpy serve-onnx serve-flask-numpy serve-flask-onnx bench microbench
