.PHONY: run local test bench clean

VENV := .venv
PY := $(VENV)/bin/python

# The official one command: build the image and run the full pipeline inside it.
run:
	docker build -t bondengine .
	docker run --rm bondengine

# No-Docker alternative: venv + pinned deps + the same pipeline script.
local:
	test -d $(VENV) || python3 -m venv $(VENV)
	$(PY) -m pip install pip==24.0
	$(PY) -m pip install -r requirements.txt
	PATH="$(CURDIR)/$(VENV)/bin:$$PATH" PYTHONPATH=src bash scripts/run_pipeline.sh

test:
	PYTHONPATH=src $(PY) -m pytest -q

bench:
	PYTHONPATH=src $(PY) benchmarks/bench.py

clean:
	rm -rf $(VENV) out .pytest_cache .hypothesis
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
