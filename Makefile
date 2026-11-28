# Convenience targets. On Windows without `make`, run the commands directly
# (see the recipes below) or use `python -m regrag ...`.

PY ?= python

.PHONY: help install install-all test serve docker-build docker-run ask eval ablate compare judge ingest clean

help:
	@echo "install      editable install (core)"
	@echo "install-all  core + dev + local model/embeddings + pdf extras"
	@echo "test         run the test suite"
	@echo "serve        launch the no-code web dashboard (http://127.0.0.1:8000)"
	@echo "docker-build build the dashboard image (tag: regrag)"
	@echo "docker-run   run the dashboard image (http://localhost:8000)"
	@echo "ask Q=\"...\"  answer a question (offline by default)"
	@echo "eval         run the eval suite"
	@echo "ablate       retriever + chunk ablation"
	@echo "compare      compare models (see evals/models.example.json)"
	@echo "judge        validate the LLM judge vs the labelled subset"
	@echo "ingest DIR=  import a folder of docs into data/imported"

install:
	$(PY) -m pip install -e .

install-all:
	$(PY) -m pip install -e '.[dev,local-llm,local-embeddings,pdf]'

test:
	$(PY) -m pytest -q

serve:
	$(PY) -m regrag serve

docker-build:
	docker build -t regrag .

docker-run:
	docker run --rm -p 8000:8000 regrag

ask:
	$(PY) -m regrag ask "$(Q)"

eval:
	$(PY) -m evals.run_evals

ablate:
	$(PY) scripts/ablate_retrieval.py --chunks

compare:
	$(PY) scripts/compare_models.py

judge:
	$(PY) scripts/validate_judge.py

ingest:
	$(PY) -m regrag ingest "$(DIR)"

clean:
	rm -rf index .cache evals/runs **/__pycache__ .pytest_cache
