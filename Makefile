.PHONY: install install-ml backend frontend dataset train-mlp train-cnn test
PY=.venv/bin/python
PIP=.venv/bin/pip

install:
	python3 -m venv .venv
	$(PIP) install -r backend/requirements-dev.txt

install-ml:
	$(PIP) install -r ml/requirements.txt

backend:
	$(PY) -m uvicorn backend.app.main:app --reload --port 8000

frontend:
	cd frontend && npm run dev

dataset:
	$(PY) -m ml.generate_dataset --per-class 120 --seed 401

train-mlp:
	$(PY) -m ml.train --model mlp --epochs 15

train-cnn:
	$(PY) -m ml.train --model 1d_cnn --epochs 15

test:
	$(PY) -m pytest -q
