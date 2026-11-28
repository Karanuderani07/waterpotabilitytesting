.PHONY: install data train smoke test lint serve docker

install:
	pip install -e ".[dev]"

data:
	python scripts/download_data.py

train:
	python -m potability.train --data data/raw/water_potability.csv

smoke:  ## fast end-to-end run on synthetic data (no download needed)
	python -m potability.train --synthetic --quick --out models --reports reports

test:
	pytest

lint:
	ruff check .

serve:
	uvicorn potability.api:app --reload

docker:
	docker build -t potability-api .
