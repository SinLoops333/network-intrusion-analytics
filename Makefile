.PHONY: setup sample cicids dashboard test docker-sample docker-dash clean-artifacts

PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip

setup:
	python3 -m venv .venv
	$(PIP) install -U pip
	$(PIP) install -r requirements.txt

sample:
	$(PYTHON) -m src.pipeline --mode sample --max-rows 50000

cicids:
	$(PYTHON) -m src.pipeline --mode cicids --max-rows 200000

dashboard-sample:
	DASH_PREFIX=sample $(PYTHON) -m dashboard.app

dashboard:
	DASH_PREFIX=cicids $(PYTHON) -m dashboard.app

test:
	$(PYTHON) -m pytest -q

docker-sample:
	docker compose run --rm pipeline

docker-dash:
	docker compose up dashboard

clean-artifacts:
	rm -f assets/models/*.joblib
	rm -f data/processed/cicids_*.parquet
