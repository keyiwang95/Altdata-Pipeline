.PHONY: install lint test sample live dashboard docker

install:
	pip install -e ".[dev,dashboard,llm,orchestration]"

lint:
	ruff check .
	ruff format --check .
	mypy

test:
	pytest --cov=altdata --cov-report=term-missing

sample:
	ALTDATA_DATA_DIR=data/sample altdata run --source sample

live:
	ALTDATA_DATA_DIR=data/live altdata -v run --source live

dashboard:
	streamlit run dashboard/app.py

docker:
	docker build -t altdata-pipeline .
