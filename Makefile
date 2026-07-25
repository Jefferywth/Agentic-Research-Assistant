.PHONY: install test backend frontend eval format

install:
	pip install -r requirements.txt

test:
	pytest -q

backend:
	uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

frontend:
	streamlit run frontend/streamlit_app.py

eval:
	python -m backend.evaluation.run_eval --eval-file data/sample_eval_set.json --top-k 5

format:
	python -m ruff check . --fix || true
