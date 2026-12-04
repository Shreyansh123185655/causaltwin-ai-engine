.PHONY: train bench test run docker

train:
	.venv/bin/python -m backend.train

bench:
	.venv/bin/python -m backend.benchmark_suite

test:
	.venv/bin/pytest -v

run:
	./run.sh

docker:
	docker compose up --build
