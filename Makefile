.PHONY: train eval test run docker

train:
	.venv/bin/python -m backend.train

eval:
	.venv/bin/python -m backend.evaluate

test:
	.venv/bin/pytest -v

run:
	./run.sh

docker:
	docker compose up --build
