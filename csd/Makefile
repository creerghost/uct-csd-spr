ARGS ?=

.PHONY: install run lint clean fclean

install:
	uv sync

run:
	uv run python -m src $(ARGS)

lint:
	uv run flake8 .
	uv run mypy .

clean:
	find . -type d \( -name __pycache__ -o -name .mypy_cache \) \
		-not -path "./.venv/*" -prune -exec rm -rf {} +
	rm -rf build

fclean: clean
	rm -rf .venv
