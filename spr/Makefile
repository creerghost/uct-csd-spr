ARGS ?=

.PHONY: install run report lint clean fclean

install:
	uv sync

run:
	uv run python -m src $(ARGS)

report: run
	cd report && for pass in 1 2; do \
		pdflatex -interaction=nonstopmode -halt-on-error report.tex \
		> /dev/null || { tail -20 report.log; exit 1; }; done

lint:
	uv run flake8 .
	uv run mypy .

clean:
	find . -type d \( -name __pycache__ -o -name .mypy_cache \) \
		-not -path "./.venv/*" -prune -exec rm -rf {} +
	rm -rf build report/*.aux report/*.log report/*.out

fclean: clean
	rm -rf .venv
