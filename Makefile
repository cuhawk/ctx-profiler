PYTHON ?= python

.PHONY: install test bench demo clean

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest -v

bench:
	$(PYTHON) -m ctx_profiler bench

demo:
	$(PYTHON) -m ctx_profiler analyze fixtures/
	$(PYTHON) -m ctx_profiler simulate fixtures/ --model claude-sonnet-4

clean:
	rm -rf build dist *.egg-info src/*.egg-info .pytest_cache
