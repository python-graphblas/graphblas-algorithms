.PHONY: all help plugin-info check lint test test-nx docs docs-serve docs-test docs-branch docs-extra clean

# Import the package from this checkout, also in a git worktree when another one is installed.
export PYTHONPATH := $(CURDIR)$(if $(PYTHONPATH),:$(PYTHONPATH))

all: plugin-info

help:
	@echo "make          regenerate the plugin info"
	@echo "make check    check that our functions match NetworkX's names and signatures"
	@echo "make test     run this package's tests"
	@echo "make test-nx  run NetworkX's tests through this backend"
	@echo "make lint     run the linters and formatters"
	@echo "make docs     build the documentation site, and make docs-test to run its examples"
	@echo "make clean    remove caches and build output"

plugin-info:
	python _nx_graphblas/__init__.py

check:
	pytest graphblas_algorithms/tests/test_match_nx.py -v

lint:
	pre-commit run --all-files

test:
	pytest --color=yes -v

test-nx:
	./run_nx_tests.sh --color=yes -n auto

# The documentation site. A broken link fails the build.
docs: docs-extra
	zensical build --strict --clean

docs-serve: docs-extra
	zensical serve

docs-extra:
	@python -c "import zensical, mkdocstrings_handlers.python" 2>/dev/null || \
		{ echo 'First run: python -m pip install -e ".[docs]"'; exit 1; }

# Run the examples in README.md, CONTRIBUTING.md and docs/.
docs-test:
	python scripts/check_docs.py

# Commit the built site to the local branch `gh-pages`, which GitHub Pages serves once it is pushed.
docs-branch: docs
	ghp-import --no-jekyll -m "Build the documentation site" site

# Named directories only, never the whole working copy.
clean:
	find _nx_graphblas graphblas_algorithms scripts -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true
	find _nx_graphblas graphblas_algorithms scripts -name '*.pyc' -delete 2>/dev/null || true
	rm -rf build/ dist/ site/ ./*.egg-info .pytest_cache/
