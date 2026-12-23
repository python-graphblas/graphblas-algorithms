.PHONY: all help docs docs-serve docs-test docs-branch docs-extra clean

# Import the package from this checkout, also in a git worktree when another one is installed.
export PYTHONPATH := $(CURDIR)$(if $(PYTHONPATH),:$(PYTHONPATH))

# What NetworkX is told about the backend
all:
	python _nx_graphblas/__init__.py

help:
	@echo "make             regenerate _nx_graphblas/__init__.py, after adding a function"
	@echo "make docs        build the documentation site"
	@echo "make docs-serve  show it, and build it again when a page changes"
	@echo "make docs-test   run its examples"
	@echo "make clean       remove caches and build output"
	@echo "How to run the tests and the linters is in AGENTS.md."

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
	rm -rf build/ dist/ site/ ./*.egg-info .pytest_cache/
