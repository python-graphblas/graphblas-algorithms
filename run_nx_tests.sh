#!/bin/bash
# `python -m` puts this checkout first on the path; `pytest` alone tests the installed one.
NETWORKX_TEST_BACKEND=graphblas \
NETWORKX_FALLBACK_TO_NX=True \
    python -m pytest --pyargs networkx "$@"
