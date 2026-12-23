---
title: Install with conda or pip
description: How to install graphblas-algorithms with conda or pip, what it needs, and how to check that NetworkX finds it.
---

# Install

=== "conda"

    ```bash
    conda install -c conda-forge graphblas-algorithms
    ```

=== "pip"

    ```bash
    pip install graphblas-algorithms
    ```

Prefer conda if you want speed: SuiteSparse:GraphBLAS can compile kernels for your data types as
it runs, and the wheels on PyPI are built without that. See [Performance](performance.md#the-jit).

!!! warning "These pages describe the next release"

    The latest release is 2023.10.0, which is much older than what you read here: see
    [What is new](changes.md). Until the next one, install from GitHub:

    ```bash
    pip install git+https://github.com/python-graphblas/graphblas-algorithms
    ```

You need Python 3.11 or newer. NetworkX is optional: the library does not import it. To use this
package as a NetworkX backend, install NetworkX 3.6 or newer. There is nothing to register;
NetworkX finds the backend by itself:

```pycon
>>> import networkx as nx
>>> "graphblas" in nx.config.backends
True
```
