---
title: Install with conda or pip
description: How to install graphblas-algorithms with conda or pip, what it needs, and how to check that NetworkX finds it.
---

# Install

These pages describe the next release. The latest one, 2023.10.0, is much older (see [What is new](changes.md)) and
cannot run most of the examples. Until the next one, install from GitHub. The examples also use pandas and NetworkX:

=== "pip"

    ```bash
    pip install git+https://github.com/python-graphblas/graphblas-algorithms
    pip install pandas networkx
    ```

=== "conda"

    ```bash
    conda install -c conda-forge python-graphblas scipy pandas networkx
    pip install git+https://github.com/python-graphblas/graphblas-algorithms
    ```

Once the next release is out:

=== "conda"

    ```bash
    conda install -c conda-forge graphblas-algorithms
    ```

=== "pip"

    ```bash
    pip install graphblas-algorithms
    ```

You need Python 3.11 or newer. NetworkX is optional: the library does not import it. To use this
package as a NetworkX backend, install NetworkX 3.6 or newer. There is nothing to register;
NetworkX finds the backend by itself:

```pycon
>>> import networkx as nx
>>> "graphblas" in nx.config.backends
True
```

pip or conda? Either will do. With the packages from conda, SuiteSparse:GraphBLAS can compile kernels for your data
types as it runs, which makes a few functions faster, such as PageRank. The wheels on PyPI are built without that. See
[Performance](performance.md#the-jit).
