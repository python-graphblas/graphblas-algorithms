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

The examples on these pages also use pandas and NetworkX. If you used 2023.10.0, read
[What can break your code](changes.md#what-can-break-your-code) before you upgrade.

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
