![GraphBLAS Algorithms](https://raw.githubusercontent.com/python-graphblas/graphblas-algorithms/main/docs/_static/img/logo-name-medium.svg)
<br>
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/graphblas-algorithms.svg)](https://anaconda.org/conda-forge/graphblas-algorithms)
[![pypi](https://img.shields.io/pypi/v/graphblas-algorithms.svg)](https://pypi.python.org/pypi/graphblas-algorithms/)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/graphblas-algorithms)](https://pypi.python.org/pypi/graphblas-algorithms/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://github.com/python-graphblas/graphblas-algorithms/blob/main/LICENSE)
<br>
[![Tests](https://github.com/python-graphblas/graphblas-algorithms/workflows/Tests/badge.svg?branch=main)](https://github.com/python-graphblas/graphblas-algorithms/actions)
[![Coverage](https://codecov.io/gh/python-graphblas/graphblas-algorithms/branch/main/graph/badge.svg)](https://codecov.io/gh/python-graphblas/graphblas-algorithms)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.7329185.svg)](https://doi.org/10.5281/zenodo.7329185)
[![Discord](https://img.shields.io/badge/Chat-Discord-blue)](https://discord.com/invite/vur45CbwMz)

Graph algorithms written as sparse linear algebra with
[python-graphblas](https://github.com/python-graphblas/python-graphblas). Use them as a backend for
[NetworkX](https://networkx.org), or as a library of their own.

**[Documentation](https://python-graphblas.github.io/graphblas-algorithms/)**

This page describes the next release. The latest one, 2023.10.0, is much older. Until the next one:

```
pip install git+https://github.com/python-graphblas/graphblas-algorithms
```

And once it is out:

```
conda install -c conda-forge graphblas-algorithms
```

```
pip install graphblas-algorithms
```

The examples below also need pandas and NetworkX, `pip install pandas networkx`.

## From a table to a table

```python
import networkx as nx
import pandas as pd

friends = pd.DataFrame({"source": ["ann", "ann", "bob"], "target": ["bob", "cat", "cat"]})
G = nx.from_pandas_edgelist(friends, backend="graphblas")  # no nx.Graph is made
result = pd.DataFrame({"rank": pd.Series(nx.pagerank(G)), "triangles": pd.Series(nx.triangles(G))})
```

## From NetworkX

```python
import networkx as nx

G = nx.karate_club_graph()
ranks = nx.pagerank(G, backend="graphblas")
```

Or run a whole program with the environment variable `NETWORKX_BACKEND_PRIORITY=graphblas`, and
change no code. See
[Use it with NetworkX](https://python-graphblas.github.io/graphblas-algorithms/networkx/) and the
[list of algorithms](https://python-graphblas.github.io/graphblas-algorithms/algorithms/).

## From arrays of edges

```python
import graphblas_algorithms as ga

source = [0, 0, 1, 2]
target = [1, 2, 2, 0]
G = ga.DiGraph.from_coo(source, target, [1.0, 2.0, 3.0, 4.0])
ranks = ga.pagerank(G)  # a Vector, with a value for each node
```

An adjacency matrix works as well: `ga.DiGraph(A)`.

`G` works in NetworkX calls too, with no NetworkX graph behind it: `nx.pagerank(G)`. See
[Use it as a library](https://python-graphblas.github.io/graphblas-algorithms/library/).

## Get involved

Is an algorithm missing, slow or wrong?
[Open an issue](https://github.com/python-graphblas/graphblas-algorithms/issues), or come and talk on
[Discord](https://discord.com/invite/vur45CbwMz).

Contributions are welcome, from bug reports to new algorithms, and so is the help of coding agents.
[CONTRIBUTING.md](https://github.com/python-graphblas/graphblas-algorithms/blob/main/CONTRIBUTING.md)
says how to set up and what we look for, and
[AGENTS.md](https://github.com/python-graphblas/graphblas-algorithms/blob/main/AGENTS.md) is the short
guide to the code, for agents and people alike.
