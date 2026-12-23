from importlib import import_module

import numpy as np
import pytest
from graphblas import Matrix, Vector

import graphblas_algorithms as ga

# `algorithms.lowest_common_ancestors` is the function
module = import_module("graphblas_algorithms.algorithms.lowest_common_ancestors")


def random_edges(rng, n, kind):
    """Each edge leads to a node that is later in a random order; at most one does in a "forest"."""
    order = rng.permutation(n)
    n_in = rng.integers(0, 2 if kind == "forest" else 4, n)
    head = np.repeat(np.arange(1, n), n_in[1:])
    tail = (rng.random(len(head)) * head).astype(int)
    return order[tail], order[head]


def lowest(source, target, n):
    """`rv[u, v]` is the set of lowest common ancestors of `u` and `v`, by the definition."""
    leads_to = np.eye(n, dtype=bool)
    for _ in range(n):
        leads_to[source] |= leads_to[target]
        np.logical_or.at(leads_to, source, leads_to[target])
    rv = {}
    for u in range(n):
        for v in range(n):
            common = np.flatnonzero(leads_to[:, u] & leads_to[:, v])
            rv[u, v] = {x for x in common if leads_to[x, common].sum() == 1}
    return rv


def check(want, pairs, found):
    for pair, x in zip(pairs, found, strict=True):
        assert x in want[pair] if want[pair] else x == -1


@pytest.mark.parametrize("kind", ["forest", "dag"])
def test_against_the_definition(kind, monkeypatch):
    monkeypatch.setattr(module, "_BATCH", 40)  # a few rows at a time
    rng = np.random.default_rng(1)
    for n in [1, 2, 3, *rng.integers(4, 16, 25)]:
        source, target = random_edges(rng, n, kind)
        names = [f"n{i}" for i in range(n)]
        G = ga.DiGraph.from_coo(source, target, id_to_key=names)
        want = lowest(source, target, n)

        result = ga.lowest_common_ancestors(G)
        assert (result.shape, result.dtype) == ((n, n), "INT64")
        check(want, want, result.to_dense(-1).ravel())
        u, v = rng.integers(0, n, (2, 30))
        result = ga.lowest_common_ancestors(G, [names[i] for i in u], [names[i] for i in v])
        assert (result.size, result.dtype) == (30, "INT64")
        check(want, zip(u, v, strict=True), result.to_dense(-1))
        for pair in zip(u, v, strict=True):
            found = ga.lowest_common_ancestor(G, *(names[i] for i in pair))
            check(want, [pair], [-1 if found is None else names.index(found)])
        for args in [("n0", names), (names, "n0")]:
            check(
                want, [(0, i) for i in range(n)], ga.lowest_common_ancestors(G, *args).to_dense(-1)
            )


def test_the_pairs_of_a_long_path():
    n = 100_000  # it has 5,000,050,000 pairs of a node and an ancestor
    G = ga.DiGraph.from_coo(np.arange(n - 1), np.arange(1, n))
    u, v = np.random.default_rng(1).integers(0, n, (2, 1000))
    assert (ga.lowest_common_ancestors(G, u, v).to_dense() == np.minimum(u, v)).all()


def test_all_pairs_of_a_forest_are_found_along_the_trees(monkeypatch):
    monkeypatch.setattr(module, "_InDag", None)  # which takes minutes for a long path
    n = 1000
    path = ga.DiGraph.from_coo(np.arange(n - 1), np.arange(1, n))
    ids = np.arange(n)
    assert (ga.lowest_common_ancestors(path).to_dense() == np.minimum.outer(ids, ids)).all()
    pieces = ga.DiGraph.from_coo([4, 4, 0], [2, 3, 5], n=6)  # {2, 3, 4}, {0, 5} and {1}
    assert ga.lowest_common_ancestors(pieces).to_dense(-1).tolist() == [
        [0, -1, -1, -1, -1, 0],
        [-1, 1, -1, -1, -1, -1],
        [-1, -1, 2, 4, 4, -1],
        [-1, -1, 4, 3, 4, -1],
        [-1, -1, 4, 4, 4, -1],
        [0, -1, -1, -1, -1, 5],
    ]


def test_nothing_to_find():
    G = ga.DiGraph(Matrix(bool, 0, 0))
    assert ga.lowest_common_ancestors(G).shape == (0, 0)
    assert ga.lowest_common_ancestors(G, [], []).size == 0
    G = ga.DiGraph.from_coo([0, 0, 1], [1, 2, 2])
    assert ga.lowest_common_ancestors(G, [], []).size == 0


@pytest.mark.parametrize(
    "edges", [([0, 1], [1, 0]), ([0, 1], [1, 1]), ([0, 1, 2, 0], [1, 2, 1, 2])]
)
def test_a_cycle_raises(edges):
    G = ga.DiGraph.from_coo(*edges)
    for args in [(), ([0], [1])]:
        with pytest.raises(ga.exceptions.Unbounded, match="has a cycle"):
            ga.lowest_common_ancestors(G, *args)


def test_arguments():
    G = ga.DiGraph.from_coo([0, 0], [1, 2])
    with pytest.raises(TypeError, match="Give both"):
        ga.lowest_common_ancestors(G, [1])
    with pytest.raises(TypeError, match="read as pairs"):
        ga.lowest_common_ancestors(G, {1}, [2])
    with pytest.raises(TypeError, match="read as pairs"):
        ga.lowest_common_ancestors(G, [1], Vector.from_coo([2], True, size=3))
    with pytest.raises(KeyError):
        ga.lowest_common_ancestors(G, [1], [7])
    with pytest.raises(TypeError, match="directed graph"):
        ga.lowest_common_ancestors(ga.Graph.from_coo([0], [1]), [0], [1])
