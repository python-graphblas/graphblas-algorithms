import numpy as np
import pytest

import graphblas_algorithms as ga


@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
def test_the_definition(cls):
    rng = np.random.default_rng(1)
    names = [3, "a", (1, 2), 2.5, "b", frozenset([1]), "alone"]
    for density in [0, 0.1, 0.3, 1]:
        adjacent = np.triu(rng.random((7, 7)) < density)  # with self-loops
        if cls is ga.DiGraph:
            adjacent |= rng.random((7, 7)) < density
        adjacent[6] = adjacent[:, 6] = False
        edges = [(names[i], names[j]) for i, j in np.argwhere(adjacent)]
        G = cls.from_coo(
            *np.nonzero(adjacent), rng.choice([-2.0, 0.0, np.nan], adjacent.sum()), n=7
        )
        L = ga.line_graph(G._relabeled(names))
        assert type(L) is cls
        assert list(L) == edges
        assert L._weight is None
        assert L.matrix.dtype == "INT64"
        if cls is ga.DiGraph:
            expected = {(e, f) for e in edges for f in edges if e[1] == f[0]}
        else:
            expected = {(e, f) for e in edges for f in edges if e != f and set(e) & set(f)}
        found = zip(
            *(L.keys_by_id()[ids] for ids in L.matrix.to_coo(values=False)[:2]), strict=True
        )
        assert set(found) == expected
        assert L.matrix.nvals == len(expected)


def test_a_hub_is_refused_before_memory_is_taken():
    ends = np.arange(1, 1_000_001)
    G = ga.Graph.from_coo(np.zeros_like(ends), ends)
    with pytest.raises(MemoryError, match="line_graph would have 1000000 nodes"):
        ga.line_graph(G)
    outward = ga.DiGraph.from_coo(np.zeros_like(ends), ends)  # no two make a path
    assert ga.line_graph(outward).number_of_edges() == 0
