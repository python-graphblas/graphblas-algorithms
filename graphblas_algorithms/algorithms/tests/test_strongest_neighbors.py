import math

import numpy as np
import pytest
from graphblas import Matrix

import graphblas_algorithms as ga


def _random(seed, dtype, *, directed):
    """A dense matrix with NaN where there is no edge, and its graph, whose weights often tie."""
    rng = np.random.default_rng(seed)
    n = 9
    values = rng.integers(0 if dtype == np.uint8 else -3, 4, (n, n)).astype(dtype)
    present = rng.random((n, n)) < 0.7
    if not directed:
        values = np.triu(values) + np.triu(values, 1).T
        present = np.triu(present) | np.triu(present).T
    rows, cols = present.nonzero()
    A = Matrix.from_coo(rows, cols, values[rows, cols], nrows=n, ncols=n)
    labels = [f"node {i}" for i in range(n)]
    cls = ga.DiGraph if directed else ga.Graph
    return np.where(present, values.astype(float), math.nan), cls(A, id_to_key=labels)


def _by_definition(dense, k, *, directed):
    kept = set()
    for i, row in enumerate(dense):
        others = [j for j, value in enumerate(row) if j != i and not math.isnan(value)]
        for j in sorted(others, key=lambda j: (-row[j], j))[:k]:
            kept |= {(i, j)} if directed else {(i, j), (j, i)}
    return {(i, j): dense[i, j] for i, j in kept}


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("dtype", [np.uint8, np.int64, np.float32, np.float64])
def test_against_the_definition(dtype, directed):
    for seed in range(8):
        dense, G = _random(seed, dtype, directed=directed)
        for k in [1, 2, 5, 20]:
            H = ga.strongest_neighbors(G, k)
            assert type(H) is type(G)
            assert list(H) == list(G)
            edges = (array.tolist() for array in H.matrix.to_coo())
            got = {(i, j): value for i, j, value in zip(*edges, strict=True)}
            assert got == _by_definition(dense, k, directed=directed)
            assert H.matrix.dtype == G.matrix.dtype


def test_nan_and_inf():
    G = ga.DiGraph.from_coo([0, 0, 0, 0], [1, 2, 3, 4], [math.nan, 1.0, math.inf, -math.inf])
    assert ga.strongest_neighbors(G, 1).matrix[0, :].new().to_dict() == {3: math.inf}
    assert ga.strongest_neighbors(G, 9).matrix[0, :].new().to_dict() == {
        2: 1.0,
        3: math.inf,
        4: -math.inf,
    }


def test_what_it_takes():
    A = Matrix.from_coo([0, 0, 1], [1, 2, 2], [1.0, 2.0, 3.0], nrows=3, ncols=3)
    assert ga.strongest_neighbors(A, 1).is_directed()
    assert sorted(ga.strongest_neighbors(ga.DiGraph(A, weight=None), 1).edges) == [(0, 1), (1, 2)]
    assert len(ga.strongest_neighbors(ga.Graph(), 1)) == 0
    G = ga.DiGraph(A)
    with pytest.raises(ValueError, match="k must be at least 1; got 0"):
        ga.strongest_neighbors(G, 0)
    with pytest.raises(TypeError, match="integer"):
        ga.strongest_neighbors(G, 1.5)
    with pytest.raises(TypeError, match="not complex"):
        ga.strongest_neighbors(Matrix.from_coo([0], [1], [1j], nrows=2, ncols=2), 1)
