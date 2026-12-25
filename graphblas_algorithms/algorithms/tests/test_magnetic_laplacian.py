import numpy as np
import pytest
from graphblas import Matrix, Vector, dtypes

import graphblas_algorithms as ga


def definition(A, q, normalized):
    """The magnetic Laplacian as it is defined, for a dense adjacency matrix."""
    n = len(A)
    A = A * (1 - np.eye(n))
    W = (A + A.T) / 2
    edge = (A != 0).astype(int)
    H = W * np.exp(2j * np.pi * q * (edge - edge.T))
    d = np.abs(W).sum(axis=1)
    if not normalized:
        return np.diag(d) - H
    s = np.where(d != 0, 1 / np.sqrt(np.where(d != 0, d, 1)), 0)
    return np.eye(n) - s[:, None] * H * s


def random_weights(n=30, seed=0):
    """Signed weights, with mutual edges and self-loops; the last node has no edge."""
    rng = np.random.default_rng(seed)
    A = rng.integers(-3, 9, (n, n)) * (rng.random((n, n)) < 0.15)
    A[-1] = A[:, -1] = 0
    return A


def dense(M):
    return M.to_dense(fill_value=0, dtype=dtypes.FC64)


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("q", [0, 0.1, 0.25, 0.5])
def test_definition(q, normalized):
    A = random_weights()
    u, v = A.nonzero()
    M = Matrix.from_coo(u, v, A[u, v], nrows=len(A), ncols=len(A))
    got = ga.magnetic_laplacian_matrix(M, q=q, normalized=normalized)
    assert got.dtype == dtypes.FC64
    np.testing.assert_allclose(dense(got), definition(A.astype(float), q, normalized), atol=1e-12)
    unweighted = ga.magnetic_laplacian_matrix(M, q=q, normalized=normalized, weighted=False)
    np.testing.assert_allclose(
        dense(unweighted), definition((A != 0).astype(float), q, normalized), atol=1e-12
    )


def test_nodes_and_labels():
    G = ga.DiGraph.from_edges(["a", "b", "c"], ["b", "c", "a"], [2, 4, 6])
    A = np.array([[0, 2, 0], [0, 0, 4], [6, 0, 0]], float)
    for nodes, rows in [(["c", "a"], [2, 0]), (Vector.from_coo([0, 2], True, size=3), [0, 2])]:
        got = ga.magnetic_laplacian_matrix(G, nodes)
        np.testing.assert_allclose(dense(got), definition(A[np.ix_(rows, rows)], 0.25, False))
    with pytest.raises(KeyError):
        ga.magnetic_laplacian_matrix(G, ["a", "z"])


def test_errors():
    with pytest.raises(TypeError, match="Expected a directed graph"):
        ga.magnetic_laplacian_matrix(ga.Graph.from_edges([0], [1]))
    G = ga.DiGraph.from_edges([0], [1])
    for q in [-0.1, 0.6, float("nan")]:
        with pytest.raises(ValueError, match="Parameter q"):
            ga.magnetic_laplacian_matrix(G, q=q)


@pytest.mark.parametrize("normalized", [False, True])
def test_spectrum(normalized):
    A = random_weights()
    u, v = A.nonzero()
    M = Matrix.from_coo(u, v, A[u, v], nrows=len(A), ncols=len(A))
    for weighted, values in [(True, A), (False, A != 0)]:
        got = ga.magnetic_spectrum(M, q=0.1, normalized=normalized, weighted=weighted)
        want = np.linalg.eigvalsh(definition(values.astype(float), 0.1, normalized))
        assert got.dtype == np.float64
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-10)
