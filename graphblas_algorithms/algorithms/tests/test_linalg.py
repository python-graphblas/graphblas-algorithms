import numpy as np
import pytest
from graphblas import Matrix, Vector, binary, dtypes

import graphblas_algorithms as ga
from graphblas_algorithms import linalg
from graphblas_algorithms.linalg import (
    adjacency_matrix,
    bethe_hessian_matrix,
    directed_modularity_matrix,
    laplacian_matrix,
    modularity_matrix,
    normalized_laplacian_matrix,
)

UNDIRECTED = [bethe_hessian_matrix]
EITHER = [
    adjacency_matrix,
    laplacian_matrix,
    normalized_laplacian_matrix,
    modularity_matrix,
    directed_modularity_matrix,
]
NAMES = pytest.mark.parametrize("func", [*EITHER, *UNDIRECTED])


def _graph(cls, dtype=float, n=12, seed=0):
    rng = np.random.default_rng(seed)
    source, target = rng.integers(0, n - 1, (2, 25))  # with self-loops, and a node without edges
    values = rng.integers(2, 9, 25).astype(dtype)
    G = cls.from_coo(source, target, values, n=n, dup_op=binary.first)
    return cls(G.matrix, id_to_key=[f"n{i}" for i in range(n)])


def _expected(func, A):
    """The definitions in NumPy."""
    d = A.sum(axis=1)
    if func is adjacency_matrix:
        return A
    L = np.diag(d) - A
    if func is laplacian_matrix:
        return L
    if func is normalized_laplacian_matrix:
        root = np.array([x**-0.5 if x else 0 for x in d])
        return root[:, None] * L * root
    if func is bethe_hessian_matrix:
        return (2.5**2 - 1) * np.eye(len(A)) - 2.5 * A + np.diag(d)
    return A - np.outer(d, A.sum(axis=0)) / d.sum()


@NAMES
@pytest.mark.parametrize("weighted", [True, False, None])
@pytest.mark.parametrize("nodes", [None, ["n7", "n2", "n11", "n4", "n0", "n5"]])
@pytest.mark.parametrize("dtype", [float, int, np.uint8])
def test_the_matrices_of_a_graph(func, weighted, nodes, dtype):
    kwargs = {"r": 2.5} if func is bethe_hessian_matrix else {}
    if weighted is not None:
        kwargs["weighted"] = weighted
    for cls in [ga.Graph] if func in UNDIRECTED else [ga.Graph, ga.DiGraph]:
        G = _graph(cls, dtype)
        A = G.matrix.to_dense(0).astype(float)
        if weighted is False:
            A = (A != 0).astype(float)
        ids = slice(None) if nodes is None else [int(node[1:]) for node in nodes]
        expected = _expected(func, A[ids][:, ids])
        assert func(G, nodes, **kwargs).to_dense(0) == pytest.approx(expected)


def test_the_type_of_the_values():
    for dtype in [float, np.uint8]:
        G = _graph(ga.Graph, dtype)
        assert adjacency_matrix(G).dtype == dtype
        assert adjacency_matrix(G, dtype="FP32").dtype == dtypes.FP32
        assert laplacian_matrix(G).dtype == (float if dtype is float else int)
        for func in [adjacency_matrix, laplacian_matrix]:
            assert func(G, weighted=False).dtype == int
    assert adjacency_matrix(G, weighted=False, dtype=bool).dtype == bool


@pytest.mark.parametrize("dtype", [bool, float])
def test_a_graph_without_weights_counts_edges(dtype):
    A = Matrix.from_coo([0, 1, 1, 2], [1, 0, 2, 1], [0, 0, 5, 5], dtype=dtype)
    G = ga.Graph(A, weight=None)
    got = adjacency_matrix(G)
    assert got.dtype == int
    assert got.to_dense(0).tolist() == [[0, 1, 0], [1, 0, 1], [0, 1, 0]]
    assert laplacian_matrix(G).to_dense(0).tolist() == [[1, -1, 0], [-1, 2, -1], [0, -1, 1]]


@NAMES
def test_a_plain_matrix_and_the_direction_of_edges(func):
    G = _graph(ga.DiGraph)
    kwargs = {"r": 2} if func is bethe_hessian_matrix else {}
    if func in EITHER:
        for A in [G.matrix, G.matrix.dup(int)]:
            assert func(A).isequal(func(ga.DiGraph(A)))
        assert func(G.matrix.T).isequal(func(ga.DiGraph(G.matrix.T.new())))
        return
    for directed in [G, G.matrix, G.matrix.T]:
        with pytest.raises(TypeError, match="undirected"):
            func(directed, **kwargs)
    assert func(G.to_undirected(), **kwargs).nvals > 0


@NAMES
@pytest.mark.parametrize("n", [0, 3])
def test_no_edges(func, n):
    G = ga.Graph.from_coo([], [], n=n)
    if func is bethe_hessian_matrix:
        assert func(G, r=3).to_dense(0).tolist() == (8 * np.eye(n)).tolist()
        with pytest.raises(ga.exceptions.EmptyGraphError):
            func(G)
    else:
        assert func(G).shape == (n, n)
        assert func(G).nvals == 0


@NAMES
def test_complex_weights_stay_complex(func):
    if func is normalized_laplacian_matrix:
        pytest.skip("the root of a complex number is one of two")
    A = np.array([[0, 1 + 1j, 0], [1 + 1j, 0, 2], [0, 2, 0]])
    kwargs = {"r": 2.5} if func is bethe_hessian_matrix else {}
    got = func(ga.Graph(Matrix.from_dense(A, missing_value=0)), **kwargs).to_dense(0)
    assert np.allclose(got, _expected(func, A))


@pytest.mark.parametrize("func", [modularity_matrix, directed_modularity_matrix])
def test_weights_that_add_up_to_zero(func):
    G = ga.Graph.from_coo([0, 1], [1, 2], [1.0, -1.0], n=4)
    A = G.matrix.to_dense(0)
    with np.errstate(all="ignore"):
        expected = _expected(func, A)
    np.testing.assert_array_equal(func.unchecked(G).to_dense(0), expected)


def test_the_default_r_is_of_the_whole_graph_and_counts_edges():
    G = ga.Graph.from_coo([0, 0, 0, 3], [1, 2, 3, 3], [5.0, 7.0, 1.0, 2.0])
    degrees = np.array([3, 1, 1, 3])  # a self-loop has two ends
    r = (degrees**2).sum() / degrees.sum() - 1
    for nodes in [None, [0, 1]]:
        expected = bethe_hessian_matrix(G, nodes, r=r).to_dense(0)
        assert bethe_hessian_matrix(G, nodes).to_dense(0) == pytest.approx(expected)
    small = bethe_hessian_matrix(G, r=np.uint8(20))  # its negative and its square do not fit
    assert small.isequal(bethe_hessian_matrix(G, r=20.0))


def test_spectra():
    G = _graph(ga.Graph)
    for weighted in [True, False]:
        for spectrum, matrix in [
            (linalg.adjacency_spectrum, adjacency_matrix),
            (linalg.laplacian_spectrum, laplacian_matrix),
            (linalg.normalized_laplacian_spectrum, normalized_laplacian_matrix),
            (linalg.modularity_spectrum, modularity_matrix),
            (linalg.bethe_hessian_spectrum, bethe_hessian_matrix),
        ]:
            expected = np.linalg.eigvalsh(matrix(G, weighted=weighted).to_dense(0))
            got = spectrum(G, weighted=weighted)
            assert np.sort(got.real) == pytest.approx(expected, abs=1e-8)
    no_edges = ga.Graph.from_coo([], [], n=3)
    assert linalg.modularity_spectrum(no_edges).tolist() == [0, 0, 0]


def test_a_spectrum_reads_both_halves_of_a_matrix():
    """A graph takes a matrix of 32 bits whose halves differ a little more than by rounding."""
    A = np.array([[0, 1, 2], [1, 0, 3], [2, 3, 0]], np.float32)
    A[np.triu_indices(3, 1)] *= np.float32(1 + 4e-6)
    for cls in [ga.Graph, ga.DiGraph]:
        got = linalg.adjacency_spectrum(cls(Matrix.from_dense(A, missing_value=0)))
        assert got.dtype == complex
        expected = np.linalg.eigvals(A.astype(float))
        assert np.sort(got.real) == pytest.approx(np.sort(expected.real), rel=1e-12)


def test_google_matrix():
    G = _graph(ga.DiGraph)
    nodes = ["n7", "n2", "n4", "n0"]
    ids = [7, 2, 4, 0]
    A = G.matrix.to_dense(0)[ids][:, ids]
    sums = A.sum(axis=1, keepdims=True)
    A = np.where(sums > 0, A / np.where(sums > 0, sums, 1), 1 / 4)
    expected = 0.7 * A + 0.3 / 4
    assert ga.google_matrix(G, nodes, alpha=0.7).to_dense(0) == pytest.approx(expected)
    assert ga.google_matrix(G.matrix).isclose(ga.google_matrix(G))
    start = np.arange(12) + 1.0  # one for each node of the graph, not of `nodes`
    share = start[ids] / start[ids].sum()
    A = G.matrix.to_dense(0)[ids][:, ids]
    expected = 0.7 * np.where(sums > 0, A / np.where(sums > 0, sums, 1), share) + 0.3 * share
    got = ga.google_matrix(G, nodes, alpha=0.7, personalization=Vector.from_dense(start))
    assert got.to_dense(0) == pytest.approx(expected)
    with pytest.raises(TypeError, match="not complex"):
        ga.google_matrix(G.matrix.dup(complex))


def test_complex_weights_do_not_become_real():
    G = ga.Graph.from_coo([0, 1, 2], [1, 2, 0], [1 + 2j, 3, 1])
    for dtype in [float, int, bool]:
        with pytest.raises(TypeError, match="not complex"):
            adjacency_matrix(G, dtype=dtype)
        assert adjacency_matrix(G, weighted=False, dtype=dtype).nvals == 6
    got = adjacency_matrix(G, dtype="FC32")
    assert got.dtype == dtypes.FC32
    assert got.get(1, 0) == 1 + 2j
    with pytest.raises(TypeError, match="not complex"):
        ga.number_of_spanning_trees(G, weighted=True)
    assert ga.number_of_spanning_trees(G) == pytest.approx(3)
