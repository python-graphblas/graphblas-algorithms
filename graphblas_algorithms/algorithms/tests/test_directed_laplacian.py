import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, Vector

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms import _chunks
from graphblas_algorithms.linalg import laplacianmatrix


def definition(P, normalized):
    """From the matrix of the chances of the walk, which can reach every node from every node."""
    n = len(P)
    equations = np.vstack([P.T - np.eye(n), np.ones(n)])
    visits = np.linalg.lstsq(equations, np.r_[np.zeros(n), 1], rcond=None)[0]
    flow = visits[:, None] * P
    L = np.diag(visits) - (flow + flow.T) / 2
    return L / np.sqrt(np.outer(visits, visits)) if normalized else L


def chances(A, walk_type, alpha=0.95):
    n = len(A)
    sums = A.sum(axis=1, keepdims=True)
    P = np.divide(A, sums, out=np.full((n, n), 1 / n), where=sums > 0)
    if walk_type == "lazy":
        return (P + np.eye(n)) / 2
    return P if walk_type == "random" else alpha * P + (1 - alpha) / n


def _random(n, density, seed):
    """With self-loops, and edges of weight 0, which are as no edges."""
    rng = np.random.default_rng(seed)
    A = rng.choice([0.5, 1, 2, 3.3], (n, n)) * (rng.random((n, n)) < density)
    keep = (A > 0) | (rng.random((n, n)) < 0.05)
    u, v = keep.nonzero()
    return A, ga.DiGraph.from_coo(u, v, A[u, v], n=n)


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("density", [0.25, 0.5])
def test_definition(density, normalized):
    refused = 0
    for seed in range(15):
        A, G = _random(12, density, seed)
        nodes = np.random.default_rng(seed).permutation(12)[:9]
        for weighted in [True, False]:
            for rows in [None, nodes]:
                options = {"normalized": normalized, "weighted": weighted}
                B = G.matrix.to_dense(-1) if not weighted else None
                B = A if weighted else (B >= 0).astype(float)
                B = B if rows is None else B[np.ix_(rows, rows)]
                for walk_type in ["random", "lazy", "pagerank"]:
                    options["walk_type"] = walk_type
                    if walk_type != "pagerank" and not nx.is_strongly_connected(nx.DiGraph(B)):
                        refused += 1
                        with pytest.raises(ga.exceptions.GraphBlasAlgorithmException):
                            ga.directed_laplacian_matrix(G, rows, **options)
                        continue
                    result = ga.directed_laplacian_matrix(G, rows, **options).to_dense(0)
                    assert (result == result.T).all()
                    expected = definition(chances(B, walk_type), normalized)
                    np.testing.assert_allclose(result, expected, atol=1e-12)
    assert 0 < refused < 120


@pytest.mark.parametrize("most", [4000, 0])
def test_every_step_has_the_same_chance(most, monkeypatch):
    """GraphBLAS gives equal values in an array that cannot be written to."""
    monkeypatch.setattr(laplacianmatrix, "_AFFORDABLE", most)
    G = ga.DiGraph(Matrix.from_scalar(1, 5, 5))
    result = ga.directed_laplacian_matrix(G).to_dense(0)
    np.testing.assert_allclose(result, np.eye(5) - 1 / 5, atol=1e-15)


def test_which_walk_is_taken():
    ring = ga.DiGraph.from_coo([0, 1, 2], [1, 2, 0])
    with_loop = ga.DiGraph.from_coo([0, 1, 2, 0], [1, 2, 0, 0])
    path = ga.DiGraph.from_coo([0, 1], [1, 2])
    for G, walk_type in [(ring, "lazy"), (with_loop, "random"), (path, "pagerank")]:
        expected = ga.directed_laplacian_matrix(G, walk_type=walk_type)
        assert ga.directed_laplacian_matrix(G).isequal(expected)
        for other in {"lazy", "random"} - {walk_type}:
            if G is not path:
                assert not ga.directed_laplacian_matrix(G, walk_type=other).isclose(expected)


def test_an_edge_of_weight_0_does_not_connect():
    G = ga.DiGraph.from_coo([0, 0, 1], [0, 1, 0], [2, 0, 2])
    H = ga.DiGraph.from_coo([0, 1], [0, 0], [2, 2], n=2)
    assert ga.directed_laplacian_matrix(G).isequal(ga.directed_laplacian_matrix(H))
    with pytest.raises(ga.exceptions.GraphBlasAlgorithmException, match="strongly connected"):
        ga.directed_laplacian_matrix(G, walk_type="lazy")
    # As edges without weights, they do
    result = ga.directed_laplacian_matrix(G, weighted=False)
    assert result.isequal(ga.directed_laplacian_matrix(G, weighted=False, walk_type="random"))


def test_nodes_that_are_visited_rarely():
    """Half of the walks start again at each node, so each is visited half as often as the last."""
    n = 60
    G = ga.DiGraph.from_coo([*range(n - 1), *range(n)], [*range(1, n), *[0] * n])
    L = ga.directed_laplacian_matrix(G).to_dense(0)
    np.testing.assert_allclose(L.diagonal(1)[1:-1], -np.sqrt(1 / 8), rtol=1e-12)
    G = ga.DiGraph.from_coo([*range(1199), *range(1200)], [*range(1, 1200), *[0] * 1200])
    with pytest.raises(ValueError, match="too rarely for a float"):
        ga.directed_laplacian_matrix(G)


def test_chances_that_are_too_small_for_a_float():
    """The digits of the numbers on the way are lost before a number is 0."""
    for most, fits in [(140, True), (160, False)]:
        weights = 10.0 ** np.array([0, most, 0])  # the ends are visited once in 10**most steps
        G, expected = _there_and_back(4, weights)
        if fits:
            result = ga.directed_laplacian_matrix(G, walk_type="random").to_dense(0)
            np.testing.assert_allclose(result, expected, atol=1e-14)
        else:
            with pytest.raises(ValueError, match="too rarely for a float"):
                ga.directed_laplacian_matrix(G, walk_type="random")


def _there_and_back(n, weights, seed=0):
    """A path with these weights in both directions, its nodes numbered at random.

    A walk is at each node as often as its weights add up to, so its Laplacian is well known.
    """
    order = np.random.default_rng(seed).permutation(n)
    u, v = np.r_[order[:-1], order[1:]], np.r_[order[1:], order[:-1]]
    G = ga.DiGraph.from_coo(u, v, np.r_[weights, weights])
    return G, ga.normalized_laplacian_matrix(ga.Graph(G.matrix)).to_dense(0)


@pytest.mark.parametrize(
    "weights",
    [[1, 1e15], 3.0 ** -np.arange(29), 3.0 ** -np.arange(599)],
    ids=["far apart", "30 nodes", "600 nodes"],
)
def test_the_numbering_does_not_matter(weights):
    for seed in range(5):
        G, expected = _there_and_back(len(weights) + 1, weights, seed)
        result = ga.directed_laplacian_matrix(G, walk_type="random").to_dense(0)
        np.testing.assert_allclose(result, expected, atol=1e-14)


@pytest.mark.parametrize("n", [35, 200])
@pytest.mark.parametrize("step", [1, -1])
def test_a_walk_that_drifts_to_one_end(n, step):
    """Each node leads to the next one, and back to the three before it."""
    P = np.tri(n, k=1) - np.tri(n, k=-4) - np.eye(n)
    P /= P.sum(axis=1, keepdims=True)
    # In the long run, the walk goes as often from the first nodes to the others as it comes back
    visits = np.ones(n)
    for i in reversed(range(n - 1)):
        visits[i] = visits[i + 1 :] @ P[i + 1 :, : i + 1].sum(axis=1) / P[i, i + 1]
    root = np.sqrt(visits)
    flow = root[:, None] * P / root
    expected = np.eye(n) - (flow + flow.T) / 2
    G = ga.DiGraph(Matrix.from_dense(P[::step, ::step], missing_value=0))
    result = ga.directed_laplacian_matrix(G, walk_type="random").to_dense(0)
    np.testing.assert_allclose(result[::step, ::step], expected, atol=1e-14)


@pytest.mark.parametrize("weight", [1e-4, 1e-15, 1e-20])
def test_parts_that_hardly_lead_to_each_other(weight, monkeypatch):
    weights = np.ones(39)
    weights[19] = weight
    G, expected = _there_and_back(40, weights)

    def check(atol):
        result = ga.directed_laplacian_matrix(G, walk_type="random").to_dense(0)
        np.testing.assert_allclose(result, expected, atol=atol)

    check(1e-14)
    monkeypatch.setattr(laplacianmatrix, "_AFFORDABLE", 0)  # as for more nodes
    if weight == 1e-4:
        check(1e-6)
    else:
        with pytest.raises(ValueError, match="hardly lead to each other"):
            check(1e-6)


@pytest.mark.parametrize("weight", [1e-3, 1e-8, 1e-24])
def test_clusters_that_hardly_lead_to_each_other(weight, monkeypatch):
    """The equations for many nodes have an answer that is right, or none."""
    rng = np.random.default_rng(0)
    size, answered = 130, 0
    i = np.arange(4 * size)
    first = i - i % size
    for _ in range(8):
        inside = first + rng.integers(0, size, (3, i.size))
        to = np.r_[inside.ravel(), first + (i + 1) % size, (i[::size] + size) % i.size]
        weights = np.r_[np.ones(4 * i.size), np.full(4, weight)]
        G = ga.DiGraph.from_coo(np.r_[np.tile(i, 4), i[::size]], to, weights, dup_op="max")
        options = {"walk_type": "random", "normalized": False}
        expected = ga.directed_laplacian_matrix(G, **options).to_dense(0)
        with monkeypatch.context() as patch:
            patch.setattr(laplacianmatrix, "_AFFORDABLE", 0)
            try:
                result = ga.directed_laplacian_matrix(G, **options).to_dense(0)
            except ValueError:
                continue
        answered += 1
        np.testing.assert_allclose(result, expected, rtol=1e-3)
    assert answered in {1e-3: [8], 1e-8: range(9), 1e-24: [0]}[weight]


@pytest.mark.parametrize("factor", [-1e34, 1e-9, np.nan, np.inf])
def test_a_check_that_is_wrong_itself(factor, monkeypatch):
    """What rounding does to the second answer may hide what it does to the first."""
    monkeypatch.setattr(laplacianmatrix, "_AFFORDABLE", 0)
    G, expected = _there_and_back(40, np.ones(39))
    result = ga.directed_laplacian_matrix(G, walk_type="random").to_dense(0)
    np.testing.assert_allclose(result, expected, atol=1e-10)
    solve, calls = laplacianmatrix.solve, []

    def solve_badly(A, b):
        x = solve(A, b)
        calls.append(x)
        if len(calls) == 2:
            x[7] *= factor
        return x

    monkeypatch.setattr(laplacianmatrix, "solve", solve_badly)
    with pytest.raises(ValueError, match="hardly lead to each other"):
        ga.directed_laplacian_matrix(G, walk_type="random")
    assert len(calls) == 2


def test_nodes_and_labels():
    G = ga.DiGraph.from_edges(["a", "b", "c", "a"], ["b", "c", "a", "c"], [2, 4, 6, 1])
    A = np.array([[0, 2, 1], [0, 0, 4], [6, 0, 0]], float)
    for nodes, rows in [(["c", "a"], [2, 0]), (Vector.from_coo([0, 2], True, size=3), [0, 2])]:
        result = ga.directed_laplacian_matrix(G, nodes, walk_type="pagerank", alpha=0.5)
        expected = definition(chances(A[np.ix_(rows, rows)], "pagerank", 0.5), True)
        np.testing.assert_allclose(result.to_dense(0), expected, atol=1e-12)
    with pytest.raises(KeyError):
        ga.directed_laplacian_matrix(G, ["a", "z"])


def test_errors():
    with pytest.raises(TypeError, match="Expected a directed graph"):
        ga.directed_laplacian_matrix(ga.Graph.from_edges([0], [1]))
    G = ga.DiGraph.from_edges([0], [1])
    with pytest.raises(ValueError, match="walk_type must be"):
        ga.directed_laplacian_matrix(G, walk_type="slow")
    for alpha in [0, 1, -0.5, 2, float("nan")]:
        with pytest.raises(ValueError, match="alpha must be"):
            ga.directed_laplacian_matrix(G, alpha=alpha)
    with pytest.raises(ga.exceptions.PointlessConcept):
        ga.directed_laplacian_matrix(ga.DiGraph.from_edges([], []))


def test_a_result_that_does_not_fit(monkeypatch):
    monkeypatch.setattr(_chunks, "_memory", lambda: 52 * 100**2)
    ga.directed_laplacian_matrix(ga.DiGraph.from_coo(range(99), range(1, 100)))
    with pytest.raises(MemoryError, match="A dense matrix of 101 by 101"):
        ga.directed_laplacian_matrix(ga.DiGraph.from_coo(range(100), range(1, 101)))
    ring = ga.DiGraph.from_coo(range(150), [*range(1, 150), 0])
    assert ga.directed_laplacian_matrix(ring).nvals == 450
