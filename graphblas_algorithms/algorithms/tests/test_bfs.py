"""bfs and nearest_source against NetworkX's distances."""

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, binary

import graphblas_algorithms as ga

each_class = pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
N = 40


def _random(cls, seed, weights=None):
    """A sparse graph with self-loops and nodes out of reach, and the same graph in NetworkX."""
    rng = np.random.default_rng(seed)
    source, target = rng.integers(0, N, (2, 60))
    values = None if weights is None else rng.choice(weights, 60)
    G = cls.from_coo(source, target, values, n=N, dup_op=None if values is None else binary.min)
    H = nx.DiGraph()
    H.add_nodes_from(range(N))
    rows, cols, vals = G.matrix.to_coo()
    H.add_weighted_edges_from(zip(rows.tolist(), cols.tolist(), vals.tolist(), strict=True))
    return G, H


@each_class
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("depth_limit", [None, 0, 2])
def test_bfs(cls, seed, depth_limit):
    G, H = _random(cls, seed)
    level, parent = ga.bfs(G, 3, depth_limit=depth_limit)
    expected = nx.single_source_shortest_path_length(H, 3, cutoff=depth_limit)
    assert G.vector_to_dict(level) == expected
    before = {
        v: min(u for u in H.pred[v] if expected.get(u) == depth - 1)
        for v, depth in expected.items()
        if v != 3
    }
    assert G.vector_to_dict(parent) == before | {3: 3}


@each_class
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("weights", [None, [2.5], [0.0], [1, 2, 3], [0.0, 0.5, 1.0]])
@pytest.mark.parametrize("sources", [[7], [30, 2, 11, 2]])
def test_nearest_source(cls, seed, weights, sources):
    G, H = _random(cls, seed, weights)
    for weighted in [True, False]:
        distance, source = ga.nearest_source(G, sources, weighted=weighted)
        weight = "weight" if weighted else None
        from_each = {s: nx.single_source_dijkstra_path_length(H, s, weight=weight) for s in sources}
        distance, source = G.vector_to_dict(distance), G.vector_to_dict(source)
        assert distance == {
            v: min(lengths[v] for lengths in from_each.values() if v in lengths)
            for v in H
            if any(v in lengths for lengths in from_each.values())
        }
        assert distance == {v: from_each[s][v] for v, s in source.items()}


@pytest.mark.parametrize("dtype", ["float32", "float64", "uint64", "int8"])
def test_nearest_source_on_long_paths(dtype):
    """Weights whose sums round in FP32, or whose type differs from the lengths'."""
    n = 500
    weights = np.random.default_rng(0).uniform(1, 100, n - 1).astype(dtype)
    if dtype == "uint64":
        weights += 2**53 // 2
    G = ga.Graph.from_coo(range(n - 1), range(1, n), weights)
    distance, source = ga.nearest_source(G, [0, n - 1])
    along = np.append(0, np.cumsum(weights.astype(int if dtype in {"uint64", "int8"} else float)))
    np.testing.assert_allclose(
        distance.to_dense(), np.minimum(along, along[-1] - along), rtol=1e-12
    )
    assert source.nvals == n
    assert set(source.to_dense().tolist()) == {0, n - 1}
    assert (np.diff(source.to_dense()) >= 0).all()


def test_sources_are_nodes_and_answers_are_row_numbers():
    G = ga.Graph.from_coo([0, 1], [1, 2], [1.0, 5.0], id_to_key=["ada", "bo", "cy"])
    level, parent = ga.bfs(G, "cy")
    assert level.to_dense().tolist() == [2, 1, 0]
    assert G.vector_to_nodemap(parent, values_are_keys=True) == {
        "ada": "bo",
        "bo": "cy",
        "cy": "cy",
    }
    distance, source = ga.nearest_source(G, ["cy", "ada"])
    assert distance.to_dense().tolist() == [0, 1, 0]
    assert G.vector_to_nodemap(source, values_are_keys=True)["bo"] == "ada"
    with pytest.raises(KeyError, match="eve"):
        ga.bfs(G, "eve")


def test_a_matrix_and_no_sources():
    A = Matrix.from_coo([0, 1], [1, 2], [1, 2], nrows=4, ncols=4)
    assert ga.bfs(A, 0).level.to_dense(-1).tolist() == [0, 1, 2, -1]
    assert ga.nearest_source(A, [0]).distance.to_dense(-1).tolist() == [0, 1, 3, -1]
    assert ga.nearest_source(A, []).distance.nvals == 0
    assert ga.nearest_source(A, iter([0])).distance.to_dense(-1).tolist() == [0, 1, 3, -1]
    with pytest.raises(TypeError, match="not complex"):
        ga.nearest_source(Matrix.from_coo([0], [0], 1j), [0])


@pytest.mark.parametrize("weights", [[np.inf, np.inf], [np.inf, 1.0]])
def test_an_infinite_weight(weights):
    A = Matrix.from_coo([0, 1], [1, 2], weights, nrows=4, ncols=4)
    distance, source = ga.nearest_source(A, [0])
    assert distance.to_dense(-1).tolist() == [0, np.inf, np.inf, -1]
    assert source.to_dense(-1).tolist() == [0, 0, 0, -1]


def test_from_the_nodes_to_a_source():
    A = Matrix.from_coo([0, 1], [1, 2], [1, 2], nrows=4, ncols=4)
    assert ga.nearest_source(A.T, [2]).distance.to_dense(-1).tolist() == [3, 2, 0, -1]


@pytest.mark.parametrize("seed", range(10))
def test_nearest_source_with_negative_weights(seed):
    """Every cycle adds up to 0."""
    height = np.random.default_rng(seed).integers(-5, 5, 20)
    H = nx.gnp_random_graph(20, 0.15, seed=seed, directed=True)
    H.add_weighted_edges_from((u, v, (height[u] - height[v]).item()) for u, v in [*H.edges])
    G = ga.DiGraph.from_networkx(H, weight="weight")
    sources = [3, 8, 15]
    lengths = [G.vector_to_dict(ga.nearest_source(G, [s]).distance) for s in sources]
    for from_s, s in zip(lengths, sources, strict=True):
        assert from_s == {v: height[s] - height[v] for v in {s} | nx.descendants(H, s)}
    distance, source = ga.nearest_source(G, sources)
    distance, source = G.vector_to_dict(distance), G.vector_to_dict(source)
    assert distance.keys() == source.keys() == set().union(*lengths)
    for v, s in source.items():
        least = min(from_s[v] for from_s in lengths if v in from_s)
        assert distance[v] == lengths[sources.index(s)][v] == least


def test_a_negative_cycle():
    G = ga.DiGraph.from_coo([0, 1], [1, 0], [1, -2])
    with pytest.raises(ga.exceptions.Unbounded):
        ga.nearest_source(G, [0])
    assert ga.nearest_source(G, [0], weighted=False).distance.to_dense().tolist() == [0, 1]
