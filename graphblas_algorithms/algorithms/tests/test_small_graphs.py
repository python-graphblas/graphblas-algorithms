"""Graphs without nodes or edges, and huge weights: an answer, or an error that says why."""

import numpy as np
import pytest
from graphblas import Matrix, Vector, unary

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms.exceptions import (
    GraphBlasAlgorithmException,
    PointlessConcept,
    Unbounded,
)

HUGE = 1e308
GRAPHS = {
    "null": Matrix(bool, 0, 0),
    "one node": Matrix(bool, 1, 1),
    "two nodes": Matrix(bool, 2, 2),
    "huge self-loop": Matrix.from_coo([0], [0], HUGE),
    "self-loop of 2**63": Matrix.from_coo([0], [0], 2**63, dtype="UINT64"),
    "negative self-loop": Matrix.from_coo([0], [0], -1),
    "huge triangle": Matrix.from_coo([0, 0, 1, 1, 2, 2], [1, 2, 0, 2, 0, 1], HUGE),
}
BOTH = [ga.Graph, ga.DiGraph]

# The function, the classes of graph, the graph, the other arguments, and the answer or the error.
CALLS = [
    ("is_aperiodic", [ga.DiGraph], "null", {}, PointlessConcept("no nodes")),
    ("is_aperiodic", [ga.DiGraph], "one node", {}, False),
    ("is_aperiodic", [ga.DiGraph], "two nodes", {}, GraphBlasAlgorithmException("not strongly")),
    ("is_aperiodic", [ga.Graph], "huge triangle", {}, TypeError("Expected a directed graph")),
    ("moral_graph", [ga.Graph], "huge triangle", {}, TypeError("Expected a directed graph")),
    ("moral_graph", [ga.DiGraph], "null", {}, []),
    ("triangles", [ga.Graph], "two nodes", {"weighted": True}, [0, 0]),
    ("single_triangle", [ga.Graph], "one node", {"node": 0, "weighted": True}, 0),
    ("clustering", BOTH, "null", {"weighted": True}, []),
    ("clustering", BOTH, "two nodes", {"weighted": True}, [0, 0]),
    ("average_clustering", BOTH, "one node", {"weighted": True}, 0),
    ("edge_bfs", BOTH, "null", {}, ([], [], [])),
    ("edge_bfs", BOTH, "two nodes", {"sources": []}, ([], [], [])),
    ("bfs_labeled_edges", BOTH, "null", {"sources": []}, ([], [], [])),
    ("k_core", BOTH, "null", {}, ValueError("no largest core number")),
    ("k_core", BOTH, "null", {"k": 1}, []),
    ("k_shell", BOTH, "null", {}, ValueError("no largest core number")),
    ("k_crust", BOTH, "null", {}, ValueError("no largest core number")),
    ("global_reaching_centrality", BOTH, "null", {}, PointlessConcept("at least two nodes")),
    ("global_reaching_centrality", BOTH, "one node", {}, PointlessConcept("at least two nodes")),
    ("global_reaching_centrality", BOTH, "two nodes", {}, 0),
    ("local_reaching_centrality", BOTH, "one node", {"v": 0}, PointlessConcept("at least two")),
    ("lengths_and_paths", BOTH, "huge self-loop", {"sources": [0]}, ([0], {0: [0]})),
    ("length_and_path", BOTH, "huge self-loop", {"sources": [0], "target": 0}, (0, [0])),
    ("lengths_and_paths", BOTH, "huge self-loop", {"sources": [0], "cutoff": 1}, ([0], {0: [0]})),
    ("lengths_and_paths", BOTH, "self-loop of 2**63", {"sources": [0]}, ([0], {0: [0]})),
    ("bellman_ford_path_length", BOTH, "self-loop of 2**63", {"source": 0, "target": 0}, 0),
    ("nearest_source", BOTH, "self-loop of 2**63", {"sources": [0]}, ([0], [0])),
    ("eccentricity", BOTH, "self-loop of 2**63", {}, [0]),
    ("eccentricity", BOTH, "negative self-loop", {}, Unbounded("Negative cycle")),
]


def plain(x):
    if isinstance(x, Vector):
        return x.to_dense(0).tolist()
    if isinstance(x, ga.Graph):
        return list(x)
    if isinstance(x, tuple):
        return tuple(map(plain, x))
    return x.tolist() if isinstance(x, np.ndarray) else x


@pytest.mark.parametrize(
    ("name", "cls", "graph", "kwargs", "expected"),
    [(name, cls, *rest) for name, classes, *rest in CALLS for cls in classes],
)
def test_small_graphs(name, cls, graph, kwargs, expected):
    G = cls(GRAPHS[graph])
    if isinstance(expected, Exception):
        with pytest.raises(type(expected), match=str(expected)):
            getattr(ga, name)(G, **kwargs)
    else:
        assert plain(getattr(ga, name)(G, **kwargs)) == expected


@pytest.mark.parametrize("values", [1.0, [1.0, 1.0, 0.5, 0.5]])
@pytest.mark.parametrize("weight", [HUGE, 1e-200])
def test_harmonic_centrality_approx_with_extreme_weights(weight, values):
    path = Matrix.from_coo([0, 1, 1, 2], [1, 0, 2, 1], values)
    result = ga.harmonic_centrality_approx((weight * path).new(), 2, weighted=True, seed=0)
    plain = ga.harmonic_centrality_approx(path, 2, weighted=True, seed=0)
    assert plain.standard_error.reduce() > 0
    for got, expected in zip(result, plain, strict=True):
        assert got.to_dense() == pytest.approx(expected.to_dense() / weight, abs=0)


@pytest.mark.parametrize(("first", "second", "ends"), [(np.inf, 0, 0), (2, np.inf, 0.5)])
def test_harmonic_centrality_approx_with_infinite_and_zero_weights(first, second, ends):
    path = Matrix.from_coo([0, 1, 1, 2], [1, 0, 2, 1], [first, first, second, second], dtype=float)
    centrality, error = ga.harmonic_centrality_approx(path, 3, weighted=True)
    assert centrality.to_dense().tolist() == [ends, ends, 0]
    assert error.to_dense().tolist() == [0, 0, 0]


@pytest.mark.parametrize("name", ["laplacian_centrality", "all_pairs_effective_resistance"])
@pytest.mark.parametrize(
    "graph",
    [
        ga.Graph(GRAPHS["null"]),
        ga.Graph(unary.one(Matrix(int, 0, 0)).new()),
        ga.Graph.from_coo([], []),
        ga.Graph(GRAPHS["two nodes"]).subgraph([]),
    ],
    ids=["bool", "stored full", "from_coo", "subgraph"],
)
def test_null_graphs_are_alike_however_they_are_made(name, graph):
    assert getattr(ga, name)(graph).nvals == 0
