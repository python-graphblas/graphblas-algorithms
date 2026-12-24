import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.interface import Dispatcher
from graphblas_algorithms.tests._graphs import native, with_weights

GRAPHS = {
    "undirected": lambda: nx.gnp_random_graph(25, 0.15, seed=1),
    "directed": lambda: nx.gnp_random_graph(25, 0.1, seed=2, directed=True),
    "in pieces, with self-loops": lambda: nx.Graph([("a", "b"), ("b", "c"), ("c", "c"), (0, 1)]),
    "no edges": lambda: nx.empty_graph(3),
    "null": nx.Graph,
}


def assert_same(got, expected):
    assert list(got) == list(expected)
    for u, row in expected.items():
        assert got[u] == pytest.approx(row, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("name", GRAPHS)
@pytest.mark.parametrize("kwargs", [{}, {"importance_factor": 0.5, "tolerance": 1e-8}])
def test_matches_networkx(name, kwargs):
    G = GRAPHS[name]()
    expected = nx.simrank_similarity(G, **kwargs)
    assert_same(nx.simrank_similarity(G, **kwargs, backend="graphblas"), expected)
    for u in list(G)[:3]:
        row = nx.simrank_similarity(G, source=u, **kwargs, backend="graphblas")
        assert row == pytest.approx(expected[u], rel=1e-9, abs=1e-12)
        for v in list(G)[-2:]:
            one = nx.simrank_similarity(G, u, v, **kwargs, backend="graphblas")
            assert one == pytest.approx(expected[u][v], rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("name", ["undirected", "directed"])
def test_weights(name):
    """A graph of this backend has its weights; a NetworkX graph would lose them on the way."""
    G = with_weights(GRAPHS[name](), (1, 2, 3, 4), "weight")
    H = native(G, weight="weight")
    assert_same(nx.simrank_similarity(H), nx.simrank_similarity(G))
    assert "weight" in Dispatcher.can_run("simrank_similarity", (G,), {})


def test_weights_that_cancel():
    """The two edges into node 2 weigh 0 in all, so NetworkX does not scale them."""
    G = nx.DiGraph([(0, 1, {"weight": 2}), (0, 2, {"weight": 0.5}), (1, 2, {"weight": -0.5})])
    H = ga.DiGraph.from_networkx(G, weight="weight")
    assert_same(nx.simrank_similarity(H), nx.simrank_similarity(G))


def test_errors_match_networkx():
    G = GRAPHS["undirected"]()
    converged = next(
        i for i in range(1, 100) if not isinstance(outcome(G, max_iterations=i), Exception)
    )
    calls = [{"source": 99}, {"source": 0, "target": 99}, {"source": [0]}, {"max_iterations": 1}]
    for kwargs in [*calls, {"max_iterations": converged - 1}]:
        theirs, ours = outcome(G, **kwargs), outcome(G, **kwargs, backend="graphblas")
        assert isinstance(theirs, nx.NetworkXException)
        assert (type(ours), str(ours)) == (type(theirs), str(theirs))
    assert isinstance(outcome(G, max_iterations=np.uint8(0), backend="graphblas"), Exception)
    assert_same(
        outcome(G, max_iterations=converged, backend="graphblas"),
        outcome(G, max_iterations=converged),
    )


def outcome(G, **kwargs):
    try:
        return nx.simrank_similarity(G, **kwargs)
    except nx.NetworkXException as exc:
        return exc
