import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms import Graph
from graphblas_algorithms.interface import Dispatcher

FUNCTIONS = [
    nx.current_flow_closeness_centrality,
    nx.current_flow_betweenness_centrality,
    nx.edge_current_flow_betweenness_centrality,
]
SCALES = [{"normalized": True}, {"normalized": False}]
BETWEENNESS = [(func, scale) for func in FUNCTIONS[1:] for scale in SCALES]
CALLS = [(FUNCTIONS[0], {}), *BETWEENNESS]


def weighted(*edges):
    G = nx.Graph()
    G.add_weighted_edges_from(edges)
    return G


def by_ends(result):
    return {frozenset(k) if isinstance(k, tuple) else k: value for k, value in result.items()}


@pytest.mark.parametrize("weight", [None, "strength"])
@pytest.mark.parametrize(("func", "scale"), CALLS)
def test_the_same_numbers(func, scale, weight):
    rng = np.random.default_rng(1)
    for seed in range(5):
        G = nx.connected_watts_strogatz_graph(9 + seed, 4, 0.5, seed=seed)
        G = nx.relabel_nodes(G, {node: f"n{node}" for node in G})
        for *_, data in G.edges(data=True):
            data["strength"] = int(rng.integers(1, 9))
        expected = by_ends(func(G, weight=weight, backend="networkx", **scale))
        for H in [G, Graph.from_networkx(G, weight="strength")]:
            for solver in ["full", "lu", "cg"]:
                got = func(H, weight=weight, solver=solver, backend="graphblas", **scale)
                assert by_ends(got) == pytest.approx(expected, abs=1e-9)
        assert list(got) == (list(H.edges) if func is FUNCTIONS[2] else list(H))


ONE = nx.empty_graph(1)


@pytest.mark.parametrize("G", [nx.Graph(), ONE, nx.path_graph(2), nx.Graph([(0, 1), (2, 3)])])
@pytest.mark.parametrize(("func", "scale"), CALLS)
def test_few_nodes_and_pieces(func, scale, G):
    if func is FUNCTIONS[0] and len(G) < 2:  # NetworkX before 3.7 raises an error
        assert func(G, backend="graphblas") == dict.fromkeys(G, 1.0)
        return
    results = []
    for H, backend in [(G, "networkx"), (G, "graphblas"), (Graph.from_networkx(G), "graphblas")]:
        try:
            results.append(dict(func(H, backend=backend, **scale)))
        except (ZeroDivisionError, nx.NetworkXException) as exc:
            results.append(type(exc))
    assert results[0] == results[1] == results[2]


@pytest.mark.parametrize("func", FUNCTIONS)
def test_weights_that_are_no_strengths(func):
    for bad in [-1, 0, float("inf"), float("nan"), 1j]:
        G = weighted((0, 1, 1), (1, 2, bad), (0, 2, 3), (2, 3, 1))
        reason = Dispatcher.can_run(func.__name__, (G,), {"weight": "weight"})
        assert reason == "the weights must be positive and finite"
        assert Dispatcher.can_run(func.__name__, (G,), {}) is True
    # As no edge
    G = weighted((0, 1, 1), (1, 2, 0), (0, 2, 3))
    got = by_ends(func(Graph.from_networkx(G), weight="weight"))
    assert got.pop(frozenset([1, 2]), 0) == 0
    G.remove_edge(1, 2)
    assert got == pytest.approx(by_ends(func(G, weight="weight", backend="networkx")))
    with pytest.raises(ValueError, match="solver must be"):
        func(G, solver="qr", backend="graphblas")


@pytest.mark.parametrize(("func", "scale"), BETWEENNESS)
def test_nothing_goes_through_a_self_loop(func, scale):
    G = nx.path_graph(4)
    expected = by_ends(func(G, backend="networkx", **scale))
    assert Dispatcher.should_run(func.__name__, (G,), {}) is True
    G.add_edge(1, 1)
    assert Dispatcher.should_run(func.__name__, (G,), {}) is not True  # NetworkX counts one
    for H in [G, Graph.from_networkx(G)]:
        got = by_ends(func(H, backend="graphblas", **scale))
        assert got.pop(frozenset([1]), 0) == 0
        assert got == pytest.approx(expected)
