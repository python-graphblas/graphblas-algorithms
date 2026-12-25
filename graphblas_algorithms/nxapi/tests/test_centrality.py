"""Centrality names against NetworkX on graphs with isolated nodes or self-loops."""

import networkx as nx
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.tests._graphs import plus_nodes, weighted


@pytest.mark.parametrize("nodes", [[0, 1], [0, 1, 2, 3]], ids=["one too few", "one too many"])
def test_katz_centrality_needs_a_beta_for_exactly_the_nodes(nodes):
    for backend in ("networkx", "graphblas"):
        with pytest.raises(nx.NetworkXError, match="must have a value for every node"):
            nx.katz_centrality(nx.path_graph(3), beta=dict.fromkeys(nodes, 1), backend=backend)


@pytest.mark.parametrize(
    ("make", "kwargs"),
    [
        (lambda: plus_nodes(nx.path_graph(3), 7, 8), {}),
        (lambda: plus_nodes(nx.path_graph(3, create_using=nx.DiGraph), 7, 8), {}),
        (lambda: nx.DiGraph([(0, 1), (2, 1)]), {}),
        (lambda: nx.empty_graph(1), {}),
        (lambda: nx.empty_graph(5), {}),
        (lambda: plus_nodes(nx.Graph([("x", "y")]), "z"), {}),
        (lambda: plus_nodes(nx.DiGraph([(0, 1), (1, 1), (2, 2)]), 3), {}),
        (lambda: plus_nodes(weighted([(0, 1, 5.0), (1, 2, 0.5)]), 3), {"weight": "weight"}),
        (
            lambda: plus_nodes(nx.path_graph(3, create_using=nx.DiGraph), 7, 8),
            {"normalized": False},
        ),
        (
            lambda: plus_nodes(nx.path_graph(3, create_using=nx.DiGraph), 7),
            {"beta": {0: 1.0, 1: 2.0, 2: 3.0, 7: 4.0}},
        ),
        (nx.Graph, {}),
    ],
    ids=[
        "path and isolated nodes",
        "directed path and isolated nodes",
        "sink fed by nodes without in-edges",
        "one isolated node",
        "isolated nodes only",
        "labels that are not a range",
        "self-loops",
        "weighted",
        "unnormalized",
        "beta for every node",
        "empty",
    ],
)
def test_katz_centrality_gives_every_node_its_beta(make, kwargs):
    kwargs = {"alpha": 0.05, "max_iter": 20000, "tol": 1e-10, **kwargs}
    expected = nx.katz_centrality(make(), **kwargs)
    got = nx.katz_centrality(make(), backend="graphblas", **kwargs)
    assert got.keys() == expected.keys()
    assert got == pytest.approx(expected, abs=1e-8)


def test_the_library_gives_an_empty_katz_centrality_without_nodes():
    x = ga.algorithms.katz_centrality(ga.Graph.from_networkx(nx.Graph()))
    assert (x.size, x.dtype) == (0, float)


@pytest.mark.parametrize(
    "make",
    [
        lambda: nx.Graph([(0, 0), (0, 1), (1, 2)]),
        lambda: nx.Graph([(0, 0), (1, 1), (0, 1)]),
        lambda: plus_nodes(nx.Graph([(0, 0)]), 1),
        lambda: nx.DiGraph([(0, 0), (0, 1)]),
    ],
    ids=["a self-loop", "two self-loops", "a lone self-loop", "directed"],
)
def test_degree_centrality_counts_a_self_loop_at_both_ends(make):
    expected = nx.degree_centrality(make())
    assert nx.degree_centrality(make(), backend="graphblas") == pytest.approx(expected)


@pytest.mark.parametrize("name", ["degree", "in_degree", "out_degree"])
def test_degree_centrality_of_one_node(name):
    func = getattr(nx, f"{name}_centrality")
    G = nx.empty_graph(1, create_using=nx.DiGraph)
    assert func(G, backend="graphblas") == func(G) == {0: 1}
