"""Centrality names against NetworkX on graphs with isolated nodes or self-loops."""

import networkx as nx
import pytest

import graphblas_algorithms as ga


def _plus_nodes(G, *nodes):
    G.add_nodes_from(nodes)
    return G


def _weighted():
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 5.0), (1, 2, 0.5)])
    return _plus_nodes(G, 3)


@pytest.mark.parametrize(
    ("make", "kwargs"),
    [
        (lambda: _plus_nodes(nx.path_graph(3), 7, 8), {}),
        (lambda: _plus_nodes(nx.path_graph(3, create_using=nx.DiGraph), 7, 8), {}),
        (lambda: nx.DiGraph([(0, 1), (2, 1)]), {}),
        (lambda: nx.empty_graph(1), {}),
        (lambda: nx.empty_graph(5), {}),
        (lambda: _plus_nodes(nx.Graph([("x", "y")]), "z"), {}),
        (lambda: _plus_nodes(nx.DiGraph([(0, 1), (1, 1), (2, 2)]), 3), {}),
        (_weighted, {"weight": "weight"}),
        (
            lambda: _plus_nodes(nx.path_graph(3, create_using=nx.DiGraph), 7, 8),
            {"normalized": False},
        ),
        (
            lambda: _plus_nodes(nx.path_graph(3, create_using=nx.DiGraph), 7),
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
    got = dict(nx.katz_centrality(make(), backend="graphblas", **kwargs))
    assert got.keys() == expected.keys()
    assert got == pytest.approx(expected, abs=1e-8)


@pytest.mark.parametrize(
    "make",
    [
        lambda: nx.Graph([(0, 0), (0, 1), (1, 2)]),
        lambda: nx.Graph([(0, 0), (1, 1), (0, 1)]),
        lambda: _plus_nodes(nx.Graph([(0, 0)]), 1),
        lambda: nx.DiGraph([(0, 0), (0, 1)]),
    ],
    ids=["a self-loop", "two self-loops", "a lone self-loop", "directed"],
)
def test_degree_centrality_counts_a_self_loop_at_both_ends(make):
    expected = nx.degree_centrality(make())
    assert dict(nx.degree_centrality(make(), backend="graphblas")) == pytest.approx(expected)


def test_the_undirected_class_refuses_a_directed_graph():
    """Read into ga.Graph, a directed graph kept its one-way edges: its in-degrees were wrong."""
    G = nx.DiGraph([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)])
    with pytest.raises(TypeError, match=r"use DiGraph\.from_networkx"):
        ga.Graph.from_networkx(G)
    D = ga.DiGraph.from_networkx(G)
    expected = nx.in_degree_centrality(G)
    assert ga.in_degree_centrality(D).to_dense(fill_value=0).tolist() == pytest.approx(
        list(expected.values())
    )
    assert dict(nx.in_degree_centrality(D)) == pytest.approx(expected)
    # The directed class takes an undirected graph as nx.DiGraph does: each edge both ways.
    U = G.to_undirected()
    expected = nx.in_degree_centrality(nx.DiGraph(U))
    assert dict(nx.in_degree_centrality(ga.DiGraph.from_networkx(U))) == pytest.approx(expected)
    # A directed graph whose edges all go both ways, with equal values, is an undirected one.
    S = nx.DiGraph(U)
    nx.set_edge_attributes(S, 2.5, "weight")
    expected = nx.degree_centrality(U)
    assert dict(nx.degree_centrality(ga.Graph.from_networkx(S, weight="weight"))) == pytest.approx(
        expected
    )
    S[0][1]["weight"] = 3.0
    with pytest.raises(TypeError, match=r"use DiGraph\.from_networkx"):
        ga.Graph.from_networkx(S, weight="weight")
