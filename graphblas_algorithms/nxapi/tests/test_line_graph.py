import networkx as nx
import pytest

from graphblas_algorithms import DiGraph, Graph
from graphblas_algorithms.interface import Dispatcher


def edges(L):
    return {(e, f) if L.is_directed() else frozenset([e, f]) for e, f in L.edges}


@pytest.mark.parametrize("directed", [False, True])
def test_as_networkx(directed):
    make, ours = (nx.DiGraph, DiGraph) if directed else (nx.Graph, Graph)
    for seed in range(5):
        G = nx.gnp_random_graph(9, 0.3, seed=seed, directed=directed)
        G = nx.relabel_nodes(G, dict(enumerate("ihgfedcba")))
        G.add_edges_from([("a", "a"), ("c", "c"), ("loop", "loop")], weight=3)
        expected = nx.line_graph(G, backend="networkx")
        for H, create_using in [(G, None), (ours.from_networkx(G), None), (G, make)]:
            L = nx.line_graph(H, create_using=create_using, backend="graphblas")
            assert type(L) is ours
            assert set(L) == set(expected)
            assert edges(L) == edges(expected)
            assert L.number_of_edges() == expected.number_of_edges()


def test_another_kind_of_graph_is_declined():
    G, D = nx.path_graph(4), nx.path_graph(4, nx.DiGraph)
    for graph, create_using in [(G, nx.DiGraph), (D, nx.Graph)]:
        reason = Dispatcher.can_run("line_graph", (graph,), {"create_using": create_using})
        assert "must be directed if `G` is" in reason
    for create_using in [nx.MultiGraph, nx.Graph()]:
        reason = Dispatcher.can_run("line_graph", (G,), {"create_using": create_using})
        assert "Pass the class" in reason
    assert Dispatcher.can_run("line_graph", (G,), {"create_using": nx.Graph}) is True


def test_small_graphs_are_left_to_networkx():
    for G, serve in [
        (nx.path_graph(50), False),
        (nx.star_graph(50), True),
        (nx.path_graph(200), True),
    ]:
        assert (Dispatcher.should_run("line_graph", (G,), {}) is True) == serve
    for G, ours in [(nx.path_graph(4), Graph), (nx.path_graph(4, nx.DiGraph), DiGraph)]:
        with nx.config.backend_priority(generators=["graphblas"]):
            assert type(nx.line_graph(G, create_using=ours)) is ours
