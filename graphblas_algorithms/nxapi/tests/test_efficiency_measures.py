"""global_efficiency and local_efficiency against NetworkX."""

import networkx as nx
import pytest

from graphblas_algorithms.tests._approx import outcome

from .test_wiener import GRAPHS, assert_same


@pytest.mark.parametrize("ends", [(0, 99), (99, 0), (98, 99)])
def test_efficiency_names_the_absent_node(ends):
    theirs = outcome(nx.efficiency, nx.path_graph(3), *ends)
    assert theirs[0] is nx.NodeNotFound
    assert outcome(nx.efficiency, nx.path_graph(3), *ends, backend="graphblas") == theirs


@pytest.mark.parametrize("ends", [(0, 99), (99, 0), (98, 99)])
def test_efficiency_names_the_absent_node(ends):
    theirs = outcome(nx.efficiency, nx.path_graph(3), *ends)
    assert theirs[0] is nx.NodeNotFound
    assert outcome(nx.efficiency, nx.path_graph(3), *ends, backend="graphblas") == theirs


@pytest.mark.parametrize("graph", [name for name in GRAPHS if not GRAPHS[name]().is_directed()])
def test_global_efficiency_matches_networkx(graph):
    G = GRAPHS[graph]()
    assert_same(nx.global_efficiency(G, backend="graphblas"), nx.global_efficiency(G))


def test_global_efficiency_of_fewer_than_two_nodes_is_the_integer_0():
    for G in (nx.Graph(), nx.empty_graph(1)):
        got = nx.global_efficiency(G, backend="graphblas")
        assert got == 0
        assert type(got) is int


LOCAL = {
    **{name: build for name, build in GRAPHS.items() if not build().is_directed()},
    "lollipop": lambda: nx.lollipop_graph(3, 1),
    "complete": lambda: nx.complete_graph(7),
    "les miserables": nx.les_miserables_graph,
    "star": lambda: nx.star_graph(30),
    "dense": lambda: nx.gnm_random_graph(120, 2500, seed=2),
    "triangles and a self-loop": lambda: nx.Graph([(0, 0), (0, 1), (1, 2), (2, 0), (2, 3), (3, 1)]),
}


@pytest.mark.parametrize("graph", sorted(LOCAL))
def test_local_efficiency_matches_networkx(graph):
    G = LOCAL[graph]()
    assert_same(nx.local_efficiency(G, backend="graphblas"), nx.local_efficiency(G))


def test_local_efficiency_in_chunks_of_one_node(monkeypatch):
    from graphblas_algorithms.algorithms import efficiency_measures

    G = nx.les_miserables_graph()
    whole = nx.local_efficiency(G, backend="graphblas")
    monkeypatch.setattr(efficiency_measures, "_PAIRS_PER_CHUNK", 1)
    assert nx.local_efficiency(G, backend="graphblas") == pytest.approx(whole)


def test_local_efficiency_of_the_null_graph_divides_by_zero():
    with pytest.raises(ZeroDivisionError):
        nx.local_efficiency(nx.Graph(), backend="graphblas")
