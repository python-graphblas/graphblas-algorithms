"""global_efficiency and local_efficiency against NetworkX."""

import math

import networkx as nx
import pytest

from graphblas_algorithms import nxapi

from .test_wiener import GRAPHS, assert_same

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")


@pytest.mark.parametrize("graph", [name for name in GRAPHS if not GRAPHS[name]().is_directed()])
def test_global_efficiency_matches_networkx(graph):
    G = GRAPHS[graph]()
    assert_same(nx.global_efficiency(G, backend="graphblas"), nx.global_efficiency(G))


def test_global_efficiency_is_the_correctly_rounded_mean():
    """Within 1e-13 of the exact sum; NetworkX's running sum drifts about 1e-12 here."""
    G = nx.gnm_random_graph(500, 2500, seed=4)
    n = len(G)
    lengths = nx.all_pairs_shortest_path_length(G)
    terms = [1 / d for _, targets in lengths for d in targets.values() if d > 0]
    exact = math.fsum(terms) / (n * (n - 1))
    got = nx.global_efficiency(G, backend="graphblas")
    assert math.isclose(got, exact, rel_tol=1e-13)


def test_global_efficiency_of_fewer_than_two_nodes_is_the_integer_0():
    for G in (nx.Graph(), nx.empty_graph(1)):
        got = nx.global_efficiency(G, backend="graphblas")
        assert got == 0
        assert type(got) is int


def test_global_efficiency_refuses_a_directed_graph():
    with pytest.raises(nx.NetworkXNotImplemented):
        nxapi.global_efficiency(nx.DiGraph([(0, 1)]))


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


def test_local_efficiency_is_the_mean_of_networkx_s_subgraph_efficiencies():
    """Within 1e-12 of the correctly rounded mean of NetworkX's per-node efficiencies."""
    G = nx.gnm_random_graph(300, 3000, seed=5)
    terms = [nx.global_efficiency(G.subgraph(G[v])) for v in G]
    exact = math.fsum(terms) / len(G)
    got = nx.local_efficiency(G, backend="graphblas")
    assert type(got) is float
    assert math.isclose(got, exact, rel_tol=1e-12)


def test_local_efficiency_in_chunks_of_one_node(monkeypatch):
    from graphblas_algorithms.algorithms import efficiency_measures

    G = nx.les_miserables_graph()
    whole = nx.local_efficiency(G, backend="graphblas")
    monkeypatch.setattr(efficiency_measures, "_PAIRS_PER_CHUNK", 1)
    assert nx.local_efficiency(G, backend="graphblas") == pytest.approx(whole, rel=1e-12)


def test_local_efficiency_of_the_null_graph_divides_by_zero():
    with pytest.raises(ZeroDivisionError):
        nx.local_efficiency(nx.Graph(), backend="graphblas")


def test_local_efficiency_refuses_a_directed_graph():
    with pytest.raises(nx.NetworkXNotImplemented):
        nxapi.local_efficiency(nx.DiGraph([(0, 1)]))
