"""global_efficiency against NetworkX."""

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
