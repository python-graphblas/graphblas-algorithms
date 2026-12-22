import math
from fractions import Fraction

import networkx as nx
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.interface import Dispatcher

GRAPHS = {
    "undirected": nx.gnp_random_graph(40, 0.08, seed=1),
    "directed": nx.gnp_random_graph(40, 0.06, seed=2, directed=True),
    "grid": nx.grid_2d_graph(5, 6),
    "in pieces, with self-loops": nx.Graph([(0, 1), (1, 2), (2, 2), (2, 3), (4, 5), (6, 6)]),
    "two nodes": nx.path_graph(2),
    "null": nx.Graph(),
}


@pytest.mark.parametrize("name", GRAPHS)
@pytest.mark.parametrize("normalized", [True, False])
@pytest.mark.parametrize("cutoff", [None, 0, 1, 2, 2.5, -1, Fraction(7, 2), math.inf, math.nan])
def test_matches_networkx(name, normalized, cutoff):
    G = GRAPHS[name]
    kwargs = {"cutoff": cutoff, "normalized": normalized}
    expected = nx.load_centrality(G, **kwargs)
    got = nx.load_centrality(G, **kwargs, backend="graphblas")
    assert got == pytest.approx(expected, rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("v", [0, 3, "absent"])
def test_one_node(v):
    G = GRAPHS["undirected"]
    got = nx.load_centrality(G, v, backend="graphblas")
    assert got == pytest.approx(nx.load_centrality(G, v), rel=1e-12)


def test_nodes_that_do_not_compare():
    """NetworkX sorts the nodes at one length, so it raises TypeError here."""
    G = nx.relabel_nodes(nx.cycle_graph(4), {0: "a", 1: 1, 2: (1,), 3: 2.5})
    expected = nx.load_centrality(nx.cycle_graph(4))
    got = nx.load_centrality(G, backend="graphblas")
    assert list(got.values()) == pytest.approx(list(expected.values()))


def test_a_smaller_batch_gives_the_same_answer():
    G = ga.Graph.from_networkx(GRAPHS["undirected"])
    assert ga.load_centrality(G, chunksize=7).isclose(ga.load_centrality(G), rel_tol=1e-12)


def test_weight_is_declined():
    G = GRAPHS["undirected"]
    assert "weight" in Dispatcher.can_run("newman_betweenness_centrality", (G,), {"weight": "w"})
    with pytest.raises(NotImplementedError, match="weight"):
        ga.nxapi.load_centrality(G, weight="w")
