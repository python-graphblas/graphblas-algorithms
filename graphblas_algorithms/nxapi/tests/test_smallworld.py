import math

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms import Graph
from graphblas_algorithms.interface import Dispatcher
from graphblas_algorithms.tests._graphs import native

FUNCTIONS = [nx.random_reference, nx.sigma]
ONE_EDGE = nx.empty_graph(4)
ONE_EDGE.add_edge(0, 1)


@pytest.mark.parametrize("connectivity", [True, False])
def test_random_reference(connectivity):
    G = nx.random_labeled_tree(40, seed=1)
    G.add_edges_from([(3, 3), (5, 5)])
    G = nx.relabel_nodes(G, {node: f"n{node}" for node in G})
    for H in [G, Graph.from_networkx(G)]:
        R = nx.random_reference(H, connectivity=connectivity, seed=1, backend="graphblas")
        assert list(R) == list(G)
        assert dict(R.degree) == dict(G.degree)
        assert set(nx.nodes_with_selfloops(R)) == {"n3", "n5"}
        assert nx.is_connected(R) == connectivity
        kept = {frozenset(edge) for edge in G.edges} & {frozenset(edge) for edge in R.edges}
        assert len(kept) < 12
        same = nx.random_reference(H, niter=0, seed=1, backend="graphblas")
        assert nx.utils.edges_equal(same.edges, G.edges)


def test_two_edges_are_enough_for_a_reference():
    G = nx.Graph([(0, 1), (2, 3)])
    R = nx.random_reference(G, connectivity=False, seed=1, backend="graphblas")
    assert dict(R.degree) == dict(G.degree)


def test_the_nodes_keep_their_data():
    G = nx.path_graph(6)
    G.graph["name"] = "path"
    G.add_edge(2, 3, weight=5)
    assert Dispatcher.can_run("random_reference", (G,), {}) is True
    G.nodes[2]["color"] = "red"
    # NetworkX does not hand it over for this function
    assert Dispatcher.can_run("random_reference", (G,), {}) is not True
    R = nx.random_reference(Graph.from_networkx(G), seed=1)
    assert R.graph == {"name": "path"}
    assert dict(R.nodes(data=True)) == dict(G.nodes(data=True))
    assert all(data == {} for *_, data in R.edges(data=True))


def test_sigma_is_near_the_value_of_networkx():
    G = nx.connected_watts_strogatz_graph(40, 6, 0.1, seed=1)
    # A mean of random graphs: with 20 of them it is right to 4% or so here
    ours = nx.sigma(G, nrand=20, seed=1, backend="graphblas")
    theirs = nx.sigma(G, niter=1, nrand=20, seed=1, backend="networkx")
    assert ours == pytest.approx(theirs, rel=0.2)
    assert ours == nx.sigma(Graph.from_networkx(G), nrand=20, seed=1)


def test_a_star_ends():
    """NetworkX looks forever for two edges that can swap."""
    G = nx.star_graph(5)
    R = nx.random_reference(G, backend="graphblas")
    assert nx.utils.edges_equal(R.edges, G.edges)
    assert math.isnan(nx.sigma(G, backend="graphblas"))


@pytest.mark.parametrize(
    ("func", "G"),
    [
        *[
            (func, G)
            for func in FUNCTIONS
            for G in [nx.Graph(), nx.path_graph(3), ONE_EDGE, nx.path_graph(5, nx.DiGraph)]
        ],
        (nx.sigma, nx.Graph([(0, 1), (1, 2), (3, 4), (4, 5)])),
    ],
)
def test_the_same_errors(func, G):
    ours = native(G)
    errors = []
    for H, backend in [(G, "networkx"), (G, "graphblas"), (ours, "graphblas")]:
        with pytest.raises(nx.NetworkXException) as info:
            func(H, backend=backend)
        errors.append((type(info.value), str(info.value)))
    assert errors[0] == errors[1] == errors[2]


@pytest.mark.parametrize("func", FUNCTIONS)
@pytest.mark.parametrize("niter", [2.5, math.nan])
def test_niter_is_a_whole_number(func, niter):
    with pytest.raises(TypeError, match="cannot be interpreted as an integer"):
        func(nx.cycle_graph(6), niter, backend="graphblas")


def test_twice_niter_past_8_bits():
    G = Graph.from_networkx(nx.random_labeled_tree(40, seed=1))
    R, S = (nx.random_reference(G, niter, seed=1) for niter in [200, np.uint8(200)])
    assert R.matrix.isequal(S.matrix)
