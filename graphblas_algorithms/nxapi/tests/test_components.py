"""The components names against NetworkX: the same sets, in the same order."""

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi
from graphblas_algorithms.algorithms.components import _labels

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

NAMES = ["connected_components", "number_connected_components"]


def drain(rv):
    return rv if isinstance(rv, int) else list(rv)


def answer(name, G, **kwargs):
    return drain(getattr(nx, name)(G, **kwargs))


def shuffled(G, seed):
    """`G` with its nodes added in a random order, so that the ids say nothing of the edges."""
    nodes = list(G)
    H = G.__class__()
    H.add_nodes_from(nodes[i] for i in np.random.default_rng(seed).permutation(len(nodes)))
    H.add_edges_from(G.edges(data=True))
    return H


def _graphs():
    loops = nx.Graph([(0, 1), (1, 2), (2, 2), (5, 5)])
    loops.add_node(9)
    strings = nx.Graph([("b", "a"), ("a", "c"), ("d", "e")])
    strings.add_node("z")
    later = nx.Graph([(9, 0), (3, 7)])
    later.add_nodes_from([5, 1])
    weighted = nx.Graph()
    weighted.add_weighted_edges_from([(0, 1, 0.0), (1, 2, -1.5), (3, 4, 2.0)])
    return {
        "empty": nx.Graph(),
        "one node": nx.empty_graph(1),
        "isolated nodes": nx.empty_graph(5),
        "a self-loop alone": nx.Graph([(3, 3)]),
        "self-loops, edges and an isolated node": loops,
        "two triangles and an edge": nx.Graph(
            [(0, 1), (1, 2), (2, 0), (3, 4), (6, 7), (7, 8), (8, 6)]
        ),
        "string keys": strings,
        "tuple keys": nx.grid_2d_graph(4, 3),
        "smaller keys added later": later,
        "zero and negative weights": weighted,
        "karate": nx.karate_club_graph(),
        "two cliques": nx.disjoint_union(nx.complete_graph(9), nx.complete_graph(11)),
        "a path, shuffled": shuffled(nx.path_graph(300), 0),
        "a grid, shuffled": shuffled(nx.grid_2d_graph(20, 20), 1),
        "a forest, shuffled": shuffled(nx.gnm_random_graph(300, 200, seed=2), 2),
    }


GRAPHS = _graphs()


@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize("name", NAMES)
def test_matches_networkx_on_a_networkx_graph(name, graph):
    G = GRAPHS[graph]
    assert answer(name, G, backend="graphblas") == answer(name, G)


@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize("name", NAMES)
def test_matches_networkx_on_a_backend_graph(name, graph):
    G = GRAPHS[graph]
    assert answer(name, ga.Graph.from_networkx(G)) == answer(name, G)


@pytest.mark.parametrize("name", NAMES)
def test_the_weights_of_a_weighted_backend_graph_are_not_read(name):
    G = GRAPHS["zero and negative weights"]
    assert answer(name, ga.Graph.from_networkx(G, weight="weight")) == answer(name, G)


@pytest.mark.parametrize("seed", range(40))
def test_random_graphs_with_shuffled_ids(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 41))
    G = shuffled(nx.gnm_random_graph(n, int(rng.integers(0, 2 * n + 1)), seed=seed), seed)
    if seed % 3 == 0:
        node = next(iter(G))
        G.add_edge(node, node)
    for name in NAMES:
        assert answer(name, G, backend="graphblas") == answer(name, G)


def test_the_order_follows_the_nodes_when_the_ids_do_not():
    # Iteration order c, a, d, b; components {a, b} (ids 0, 1) and {c, d} (ids 2, 3).
    A = Matrix.from_coo([0, 1, 2, 3], [1, 0, 3, 2], True, nrows=4, ncols=4)
    G = ga.Graph(A, key_to_id={"c": 2, "a": 0, "d": 3, "b": 1})
    assert list(nx.connected_components(G)) == [{"c", "d"}, {"a", "b"}]
    # `union` lists the second graph's nodes first and numbers them last.
    U = nx.union(
        ga.Graph.from_networkx(nx.Graph([(0, 1), (2, 3)])),
        ga.Graph.from_networkx(nx.Graph([("x", "y"), ("z", "z")])),
    )
    assert list(U._key_to_id.values()) != sorted(U._key_to_id.values())
    assert list(nx.connected_components(U)) == list(nx.connected_components(U.to_networkx()))


def test_few_rounds_on_a_long_path_with_shuffled_ids(monkeypatch):
    """Hooking whole trees takes about log2(n) rounds; moving nodes one hop at a time, about n/4."""
    rounds = 0

    class Counting:
        @staticmethod
        def from_csc(*args, **kwargs):
            nonlocal rounds
            rounds += 1
            return Matrix.from_csc(*args, **kwargs)

    monkeypatch.setattr(_labels, "Matrix", Counting)
    G = ga.Graph.from_networkx(shuffled(nx.path_graph(2000), 3))
    labels = _labels.component_labels(G._A)
    assert (labels == 0).all()
    assert rounds <= 2 * np.log2(2000)


@pytest.mark.parametrize("name", NAMES)
def test_a_directed_graph_is_refused(name):
    G = ga.DiGraph.from_networkx(nx.DiGraph([(0, 1)]))
    with pytest.raises(nx.NetworkXNotImplemented):
        drain(getattr(nxapi, name)(G))
