"""The components names against NetworkX: the same sets, in any order, and the same counts."""

import graphblas as gb
import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, binary

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi
from graphblas_algorithms.algorithms.components import _labels

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

UNDIRECTED = ["connected_components", "number_connected_components"]
DIRECTED = ["weakly_connected_components", "number_weakly_connected_components"]


def drain(rv):
    """A count as it is; components as their number, the set of them, and the types they come in.

    The order they come in is the backend's own: by smallest id, which is NetworkX's order in a
    graph converted from NetworkX.
    """
    if isinstance(rv, int):
        return rv
    components = list(rv)
    return len(components), {frozenset(c) for c in components}, {type(c) for c in components}


def answer(name, G, **kwargs):
    return drain(getattr(nx, name)(G, **kwargs))


def backend(G, **kwargs):
    return (ga.DiGraph if G.is_directed() else ga.Graph).from_networkx(G, **kwargs)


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


def _digraphs():
    tail = nx.DiGraph([(0, 1), (1, 2), (2, 0), (5, 2), (7, 7), (8, 9)])
    # 3 and 4 reach the rest only along edges that point at them.
    in_star = nx.DiGraph([(3, 1), (4, 1), (1, 2)])
    in_star.add_node(0)
    weighted = nx.DiGraph()
    weighted.add_weighted_edges_from([(1, 0, 0.0), (2, 1, -1.5), (3, 4, 2.0)])
    return {
        "empty": nx.DiGraph(),
        "one node": nx.empty_graph(1, create_using=nx.DiGraph),
        "a self-loop alone": nx.DiGraph([(3, 3)]),
        "edges toward earlier nodes": nx.DiGraph([(i + 1, i) for i in range(60)]),
        "a cycle with a tail, a self-loop and a pair": tail,
        "an in-star and an isolated node": in_star,
        "zero and negative weights": weighted,
        "string keys": nx.DiGraph([("b", "a"), ("c", "a"), ("d", "e")]),
        "a one-way path, shuffled": shuffled(nx.path_graph(300, create_using=nx.DiGraph), 4),
        "gnp, shuffled": shuffled(nx.gnp_random_graph(300, 0.004, seed=5, directed=True), 5),
    }


GRAPHS = _graphs()
DIGRAPHS = _digraphs()
CASES = [(name, graph) for name in UNDIRECTED for graph in GRAPHS] + [
    (name, graph) for name in DIRECTED for graph in DIGRAPHS
]


def graph_for(name, graph):
    return (DIGRAPHS if name in DIRECTED else GRAPHS)[graph]


@pytest.mark.parametrize(("name", "graph"), CASES)
def test_matches_networkx_on_a_networkx_graph(name, graph):
    G = graph_for(name, graph)
    assert answer(name, G, backend="graphblas") == answer(name, G)


@pytest.mark.parametrize(("name", "graph"), CASES)
def test_matches_networkx_on_a_backend_graph(name, graph):
    G = graph_for(name, graph)
    assert answer(name, backend(G)) == answer(name, G)


@pytest.mark.parametrize("name", UNDIRECTED + DIRECTED)
def test_the_weights_of_a_weighted_backend_graph_are_not_read(name):
    G = graph_for(name, "zero and negative weights")
    assert answer(name, backend(G, weight="weight")) == answer(name, G)


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("seed", range(40))
def test_random_graphs_with_shuffled_ids(seed, directed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 41))
    G = nx.gnm_random_graph(n, int(rng.integers(0, 2 * n + 1)), seed=seed, directed=directed)
    G = shuffled(G, seed)
    if seed % 3 == 0:
        node = next(iter(G))
        G.add_edge(node, node)
    for name in DIRECTED if directed else UNDIRECTED:
        assert answer(name, G, backend="graphblas") == answer(name, G)


@pytest.mark.parametrize(
    ("cls", "name"),
    [(nx.Graph, "connected_components"), (nx.DiGraph, "weakly_connected_components")],
)
def test_ids_not_in_node_order_give_the_same_sets(cls, name):
    # Iteration order c, a, d, b; components {a, b} (ids 0, 1) and {c, d} (ids 2, 3).
    A = Matrix.from_coo([0, 1, 2, 3], [1, 0, 3, 2], True, nrows=4, ncols=4)
    if cls is nx.DiGraph:
        A = A.select("triu").new()
    kind = ga.DiGraph if cls is nx.DiGraph else ga.Graph
    G = kind(A, key_to_id={"c": 2, "a": 0, "d": 3, "b": 1})
    assert answer(name, G) == drain([{"c", "d"}, {"a", "b"}])
    # `union` lists the second graph's nodes first and numbers them last.
    U = nx.union(backend(cls([(0, 1), (2, 3)])), backend(cls([("x", "y"), ("z", "z")])))
    assert list(U._key_to_id.values()) != sorted(U._key_to_id.values())
    assert answer(name, U) == answer(name, U.to_networkx())


@pytest.mark.parametrize("directed", [False, True])
def test_few_rounds_on_a_long_path_with_shuffled_ids(monkeypatch, directed):
    """Hooking whole trees takes about log2(n) rounds; moving nodes one hop at a time, about n/4."""
    rounds = 0

    class Counting:
        @staticmethod
        def from_csc(*args, **kwargs):
            nonlocal rounds
            rounds += 1
            return Matrix.from_csc(*args, **kwargs)

    monkeypatch.setattr(_labels, "Matrix", Counting)
    path = nx.path_graph(2000, create_using=nx.DiGraph if directed else nx.Graph)
    G = backend(shuffled(path, 3))
    labels = _labels.component_labels(G._A, directed=directed)
    assert (labels == 0).all()
    assert rounds <= 2 * np.log2(2000)


@pytest.mark.skipif(gb.backend != "suitesparse", reason="reads SuiteSparse's burble")
@pytest.mark.parametrize("directed", [False, True])
def test_float_values_keep_the_products_off_the_generic_kernel(capfd, directed):
    """The burble names the kernel each operation ran; a float `A` took the generic one."""
    A = Matrix.from_coo([0, 1, 2], [1, 2, 0], [0.5, 1.5, 2.5], nrows=4, ncols=4)
    if not directed:
        A = binary.first(A | A.T).new()
    capfd.readouterr()
    prev = gb.ss.config["burble"]
    gb.ss.config["burble"] = True
    try:
        labels = _labels.component_labels(A, directed=directed)
    finally:
        gb.ss.config["burble"] = prev
    out = capfd.readouterr().out
    assert "GrB_mxv" in out
    assert "generic" not in out
    assert labels.tolist() == [0, 0, 0, 3]


@pytest.mark.parametrize("name", UNDIRECTED + DIRECTED)
def test_the_other_kind_of_graph_is_refused(name):
    G = backend((nx.Graph if name in DIRECTED else nx.DiGraph)([(0, 1)]))
    with pytest.raises(nx.NetworkXNotImplemented):
        drain(getattr(nxapi, name)(G))
