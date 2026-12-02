"""transitive_closure, transitive_closure_dag and transitive_reduction against NetworkX.

The edges, their data and the nodes must be NetworkX's exactly; only the order of each node's
neighbors may differ. Each call is made by name with `backend="graphblas"` and with this backend
first in NetworkX's priority, where a decline must reach NetworkX's own answer.
"""

from contextlib import contextmanager

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms.interface import Dispatcher
from graphblas_algorithms.nxapi import dag

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

NAMES = ["transitive_closure", "transitive_closure_dag", "transitive_reduction"]
REFLEXIVE = [False, True, None]


@contextmanager
def graphblas_first():
    """Put this backend first for graph-returning names; a decline goes to NetworkX."""
    config = nx.config
    saved = list(config.backend_priority.generators), config.fallback_to_nx
    config.backend_priority.generators = ["graphblas"]
    config.fallback_to_nx = False
    try:
        yield
    finally:
        config.backend_priority.generators, config.fallback_to_nx = saved


def assert_same_graph(got, expected):
    """The same class, nodes in the same order, and the same data everywhere."""
    assert type(got) is type(expected)
    assert list(got) == list(expected)
    assert got.graph == expected.graph
    assert got._node == expected._node
    assert got._adj == expected._adj
    if expected.is_directed():
        assert got._pred == expected._pred
        assert all(got._succ[u][v] is got._pred[v][u] for u, v in got.edges)
    else:
        assert all(got._adj[u][v] is got._adj[v][u] for u, v in got.edges)


def served(name, G, *args, **kwargs):
    """`name` by this backend, both ways, checked to agree; NetworkX's answer last."""
    func = getattr(nx, name)
    expected = func(G, *args, **kwargs)
    got = func(G, *args, backend="graphblas", **kwargs)
    assert_same_graph(got, expected)
    G.__networkx_cache__.clear()
    with graphblas_first():
        assert_same_graph(func(G, *args, **kwargs), expected)
    return got, expected


def _relabeled(G, rng, labels):
    nodes = rng.permutation(len(G)).tolist()
    if labels == "str":
        mapping = {node: f"n{node}" for node in nodes}
    elif labels == "tuple":
        mapping = {node: (node % 3, node) for node in nodes}
    else:
        mapping = {node: node for node in nodes}
    # Nodes first, in a shuffled order, then the edges in a shuffled order of their own.
    H = G.__class__()
    H.graph.update(G.graph)
    H.add_nodes_from(mapping[node] for node in nodes)
    edges = list(G.edges(data=True))
    H.add_edges_from(
        (mapping[u], mapping[v], data)
        for u, v, data in (edges[i] for i in rng.permutation(len(edges)).tolist())
    )
    return H


def random_graph(seed, *, directed, acyclic=False):
    """A small random graph: sparse or dense, maybe weighted, with self-loops unless acyclic."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(0, 25))
    p = float(rng.choice([0.03, 0.08, 0.15, 0.3]))
    G = nx.gnp_random_graph(n, p, seed=seed, directed=directed and not acyclic)
    if acyclic:
        G = nx.DiGraph(G.edges)  # an undirected gnp edge has u < v
        G.add_nodes_from(range(n))
    elif n and rng.random() < 0.5:
        loops = rng.choice(n, size=int(rng.integers(1, max(1, n // 4) + 1)), replace=False)
        G.add_edges_from((v, v) for v in loops.tolist())
    weights = rng.choice(["none", "int", "float"])
    for _u, _v, data in G.edges(data=True):
        if weights == "int":
            data["weight"] = int(rng.integers(-5, 10))
        elif weights == "float":
            data["weight"] = float(rng.uniform(-1, 3))
    if rng.random() < 0.5:
        G.graph["name"] = f"g{seed}"
    return _relabeled(G, rng, rng.choice(["int", "str", "tuple"]))


@pytest.mark.parametrize("seed", range(110))
@pytest.mark.parametrize("directed", [True, False], ids=["directed", "undirected"])
def test_transitive_closure_of_a_random_graph(seed, directed):
    G = random_graph(seed, directed=directed)
    for reflexive in REFLEXIVE:
        served("transitive_closure", G, reflexive=reflexive)


@pytest.mark.parametrize("seed", range(110))
def test_the_closure_and_reduction_of_a_random_dag(seed):
    G = random_graph(1000 + seed, directed=True, acyclic=True)
    served("transitive_closure_dag", G)
    served("transitive_closure_dag", G, list(nx.topological_sort(G)))
    served("transitive_closure_dag", G, topo_order=tuple(nx.topological_sort(G)))
    served("transitive_reduction", G)
    for reflexive in REFLEXIVE:
        served("transitive_closure", G, reflexive=reflexive)


@pytest.mark.parametrize(
    "build",
    [
        lambda: nx.path_graph(300, create_using=nx.DiGraph),
        lambda: nx.balanced_tree(3, 5, create_using=nx.DiGraph),
        lambda: nx.gn_graph(400, seed=1),
        lambda: nx.DiGraph(nx.complete_graph(30)),
        lambda: nx.cycle_graph(50, create_using=nx.DiGraph),
        lambda: nx.path_graph(200),
        lambda: nx.disjoint_union(nx.complete_graph(20), nx.cycle_graph(30)),
    ],
    ids=["path", "tree", "gn", "complete", "cycle", "undirected path", "undirected pieces"],
)
def test_transitive_closure_of_a_larger_graph(build):
    G = build()
    for reflexive in REFLEXIVE:
        served("transitive_closure", G, reflexive=reflexive)
    if G.is_directed() and nx.is_directed_acyclic_graph(G):
        served("transitive_closure_dag", G)
        served("transitive_reduction", G)


@pytest.mark.parametrize(
    "G",
    [
        nx.DiGraph([(0, 1)]),
        nx.Graph([(0, 1)]),
        nx.DiGraph([(0, 0)]),
        nx.Graph([(0, 0)]),
        nx.empty_graph(3, create_using=nx.DiGraph),
        nx.empty_graph(3),
    ],
    ids=["edge", "undirected edge", "self-loop", "undirected self-loop", "no edges", "undirected"],
)
def test_a_tiny_graph(G):
    for reflexive in REFLEXIVE:
        served("transitive_closure", G, reflexive=reflexive)
    if G.is_directed() and nx.is_directed_acyclic_graph(G):
        served("transitive_closure_dag", G)
        served("transitive_reduction", G)


def test_a_cycle_gives_each_node_on_it_a_self_loop():
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3), (4, 4)])
    G.add_node(5)
    got, _ = served("transitive_closure", G)
    assert sorted(v for v in got if got.has_edge(v, v)) == [0, 1, 2, 4]
    got, _ = served("transitive_closure", G, reflexive=None)
    assert sorted(v for v in got if got.has_edge(v, v)) == [4]  # the graph's own
    got, _ = served("transitive_closure", G, reflexive=True)
    assert all(got.has_edge(v, v) for v in got)


def test_an_undirected_graph_gains_no_self_loop_but_its_own_unless_reflexive():
    G = nx.Graph([(0, 1), (1, 2), (3, 3)])
    G.add_node(4)
    for reflexive in [False, None]:
        got, _ = served("transitive_closure", G, reflexive=reflexive)
        assert [v for v in got if got.has_edge(v, v)] == [3]
    got, _ = served("transitive_closure", G, reflexive=True)
    assert all(got.has_edge(v, v) for v in got)


def test_the_edges_a_graph_has_keep_their_data_and_the_new_ones_have_none():
    G = nx.DiGraph()
    G.add_edge(0, 1, weight=7)
    G.add_edge(1, 2, weight=2.5)
    G.add_edge(2, 2, weight=-1)
    G.graph.update({"name": "g", "extra": [1, 2]})
    for name in ["transitive_closure", "transitive_closure_dag"]:
        if name == "transitive_closure_dag":
            G.remove_edge(2, 2)
        got, _ = served(name, G)
        assert got[0][1] == {"weight": 7.0}
        assert got[0][2] == {}
        assert got.graph == {"name": "g", "extra": [1, 2]}
        assert got.graph["extra"] is G.graph["extra"]  # copied as NetworkX copies it: shallow


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        ([1, 2], [1, 2]),
        ([1.0, 2.5], [1.0, 2.5]),
        ([True, False], [True, False]),
        ([1, 2.5], [1.0, 2.5]),
    ],
    ids=["int", "float", "bool", "int and float"],
)
def test_the_weights_come_back_in_the_one_type_their_matrix_holds(weights, expected):
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, weights[0]), (1, 2, weights[1])])
    H = nx.transitive_closure(G, backend="graphblas")
    got = [H[u][v]["weight"] for u, v in [(0, 1), (1, 2)]]
    assert got == expected
    assert [type(w) for w in got] == [type(w) for w in expected]
    assert H[0][2] == {}


def test_the_reduction_keeps_the_nodes_and_none_of_the_data():
    G = nx.DiGraph([(0, 1, {"weight": 3}), (1, 2, {"weight": 4}), (0, 2, {"weight": 5})])
    G.add_node(3, colour="red")
    G.graph["name"] = "g"
    got, _ = served("transitive_reduction", G)
    assert type(got) is nx.DiGraph
    assert list(got.nodes(data=True)) == [(0, {}), (1, {}), (2, {}), (3, {})]
    assert sorted(got.edges(data=True)) == [(0, 1, {}), (1, 2, {})]
    assert got.graph == {}


@pytest.mark.parametrize("name", ["transitive_closure", "transitive_closure_dag"])
@pytest.mark.parametrize("data", ["node", "two edge attributes", "bare and weighted"])
def test_data_a_closure_cannot_carry_is_left_to_networkx(name, data):
    G = nx.DiGraph([(0, 1, {"weight": 1.5}), (1, 2, {"weight": 2.5})])
    if data == "node":
        G.nodes[0]["colour"] = "red"
    elif data == "two edge attributes":
        G[0][1]["colour"] = "red"
    else:
        G.add_edge(2, 3)
    assert isinstance(Dispatcher.can_run(name, (G,), {}), str)
    expected = getattr(nx, name)(G)
    with graphblas_first():
        got = getattr(nx, name)(G)
    assert_same_graph(got, expected)


@pytest.mark.parametrize("value", [1, 0, 1.0, np.True_, np.False_])
def test_a_reflexive_that_only_equals_a_bool_adds_no_edge(value):
    """NetworkX accepts it, as it is in {None, True, False}, and then matches no branch."""
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    got, expected = served("transitive_closure", G, reflexive=value)
    assert sorted(got.edges) == sorted(G.edges)


@pytest.mark.parametrize("value", ["yes", 2, (True,)])
def test_a_reflexive_of_another_value_raises_as_in_networkx(value):
    G = nx.DiGraph([(0, 1)])
    for backend in ["networkx", "graphblas"]:
        with pytest.raises(nx.NetworkXError, match="Incorrect value for the parameter"):
            nx.transitive_closure(G, reflexive=value, backend=backend)


def test_an_unhashable_reflexive_raises_type_error_as_in_networkx():
    G = nx.DiGraph([(0, 1)])
    for backend in ["networkx", "graphblas"]:
        with pytest.raises(TypeError):
            nx.transitive_closure(G, reflexive=[True], backend=backend)


@pytest.mark.parametrize(
    "G",
    [nx.DiGraph([(0, 1), (1, 2), (2, 0)]), nx.DiGraph([(0, 1), (1, 1)])],
    ids=["cycle", "self-loop"],
)
def test_the_dag_names_raise_on_a_cycle_as_networkx_does(G):
    for backend in ["networkx", "graphblas"]:
        with pytest.raises(nx.NetworkXUnfeasible, match="Graph contains a cycle"):
            nx.transitive_closure_dag(G, backend=backend)
        with pytest.raises(nx.NetworkXError, match="Directed Acyclic Graph required"):
            nx.transitive_reduction(G, backend=backend)
    with pytest.raises(nx.NetworkXUnfeasible, match="Graph contains a cycle"):
        dag.transitive_closure_dag(G)
    with pytest.raises(nx.NetworkXError, match="Directed Acyclic Graph required"):
        dag.transitive_reduction(G)


@pytest.mark.parametrize("name", ["transitive_closure_dag", "transitive_reduction"])
def test_the_dag_names_refuse_an_undirected_graph(name):
    G = nx.path_graph(3)
    for backend in ["networkx", "graphblas"]:
        with pytest.raises(nx.NetworkXNotImplemented):
            getattr(nx, name)(G, backend=backend)
    with pytest.raises(nx.NetworkXNotImplemented):
        getattr(dag, name)(G)


def test_the_null_graph():
    for G in [nx.Graph(), nx.DiGraph()]:
        for reflexive in REFLEXIVE:
            served("transitive_closure", G, reflexive=reflexive)
    served("transitive_closure_dag", nx.DiGraph())
    served("transitive_reduction", nx.DiGraph())


# Orders NetworkX follows as given, with an answer that is not the closure, or an error.
OTHER_ORDERS = {
    "reversed": lambda order: order[::-1],
    "partial": lambda order: order[:2],
    "empty": lambda order: [],
    "repeated": lambda order: [*order, order[0]],
    "a node in place of another": lambda order: [order[1], *order[1:]],
    "a node not in the graph": lambda order: [*order, "missing"],
    "an unhashable node": lambda order: [*order[:-1], [order[-1]]],
    "an iterator": iter,
}


@pytest.mark.parametrize("other", OTHER_ORDERS)
def test_a_topo_order_that_is_not_one_is_left_to_networkx(other):
    G = nx.DiGraph([(0, 1), (1, 2), (2, 3), (0, 4)])
    order = list(nx.topological_sort(G))
    try:
        expected = nx.transitive_closure_dag(G, OTHER_ORDERS[other](order))
    except Exception as exc:
        expected = exc
    with pytest.raises(NotImplementedError):
        nx.transitive_closure_dag(G, OTHER_ORDERS[other](order), backend="graphblas")
    with graphblas_first():
        if isinstance(expected, Exception):
            with pytest.raises(type(expected)):
                nx.transitive_closure_dag(G, OTHER_ORDERS[other](order))
        else:
            assert_same_graph(nx.transitive_closure_dag(G, OTHER_ORDERS[other](order)), expected)


def test_networkx_does_not_check_a_given_topo_order_for_a_cycle():
    """With an order given NetworkX answers a graph with a cycle; no order of it is valid."""
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    expected = nx.transitive_closure_dag(G, [0, 1, 2])
    with pytest.raises(NotImplementedError):
        nx.transitive_closure_dag(G, [0, 1, 2], backend="graphblas")
    with graphblas_first():
        assert_same_graph(nx.transitive_closure_dag(G, [0, 1, 2]), expected)


def test_a_topo_order_other_than_a_list_or_tuple_is_declined_before_converting():
    G = nx.DiGraph([(0, 1)])
    assert isinstance(Dispatcher.can_run("transitive_closure_dag", (G, iter([0, 1])), {}), str)
    assert Dispatcher.can_run("transitive_closure_dag", (G, [0, 1]), {}) is True
    assert Dispatcher.can_run("transitive_closure_dag", (G,), {"topo_order": (0, 1)}) is True


@pytest.mark.parametrize(
    ("name", "G", "pairs"),
    [
        ("transitive_closure", nx.path_graph(4, create_using=nx.DiGraph), 6),
        ("transitive_closure_dag", nx.path_graph(4, create_using=nx.DiGraph), 6),
        # Undirected: each pair counts both ways, and each node with itself.
        ("transitive_closure", nx.path_graph(4), 16),
    ],
    ids=["directed", "dag", "undirected"],
)
def test_a_closure_past_the_bound_is_left_to_networkx(monkeypatch, name, G, pairs):
    func = getattr(nx, name)
    expected = func(G)
    monkeypatch.setattr(dag, "_MOST_CLOSURE_EDGES", pairs)
    assert_same_graph(func(G, backend="graphblas"), expected)
    monkeypatch.setattr(dag, "_MOST_CLOSURE_EDGES", pairs - 1)
    with pytest.raises(NotImplementedError) as info:
        func(G, backend="graphblas")
    assert "past the bound" in str(info.value.__cause__)
    with graphblas_first():
        assert_same_graph(func(G), expected)


@pytest.mark.parametrize("blocks", [1, 5])
def test_the_bound_counts_each_pair_reached(monkeypatch, blocks):
    """A complete digraph reaches every pair, each node itself included, over all the blocks."""
    from graphblas_algorithms.algorithms import dag as kernels
    from graphblas_algorithms.classes import DiGraph

    monkeypatch.setattr(kernels, "_BLOCK_SLOTS", 50 * 50 // blocks)
    G = DiGraph.from_networkx(nx.complete_graph(50, create_using=nx.DiGraph))
    assert len(kernels._blocks(G._A, 1)) == blocks
    assert kernels.transitive_closure(G, limit=50 * 50 - 1) is None
    assert kernels.transitive_closure(G, limit=50 * 50).nvals == 50 * 50


def test_a_walk_in_several_blocks(monkeypatch):
    """More sources than one block holds; each block's rows land in their own place."""
    from graphblas_algorithms.algorithms import dag as kernels
    from graphblas_algorithms.classes import DiGraph

    monkeypatch.setattr(kernels, "_BLOCK_SLOTS", 7 * 60)
    G = nx.gn_graph(60, seed=3)
    G.add_edges_from([(0, 59), (59, 30)])  # a cycle through the root
    assert len(kernels._blocks(DiGraph.from_networkx(G)._A, 1)) == 9
    for reflexive in REFLEXIVE:
        served("transitive_closure", G, reflexive=reflexive)
    D = nx.DiGraph(nx.gnp_random_graph(60, 0.1, seed=4).edges)
    D.add_nodes_from(range(60))
    assert len(kernels._blocks(DiGraph.from_networkx(D)._A, 2)) > 2
    served("transitive_closure_dag", D)
    served("transitive_reduction", D)


def test_a_node_with_one_out_edge_is_not_walked_from_for_the_reduction():
    """Its edge is the only way to its head, so it stays; a tree is its own reduction."""
    from graphblas_algorithms.algorithms import dag as kernels
    from graphblas_algorithms.classes import DiGraph

    G = nx.gn_graph(200, seed=5)
    assert kernels._blocks(DiGraph.from_networkx(G)._A, 2) == []
    got, _ = served("transitive_reduction", G)
    assert sorted(got.edges) == sorted(G.edges)


def test_the_result_is_an_ordinary_networkx_graph():
    G = nx.DiGraph([(0, 1), (1, 2)])
    got = nx.transitive_closure(G, backend="graphblas")
    got.add_edge(2, 3)
    got.remove_edge(0, 2)
    got[0][1]["colour"] = "red"
    assert got.pred[1][0] == {"colour": "red"}
    assert sorted(got.edges) == [(0, 1), (1, 2), (2, 3)]
    assert sorted(got.in_degree) == [(0, 0), (1, 1), (2, 1), (3, 1)]
    assert nx.utils.graphs_equal(got.copy(), got)
    U = nx.transitive_closure(nx.path_graph(3), backend="graphblas")
    U[0][2]["colour"] = "blue"
    assert U[2][0] == {"colour": "blue"}
