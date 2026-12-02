"""The bipartite predicates and sets against NetworkX's own answers."""

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms import nxapi
from graphblas_algorithms.interface import Dispatcher

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")


def call(name, G, backend, *args, **kwargs):
    func = getattr(nx.bipartite, name)
    try:
        return "value", func(G, *args, backend=backend, **kwargs)
    except NotImplementedError:
        raise
    except Exception as exc:
        return "raised", type(exc), str(exc)


def same_as_networkx(name, G, *args, **kwargs):
    got = call(name, G, "graphblas", *args, **kwargs)
    want = call(name, G, "networkx", *args, **kwargs)
    assert got == want
    if got[0] == "value":
        assert type(got[1]) is type(want[1])
    return got


def automatic(name, G, *args, **kwargs):
    config = nx.config.backend_priority
    before = list(config.algos)
    config.algos = ["graphblas"]
    try:
        return call(name, G, None, *args, **kwargs)
    finally:
        config.algos = before


def plus(G, nodes=(), edges=()):
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    return G


def permuted(H, seed):
    """`H` as a backend graph whose ids are a shuffle of its node order."""
    import graphblas as gb

    import graphblas_algorithms as ga

    nodes = list(H)
    ids = np.random.default_rng(seed).permutation(len(nodes)).tolist()
    key_to_id = dict(zip(nodes, ids, strict=True))
    rows, cols = [], []
    for u, v in H.edges:
        rows.append(key_to_id[u])
        cols.append(key_to_id[v])
        if not H.is_directed() and u != v:
            rows.append(key_to_id[v])
            cols.append(key_to_id[u])
    n = len(nodes)
    A = gb.Matrix.from_coo(rows, cols, True, nrows=n, ncols=n, dtype=bool)
    G = (ga.DiGraph if H.is_directed() else ga.Graph)(A, key_to_id=key_to_id)
    assert list(G.to_networkx()) == nodes
    return G


def direct(func, *args, **kwargs):
    try:
        return "value", func(*args, **kwargs)
    except Exception as exc:
        return "raised", type(exc), str(exc)


GRAPHS = {
    "null": nx.Graph,
    "one node": lambda: nx.empty_graph(1),
    "two nodes": lambda: nx.empty_graph(2),
    "one self-loop": lambda: nx.Graph([(0, 0)]),
    "self-loop on a path": lambda: plus(nx.path_graph(4), edges=[(3, 3)]),
    "one edge": lambda: nx.path_graph(2),
    "path": lambda: nx.path_graph(6),
    "even cycle": lambda: nx.cycle_graph(6),
    "odd cycle": lambda: nx.cycle_graph(7),
    "K33": lambda: nx.complete_bipartite_graph(3, 3),
    "grid": lambda: nx.grid_2d_graph(3, 4),
    "petersen": nx.petersen_graph,
    "tree": lambda: nx.balanced_tree(2, 3),
    "path and triangle": lambda: nx.disjoint_union(nx.path_graph(3), nx.cycle_graph(3)),
    "triangle and path": lambda: nx.disjoint_union(nx.cycle_graph(3), nx.path_graph(3)),
    "paths and isolated": lambda: plus(
        nx.disjoint_union(nx.path_graph(3), nx.path_graph(2)), nodes=[9]
    ),
    "mixed keys": lambda: nx.Graph([("a", 1), (1, (2, 3)), ((2, 3), "b"), ("b", 2.5)]),
    "node order unlike ids": lambda: plus(
        nx.Graph(), nodes=[5, 3, 1, 4, 0], edges=[(1, 4), (4, 5), (3, 0)]
    ),
    "null directed": nx.DiGraph,
    "one node directed": lambda: nx.empty_graph(1, create_using=nx.DiGraph),
    "directed self-loop": lambda: nx.DiGraph([(0, 0)]),
    "directed path": lambda: nx.path_graph(4, create_using=nx.DiGraph),
    "directed path backwards": lambda: plus(
        nx.DiGraph(), nodes=[0, 1, 2, 3], edges=[(1, 0), (2, 1), (3, 2)]
    ),
    "directed into the first node": lambda: plus(
        nx.DiGraph(), nodes=[0, 1, 2], edges=[(1, 0), (1, 2)]
    ),
    "directed triangle": lambda: nx.cycle_graph(3, create_using=nx.DiGraph),
    "directed square": lambda: nx.cycle_graph(4, create_using=nx.DiGraph),
    "both ways": lambda: nx.DiGraph([(0, 1), (1, 0), (1, 2)]),
    "directed in pieces": lambda: nx.DiGraph([(0, 1), (2, 3)]),
}


@pytest.mark.parametrize("graph", list(GRAPHS))
def test_is_bipartite(graph):
    same_as_networkx("is_bipartite", GRAPHS[graph]())
    G = GRAPHS[graph]()
    assert nx.is_bipartite(G, backend="graphblas") == nx.is_bipartite(G)


@pytest.mark.parametrize("graph", list(GRAPHS))
def test_sets(graph):
    G = GRAPHS[graph]()
    same_as_networkx("sets", G)
    # With `top_nodes` NetworkX does not read the graph.
    same_as_networkx("sets", G, top_nodes=list(G)[:2])
    same_as_networkx("sets", G, top_nodes=[])


def _node_sets(G):
    nodes = list(G)
    yield []
    yield nodes
    yield nodes[::2]
    yield nodes[1::2]
    yield nodes[:3]
    yield [*nodes[:2], "not a node"]
    if nx.is_bipartite(G):
        for component in nx.connected_components(G) if not G.is_directed() else []:
            X, _ = nx.bipartite.sets(G.subgraph(component))
            yield X
        try:
            X, Y = nx.bipartite.sets(G)
            yield X
            yield Y
            yield {*X, *list(Y)[:1]}
        except nx.NetworkXException:
            pass


@pytest.mark.parametrize("graph", [g for g in GRAPHS if "directed" not in g and g != "both ways"])
def test_is_bipartite_node_set(graph):
    G = GRAPHS[graph]()
    for nodes in _node_sets(G):
        same_as_networkx("is_bipartite_node_set", G, nodes)


def test_is_bipartite_node_set_takes_components_in_node_order():
    # One component fails the test and the other cannot be colored: which NetworkX meets
    # first decides between False and its error.
    for graph in ["path and triangle", "triangle and path"]:
        G = GRAPHS[graph]()
        for nodes in [[0], [0, 1], [3], [3, 4], []]:
            same_as_networkx("is_bipartite_node_set", G, nodes)
    assert (
        call("is_bipartite_node_set", GRAPHS["path and triangle"](), "graphblas", [0])[1] is False
    )
    assert call("is_bipartite_node_set", GRAPHS["triangle and path"](), "graphblas", [4])[1:] == (
        nx.NetworkXError,
        "Graph is not bipartite.",
    )


_NODES = {
    "duplicates": lambda: [0, 0, 2],  # AmbiguousSolution
    "iterator": lambda: iter([0, 2]),  # TypeError: no len()
    "string": lambda: "ab",  # its characters
    "dict": lambda: {0: 1, 2: 3},
    "unhashable": lambda: [[0]],  # TypeError from set()
}


@pytest.mark.parametrize("nodes", list(_NODES))
def test_is_bipartite_node_set_reads_nodes_as_networkx_does(nodes):
    G = GRAPHS["path"]()
    assert call("is_bipartite_node_set", G, "graphblas", _NODES[nodes]()) == call(
        "is_bipartite_node_set", G, "networkx", _NODES[nodes]()
    )


def test_is_bipartite_node_set_of_a_directed_graph_is_left_to_networkx():
    G = GRAPHS["directed square"]()
    reason = Dispatcher.can_run("is_bipartite_node_set", (G, [0]), {})
    assert isinstance(reason, str)
    with pytest.raises(NotImplementedError) as direct:
        nxapi.bipartite.is_bipartite_node_set(G, [0])
    assert str(direct.value) == reason
    assert automatic("is_bipartite_node_set", G, [0]) == call(
        "is_bipartite_node_set", G, "networkx", [0]
    )


def test_a_graph_whose_ids_are_not_its_node_order():
    # The backend's union numbers the second graph's nodes after the first's but lists them
    # first, so the smallest id of a component is not its first node.
    G1 = nx.disjoint_union(nx.cycle_graph(3), nx.path_graph(3))
    G2 = nx.relabel_nodes(nx.path_graph(2), {0: "a", 1: "b"})
    import graphblas_algorithms as ga

    R = nxapi.union(ga.Graph.from_networkx(G2), ga.Graph.from_networkx(G1))
    H = R.to_networkx()
    for nodes in [[3], [4], [0], ["a"], []]:
        try:
            want = nx.bipartite.is_bipartite_node_set(H, nodes)
        except nx.NetworkXError as exc:
            want = str(exc)
        try:
            got = nxapi.bipartite.is_bipartite_node_set(R, nodes)
        except nx.NetworkXError as exc:
            got = str(exc)
        assert got == want, nodes
    P = nxapi.union(ga.Graph.from_networkx(G2), ga.Graph.from_networkx(nx.path_graph(1)))
    assert nxapi.bipartite.sets(P, top_nodes=["a"]) == nx.bipartite.sets(P.to_networkx(), ["a"])


@pytest.mark.parametrize("graph", list(GRAPHS))
def test_ids_not_in_node_order(graph):
    # The smallest id of a component need not be its first node, nor the first node with a
    # successor the node NetworkX colors from.
    H = GRAPHS[graph]()
    for seed in range(4):
        G = permuted(H, seed)
        assert direct(nxapi.is_bipartite, G) == direct(nx.is_bipartite, H)
        assert direct(nxapi.bipartite.sets, G) == direct(nx.bipartite.sets, H)
        if H.is_directed():
            continue
        for nodes in _node_sets(H):
            want = direct(nx.bipartite.is_bipartite_node_set, H, nodes)
            assert direct(nxapi.bipartite.is_bipartite_node_set, G, nodes) == want


@pytest.mark.parametrize("graph", list(GRAPHS))
def test_density(graph):
    G = GRAPHS[graph]()
    nodes = list(G)
    for chosen in [nodes[:1], nodes[:2], nodes[: len(nodes) // 2], nodes, [], [*nodes[:1]] * 2]:
        same_as_networkx("density", G, chosen)


def test_density_reads_only_the_size_of_nodes():
    G = GRAPHS["K33"]()
    for nodes in [[0, 1, 2], [0, 0, 0], ["x", "y", "z"], range(3), "abc"]:
        same_as_networkx("density", G, nodes)
    same_as_networkx("density", G, iter([0, 1, 2]))  # TypeError: no len()


def test_multigraphs_are_left_to_networkx():
    G = nx.MultiGraph([(0, 1), (0, 1)])
    assert isinstance(Dispatcher.can_run("is_bipartite", (G,), {}), str)
    assert automatic("is_bipartite", G) == ("value", True)


@pytest.mark.parametrize("directed", [False, True])
def test_random_graphs(directed):
    rng = np.random.default_rng(11)
    for trial in range(80):
        n = int(rng.integers(1, 14))
        if trial % 2:
            # A random two-colored graph, sometimes with one edge inside a color.
            colors = rng.integers(0, 2, n)
            pairs = [(u, v) for u in range(n) for v in range(n) if u < v and colors[u] != colors[v]]
            keep = rng.random(len(pairs)) < 0.4
            G = nx.DiGraph() if directed else nx.Graph()
            G.add_nodes_from(rng.permutation(n).tolist())
            G.add_edges_from(
                p if rng.random() < 0.5 else p[::-1] for p, k in zip(pairs, keep, strict=True) if k
            )
            if trial % 3 == 0 and n > 2:
                same = [u for u in range(n) if colors[u] == colors[0]]
                if len(same) > 1:
                    G.add_edge(same[0], same[1])
        else:
            G = nx.gnm_random_graph(n, int(rng.integers(0, n + 2)), seed=trial, directed=directed)
        same_as_networkx("is_bipartite", G)
        same_as_networkx("sets", G)
        if not directed:
            for nodes in _node_sets(G):
                same_as_networkx("is_bipartite_node_set", G, nodes)
        same_as_networkx("density", G, list(G)[: n // 2])
