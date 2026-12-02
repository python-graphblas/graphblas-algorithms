import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

NAMES = ["is_tree", "is_forest", "is_arborescence", "is_branching"]


def _outcome(func, G, **kwargs):
    """The answer, or the exception's type and message."""
    try:
        return func(G, **kwargs)
    except Exception as exc:
        return type(exc), str(exc)


def _with_isolated(edges, *nodes):
    def make(cls):
        G = cls(edges)
        G.add_nodes_from(nodes)
        return G

    return make


# Each shape is built both undirected and directed, edges as listed.
SHAPES = {
    "null": _with_isolated([]),
    "one node": _with_isolated([], 0),
    "one node with a self-loop": _with_isolated([(0, 0)]),
    "one edge": _with_isolated([(0, 1)]),
    "two isolated nodes": _with_isolated([], 0, 1),
    "path": _with_isolated([(0, 1), (1, 2), (2, 3)]),
    "path, edges pointing in": _with_isolated([(1, 0), (2, 1), (3, 2)]),
    "out-star": _with_isolated([(0, 1), (0, 2), (0, 3)]),
    "in-star": _with_isolated([(1, 0), (2, 0), (3, 0)]),
    "two in, one node": _with_isolated([(0, 2), (1, 2), (2, 3)]),
    "cycle": _with_isolated([(0, 1), (1, 2), (2, 0)]),
    "triangle with a tail": _with_isolated([(0, 1), (1, 2), (2, 0), (2, 3)]),
    "both ways on one pair": _with_isolated([(0, 1), (1, 0)]),
    "tree and a self-loop": _with_isolated([(0, 1), (1, 2), (2, 2)]),
    "tree and an isolated node": _with_isolated([(0, 1), (1, 2)], 9),
    "two trees": _with_isolated([(0, 1), (1, 2), (3, 4)]),
    "two trees and a cycle": _with_isolated([(0, 1), (3, 4), (5, 6), (6, 7), (7, 5)]),
    "tree and a cycle, edges n - 1": _with_isolated([(0, 1), (2, 3), (3, 4), (4, 2)]),
    "mixed keys": _with_isolated([("a", 1), (1, (2, "b")), ((2, "b"), 3.5)], "c"),
    "mixed keys, two in": _with_isolated([("a", 1), ((2, "b"), 1)], 3.5),
}


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize("shape", SHAPES)
def test_recognition_follows_networkx(shape, cls, name):
    func = getattr(nx, name)
    expected = _outcome(func, SHAPES[shape](cls))
    assert _outcome(func, SHAPES[shape](cls), backend="graphblas") == expected


def _random_cases(count, seed):
    """Random trees, and each with an edge added, removed, or turned round."""
    rng = np.random.default_rng(seed)
    for _ in range(count):
        n = int(rng.integers(1, 41))
        labels = rng.permutation(n).tolist()
        edges = [(labels[int(rng.integers(i))], labels[i]) for i in range(1, n)]
        change = rng.choice(["none", "add", "remove", "reverse", "loop"])
        if change == "add":
            edges.append((labels[int(rng.integers(n))], labels[int(rng.integers(n))]))
        elif change == "remove" and edges:
            edges.pop(int(rng.integers(len(edges))))
        elif change == "reverse" and edges:
            u, v = edges.pop(int(rng.integers(len(edges))))
            edges.append((v, u))
        elif change == "loop":
            u = labels[int(rng.integers(n))]
            edges.append((u, u))
        yield rng.permutation(labels).tolist(), edges


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
def test_random_graphs_near_a_tree_follow_networkx(cls, name):
    func = getattr(nx, name)
    for nodes, edges in _random_cases(200, seed=18):
        G = cls()
        G.add_nodes_from(nodes)
        G.add_edges_from(edges)
        expected = _outcome(func, G)
        assert _outcome(func, G, backend="graphblas") == expected, (nodes, edges)


@pytest.mark.parametrize("name", ["is_tree", "is_forest"])
def test_weights_are_ignored(name):
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, -1.5), (1, 2, 0), (2, 3, 7)])
    func = getattr(nx, name)
    assert func(G, backend="graphblas") is func(G) is True
    G.add_edge(3, 0, weight=2)
    assert func(G, backend="graphblas") is func(G) is False


@pytest.mark.parametrize(
    ("name", "cls"), [("is_tree", nx.MultiGraph), ("is_branching", nx.MultiDiGraph)]
)
def test_multigraphs_are_left_to_networkx(name, cls):
    """A parallel edge is one more edge to NetworkX, which a matrix entry cannot hold."""
    G = cls([(0, 1), (0, 1), (1, 2)])
    func = getattr(nx, name)
    with pytest.raises(NotImplementedError, match="not implemented by 'graphblas' backend"):
        func(G, backend="graphblas")
    assert func(G) is False


@pytest.mark.parametrize("name", NAMES)
def test_the_backend_graph_answers(name):
    """A graph already held by the backend, with no NetworkX graph behind it."""
    T = nx.balanced_tree(2, 4, create_using=nx.DiGraph)
    assert getattr(nxapi, name)(ga.DiGraph.from_networkx(T)) is True
    if name in {"is_tree", "is_forest"}:
        assert getattr(nxapi, name)(ga.Graph.from_networkx(T.to_undirected())) is True
    with pytest.raises(nx.NetworkXPointlessConcept, match=r"G has no nodes\."):
        getattr(nxapi, name)(ga.DiGraph.from_networkx(nx.DiGraph()))
