import networkx as nx
import pytest

from graphblas_algorithms import Graph
from graphblas_algorithms.tests._graphs import weighted

steiner_tree = nx.approximation.steiner_tree
nan = float("nan")


PATH = nx.path_graph(4)
TWO_PARTS = nx.Graph([(0, 1), (2, 3)])


@pytest.mark.parametrize("method", [None, "mehlhorn", "kou"])
@pytest.mark.parametrize(
    ("G", "terminals"),
    [
        (PATH, [0, 2]),
        (PATH, {1, 3}),
        (PATH, [1, 1, 3]),
        (PATH, [2]),  # no edges, and so no nodes, or an error in newer versions of NetworkX
        (PATH, [2, 2]),
        (PATH, [9]),
        (TWO_PARTS, [0]),
        (TWO_PARTS, [0, 1, 2, 3]),
        (TWO_PARTS, [0, 1, 2]),
        (TWO_PARTS, [0, 1]),
        (weighted([(0, 1, 1), (1, 2, -1), (2, 3, 1)]), [0, 3]),
        (weighted([(0, 1, nan), (1, 2, 1)]), [0, 2]),
        (weighted([(0, 1, float("inf")), (1, 2, 1)]), [0, 2]),
    ],
)
def test_the_same_graph_or_error(G, terminals, method):
    results = []
    ours = Graph.from_networkx(G, weight="weight")
    for H, backend in [(G, "networkx"), (G, "graphblas"), (ours, "graphblas")]:
        try:
            T = steiner_tree(H, terminals, method=method, backend=backend)
        except (KeyError, ValueError, nx.NetworkXException) as exc:
            results.append(type(exc))
        else:
            results.append((set(T), {frozenset(edge) for edge in T.edges}))
    assert results[0] == results[1] == results[2]


def test_bad_method():
    for G in [PATH, Graph.from_networkx(PATH)]:
        with pytest.raises(ValueError, match="prim is not a valid choice"):
            steiner_tree(G, [0, 1], method="prim", backend="graphblas")


@pytest.mark.parametrize("method", ["mehlhorn", "kou"])
def test_bad_terminals(method):
    with pytest.raises(ValueError, match=r"must not be empty|fewer than 2 terminal nodes"):
        steiner_tree(PATH, [], method=method, backend="graphblas")
    with pytest.raises(nx.NodeNotFound, match="9"):
        steiner_tree(PATH, [0, 9], method=method, backend="graphblas")


def test_the_graph_keeps_its_data():
    G = nx.Graph([("a", "b", {"km": 2}), ("b", "c", {"km": 3}), ("a", "c", {"km": 9})], name="map")
    G.add_edge("c", "d", km=1)
    G.nodes["b"]["size"] = 5
    H = Graph.from_networkx(G, weight="km", node_attrs=["size"])
    for graph in [G, H]:
        T = steiner_tree(graph, ["a", "c"], weight="km", backend="graphblas")
        assert T.graph == {"name": "map"}
        assert list(T.nodes(data="size")) == [("a", None), ("b", 5), ("c", None)]
        assert sorted(T.edges(data="km")) == [("a", "b", 2), ("b", "c", 3)]
        T = steiner_tree(graph, ["a", "c"], weight=None, backend="graphblas")
        assert list(T.edges(data="km")) == [("a", "c", 9)]
