"""NetworkX's functions that turn a graph into something else, or into a view of it."""

import inspect
import pickle

import networkx as nx
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.interface import Dispatcher

each_class = pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])


def _graphs(cls):
    """The same graph of NetworkX and of ours."""
    G = cls()
    G.add_nodes_from("abcde")
    G.add_weighted_edges_from([("b", "a", 2), ("a", "c", 3), ("c", "c", 4), ("d", "b", 5)])
    if G.is_directed():
        G.add_edge("a", "b", weight=2)
    nx.set_node_attributes(G, {"a": "red", "d": "blue"}, "colour")
    ours = ga.DiGraph if G.is_directed() else ga.Graph
    return G, ours.from_networkx(G, weight="weight", node_attrs=["colour"])


def _same(result, expected):
    assert type(result) is (ga.DiGraph if expected.is_directed() else ga.Graph)
    assert nx.utils.graphs_equal(result.to_networkx(), type(expected)(expected))


@each_class
@pytest.mark.parametrize("nodes", [None, ["c", "a", "e"]])
def test_edges_and_neighbors_in_lists(cls, nodes):
    G, H = _graphs(cls)
    lists = nx.to_dict_of_lists(H, nodes)
    expected = nx.to_dict_of_lists(G, nodes)
    assert {node: sorted(nbrs) for node, nbrs in lists.items()} == {
        node: sorted(nbrs) for node, nbrs in expected.items()
    }
    ours, theirs = nx.to_edgelist(H, nodes), nx.to_edgelist(G, nodes)
    assert type(ours) is type(theirs)
    assert nx.utils.edges_equal(ours, theirs, directed=G.is_directed())
    with pytest.raises(nx.NetworkXError, match="The node z is not in the"):
        nx.to_dict_of_lists(H, ["z"])
    for name in ["to_dict_of_lists", "to_edgelist"]:  # not worth a conversion
        assert Dispatcher.should_run(name, (G,), {}) is not True


@each_class
def test_with_and_without_directions(cls):
    G, H = _graphs(cls)
    for result, expected in [
        (nx.to_directed(H), nx.to_directed(G)),
        (H.to_directed(), G.to_directed()),
        (nx.to_undirected(H), nx.to_undirected(G)),
        (H.to_undirected(), G.to_undirected()),
    ]:
        _same(result, expected)
        assert result.matrix is not H.matrix
        nx.set_node_attributes(result, "green", "colour")
        assert H.nodes["a"] == {"colour": "red"}


@each_class
def test_copy(cls):
    G, H = _graphs(cls)
    G.graph["list"] = H.graph["list"] = [1]
    H.get_property("AT")
    assert H._cache
    for copy, expected in [
        (H.copy(), G.copy()),
        (H.copy(as_view=True), G.copy(as_view=True)),
        (H.subgraph("abc").copy(), G.subgraph("abc").copy()),
        (nx.induced_subgraph(H, "abc").copy(), nx.induced_subgraph(G, "abc").copy()),
        (nx.freeze(H.copy()).copy(), G.copy()),
    ]:
        assert not copy._cache
        _same(copy, expected)
        assert copy._weight == "weight"
        assert copy.graph["list"] is H.graph["list"]
        assert not nx.is_frozen(copy)
        copy.matrix << copy.matrix.apply("plus", right=1)
        copy.graph["new"] = 1
        nx.set_node_attributes(copy, "green", "colour")
        nx.set_node_attributes(copy, 1, "size")
    _same(H, G)
    with pytest.raises(AttributeError, match="cannot be changed, so it has no `add_edge`"):
        H.copy().add_edge("a", "e")


def test_an_undirected_view_has_one_weight_for_an_edge():
    G = ga.DiGraph.from_edges("aab", "bca", [1, 5, 2])
    with pytest.raises(NotImplementedError, match="which picks one"):
        nx.to_undirected(G)
    assert G.to_undirected()["a"]["b"] == {"weight": 2}
    assert nx.to_undirected(ga.DiGraph(G.matrix, weight=None)).number_of_edges() == 2


@each_class
def test_views_of_a_part_are_new_graphs(cls):
    G, H = _graphs(cls)
    edges = [("a", "b"), ("c", "c")]
    for view in [
        lambda G: nx.induced_subgraph(G, ["a", "b", "e", "z"]),
        lambda G: nx.edge_subgraph(G, edges),
        lambda G: G.edge_subgraph(edges),
        lambda G: nx.edge_subgraph(G, []),
        lambda G: nx.restricted_view(G, ["d"], edges),
        lambda G: nx.subgraph_view(G, filter_node=lambda node: node != "b"),
        lambda G: nx.subgraph_view(G, filter_edge=lambda u, v: G[u][v]["weight"] > 2),
        lambda G: nx.induced_subgraph(nx.induced_subgraph(G, "abc"), "bcd"),
    ]:
        result = view(H)
        _same(result, view(G))
        assert nx.is_frozen(result)
        _same(pickle.loads(pickle.dumps(result)), view(G))  # noqa: S301
    assert H.number_of_edges() == G.number_of_edges()


def test_views_that_cannot_be_made():
    _, H = _graphs(nx.DiGraph)
    for view in [nx.reverse_view, nx.graphviews.generic_graph_view]:
        with pytest.raises(NotImplementedError, match="`reverse`, `to_directed` and"):
            view(H)
    with pytest.raises(AttributeError, match=r"G\.matrix"):
        H._adj = {}


def test_the_signatures_name_the_default():
    for function in (ga.Graph, ga.Graph.to_networkx):
        assert "=AUTO" in str(inspect.signature(function))
