"""Setting, reading and carrying the attributes of a backend graph's nodes."""

import copy
import pickle

import networkx as nx
import pytest

from graphblas_algorithms.classes import DiGraph, Graph
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.interface import Dispatcher
from graphblas_algorithms.tests._graphs import native


@pytest.fixture(params=[nx.Graph, nx.DiGraph])
def pair(request):
    """The same graph from NetworkX and from this backend, with node attributes."""
    G = request.param([(0, 1), (1, 2), ("a", 2)])
    G.add_node(0, color="red", tags=["x"])
    G.add_node("a", color=None)
    return G, native(G)


CALLS = {
    "one attribute": lambda G: nx.set_node_attributes(G, {0: 1, 2: 2.5, "absent": 3}, "size"),
    "over another": lambda G: nx.set_node_attributes(G, {0: "blue", 1: "green"}, "color"),
    "constant": lambda G: nx.set_node_attributes(G, "all", "color"),
    "dicts": lambda G: nx.set_node_attributes(G, {0: {"size": 1, "color": 2}, "absent": {"z": 1}}),
    "remove": lambda G: nx.remove_node_attributes(G, "color", "absent"),
    "remove some": lambda G: nx.remove_node_attributes(G, "color", nbunch=[0, "absent"]),
    "a result": lambda G: nx.set_node_attributes(G, nx.degree_centrality(G), "centrality"),
}


@pytest.mark.parametrize("name", CALLS)
def test_set_and_remove(pair, name):
    G, H = pair
    assert CALLS[name](G) is CALLS[name](H) is None
    assert dict(G.nodes(data=True)) == dict(H.nodes(data=True))
    assert dict(G.nodes(data="color")) == dict(H.nodes(data="color"))
    for args in [("color",), ("size",), ("size", 0)]:
        assert nx.get_node_attributes(G, *args) == nx.get_node_attributes(H, *args)
    assert nx.utils.graphs_equal(H.to_networkx(), G)
    assert nx.utils.graphs_equal(type(G)(H), G)


def test_every_attribute_is_removed_from_the_nodes_of_an_iterator(pair):
    _, H = pair
    nx.remove_node_attributes(H, "color", "tags", nbunch=iter([0, 1]))
    assert dict(H.nodes(data=True)) == {0: {}, 1: {}, 2: {}, "a": {"color": None}}


def test_a_networkx_graph_is_not_changed_through_a_copy():
    G = nx.path_graph(3)
    with pytest.raises(NotImplementedError):
        nx.set_node_attributes(G, 1, "size", backend="graphblas")
    with nx.config(backend_priority=["graphblas"]):
        nx.set_node_attributes(G, 1, "size")
    assert nx.get_node_attributes(G, "size") == {0: 1, 1: 1, 2: 1}


def test_nodes_are_read_only_and_say_how_to_change_them(pair):
    _, H = pair
    with pytest.raises(TypeError, match="set_node_attributes"):
        H.nodes[1]["color"] = "red"


def test_a_conversion_reads_what_it_is_asked_for(pair):
    G, _ = pair
    cls = DiGraph if G.is_directed() else Graph
    colors = {0: "red", "a": None}
    assert cls.from_networkx(G, node_attrs=())._node_attrs == {}
    names = iter(["color", "absent"])
    assert cls.from_networkx(G, node_attrs=names)._node_attrs == {"color": colors}
    assert cls.from_networkx(G, node_attrs="color")._node_attrs == {"color": colors}
    H = Dispatcher.convert_from_nx(G, node_attrs={"color": None})
    assert H._node_attrs == {"color": colors}
    assert Dispatcher.convert_from_nx(G)._node_attrs == {}


def test_results_are_apart_from_the_graph(pair):
    G, H = pair
    results = [H.subgraph([0, "a"]), pickle.loads(pickle.dumps(H)), copy.deepcopy(H)]  # noqa: S301
    expected = [G.subgraph([0, "a"]), G, G]
    if G.is_directed():
        results += [H.reverse(), H.to_undirected()]
        expected += [G.reverse(), G.to_undirected()]
        H.reverse().nodes[0]["tags"].append("y")
    for K, want in zip(results, expected, strict=True):
        assert dict(K.nodes(data=True)) == dict(want.nodes(data=True))
        nx.set_node_attributes(K, "changed", "color")
    assert dict(H.nodes(data=True)) == dict(G.nodes(data=True))


def test_the_unweighted_form_of_a_graph_sees_later_changes():
    """It is cached on the graph, and is what a wrapper gets."""
    H = Graph.from_networkx(nx.path_graph(3))
    H = Graph(H.matrix.dup(float))
    structure = to_graph(H)
    assert structure is not H
    nx.set_node_attributes(H, 1, "size")
    assert to_graph(H) is structure
    assert nx.get_node_attributes(structure, "size") == {0: 1, 1: 1, 2: 1}
