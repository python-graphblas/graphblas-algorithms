import math

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.nxapi import convert_node_labels_to_integers, relabel_nodes
from graphblas_algorithms.tests._graphs import native


@pytest.fixture(params=[nx.Graph, nx.DiGraph])
def pair(request):
    """A NetworkX graph and the same one of this package."""
    G = request.param(name="g")
    G.add_nodes_from("dbca")
    G.add_weighted_edges_from(
        [("d", "d", 9), ("d", "b", 5), ("d", "c", 2), ("b", "c", 7), ("c", "a", 3)], weight="cost"
    )
    G.nodes["d"]["color"] = "red"
    G.nodes["b"]["color"] = "blue"
    G.nodes["a"]["size"] = 1
    H = native(G, weight="cost", node_attrs=True)
    H.graph.update(G.graph)
    return G, H


def assert_same(got, expected):
    assert type(got) in {ga.Graph, ga.DiGraph}
    got = got.to_networkx()
    assert list(got.nodes(data=True)) == list(expected.nodes(data=True))
    assert got.graph == expected.graph
    assert got.is_directed() == expected.is_directed()
    assert got.adj == expected.adj


@pytest.mark.parametrize(
    "mapping",
    [
        {"d": 0, "b": (1, 2), "c": "x", "a": 2.5},
        {"d": "b", "b": "d", "absent": 1},  # two trade names
        {"a": "z"},
        {},
        {"d": "b"},  # onto a node that keeps its name
        {"b": "x", "c": "x"},  # two that have an edge
        {"d": "x", "a": "x"},  # two with a neighbor in common
        dict.fromkeys("abcd", 0),
        ord,
        lambda node: node in "ab",
    ],
)
def test_relabel_nodes(pair, mapping):
    G, H = pair
    assert_same(relabel_nodes(H, mapping), nx.relabel_nodes(G, mapping))
    assert_same(H, G)


def test_the_last_edge_gives_the_weight_however_the_matrix_is_stored():
    G = nx.DiGraph()
    G.add_nodes_from(range(4))
    G.add_weighted_edges_from([(0, 3, 5), (1, 2, 7)])
    H = native(G, weight="weight")
    H.matrix.ss.config["format"] = "by_col"  # as one of a SciPy `csc_array` is
    mapping = {0: "x", 1: "x", 2: "y", 3: "y"}
    assert_same(relabel_nodes(H, mapping), nx.relabel_nodes(G, mapping))


@pytest.mark.parametrize("label_attribute", [None, "was", "color"])
@pytest.mark.parametrize("first_label", [0, 3])
@pytest.mark.parametrize(
    "ordering", ["default", "sorted", "increasing degree", "decreasing degree"]
)
def test_convert_node_labels_to_integers(pair, first_label, ordering, label_attribute):
    G, H = pair
    args = first_label, ordering, label_attribute
    got = convert_node_labels_to_integers(H, *args)
    assert_same(got, nx.convert_node_labels_to_integers(G, *args))
    assert_same(H, G)


def test_first_label_of_8_bits(pair):
    for number in [np.int8(127), np.uint8(255)]:  # NumPy adds 4 to them in 8 bits
        labels = list(convert_node_labels_to_integers(pair[1], number))
        assert labels == [int(number) + i for i in range(4)]


def test_the_result_has_a_matrix_of_its_own(pair):
    _, H = pair
    for K in [relabel_nodes(H, {"d": 0}), convert_node_labels_to_integers(H)]:
        K.matrix[0, 0] = 100
        assert H.matrix[0, 0].get() == 9


def test_a_graph_without_weights(pair):
    G = pair[0].__class__(["ab", "bc"])
    H = pair[1].from_edges("ab", "bc")
    for mapping in [str.upper, {"a": "c"}]:
        assert_same(relabel_nodes(H, mapping), nx.relabel_nodes(G, mapping))
    assert_same(convert_node_labels_to_integers(H), nx.convert_node_labels_to_integers(G))


def test_errors(pair):
    _, H = pair
    # Through NetworkX, which has words of its own for a NotImplementedError
    with pytest.raises(nx.NetworkXError, match="never changed in place; use `copy=True`"):
        nx.relabel_nodes(H, {"d": 0}, copy=False)
    with pytest.raises(ValueError, match="None cannot be a node"):
        relabel_nodes(H, {"d": None})
    with pytest.raises(nx.NetworkXError, match="Unknown node ordering: largest"):
        convert_node_labels_to_integers(H, ordering="largest")


def test_nan_weights_are_kept():
    H = ga.Graph.from_edges("ab", "bc", [float("nan"), 2.0])
    weights = dict(relabel_nodes(H, {"a": "x"}).to_networkx().edges)
    assert math.isnan(weights["x", "b"]["weight"])
    assert weights["b", "c"] == {"weight": 2.0}
