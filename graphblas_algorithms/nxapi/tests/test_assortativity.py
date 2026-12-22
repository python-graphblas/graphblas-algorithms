import math
from collections import Counter
from collections.abc import Mapping

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.interface import Dispatcher

KINDS = ["in", "out", "in+out"]


def compare(func, G, **kwargs):
    """Check `func` against NetworkX, for all of `G`, for some of its nodes, and for none."""
    for nodes in [None, [3, 1, 4, 99], []]:
        expected = func(G, nodes=nodes, **kwargs, backend="networkx")
        result = func(G, nodes=nodes, **kwargs, backend="graphblas")
        if func not in {nx.attribute_mixing_dict, nx.degree_mixing_dict}:
            expected = pytest.approx(expected, nan_ok=True)
        assert (dict(result) if isinstance(result, Mapping) else result) == expected


@pytest.fixture(params=[False, True], ids=["undirected", "directed"])
def G(request):
    G = nx.gnp_random_graph(12, 0.25, seed=2, directed=request.param)
    G.add_edges_from([(0, 0), (3, 3)])
    G.add_node(12)
    rng = np.random.default_rng(1)
    for _, _, attrs in G.edges(data=True):
        attrs["int"] = int(rng.integers(-1, 5))
        attrs["float"] = float(rng.random())
    for node, attrs in G.nodes(data=True):
        attrs["size"] = [2, 0.5, -1][node % 3]
        if node % 5:
            attrs["color"] = ["red", "blue", 3, None][node % 4]
    return G


@pytest.mark.parametrize("weight", [None, "int", "float"])
@pytest.mark.parametrize("func", [nx.average_neighbor_degree, nx.average_degree_connectivity])
def test_neighbor_degrees(func, G, weight):
    if not G.is_directed():
        compare(func, G, weight=weight)
        return
    for source in KINDS:
        for target in KINDS:
            compare(func, G, source=source, target=target, weight=weight)


@pytest.mark.parametrize("func", [nx.average_neighbor_degree, nx.average_degree_connectivity])
def test_invalid_source_and_target(func):
    for kwargs in [{"source": "both"}, {"target": "both"}]:
        with pytest.raises(nx.NetworkXError, match="must be"):
            func(nx.DiGraph([(0, 1)]), **kwargs, backend="graphblas")
        with pytest.raises(nx.NetworkXError, match="only supported for directed"):
            func(nx.Graph([(0, 1)]), **kwargs, backend="graphblas")


@pytest.mark.parametrize("x", ["in", "out"])
@pytest.mark.parametrize("y", ["in", "out"])
def test_degree_mixing(G, x, y):
    for weight in [None, "int"]:
        kwargs = {"x": x, "y": y, "weight": weight}
        compare(nx.degree_mixing_dict, G, **kwargs)
        compare(nx.degree_mixing_dict, G, normalized=True, **kwargs)
        compare(nx.degree_assortativity_coefficient, G, **kwargs)
        expected = nx.degree_assortativity_coefficient(G, **kwargs, backend="networkx")
        result = nx.degree_pearson_correlation_coefficient(G, **kwargs, backend="graphblas")
        assert result == pytest.approx(expected)

        pairs = Counter(nx.node_degree_xy(G, **kwargs, backend="networkx"))
        assert Counter(nx.node_degree_xy(G, **kwargs, backend="graphblas")) == pairs
        degrees = sorted({degree for pair in pairs for degree in pair})
        expected = np.array([[pairs[a, b] for b in degrees] for a in degrees])
        result = nx.degree_mixing_matrix(G, normalized=False, **kwargs, backend="graphblas")
        np.testing.assert_array_equal(result, expected)
        # A mapping may leave out degrees that occur and have others that do not
        mapping = {degrees[2]: 0, 1000: 1, degrees[0]: 2}
        compare(nx.degree_mixing_matrix, G, mapping=mapping, normalized=False, **kwargs)
    compare(nx.degree_assortativity_coefficient, G, x=x, y=y, weight="float")


@pytest.mark.parametrize(
    "func", [nx.degree_assortativity_coefficient, nx.degree_pearson_correlation_coefficient]
)
def test_assortativity_of_a_constant_degree(func):
    G = nx.complete_graph(4)
    assert math.isnan(func(G, backend="graphblas"))
    # 0.1 + 0.1 + 0.1 differs from 0.3 in the last bit
    nx.set_edge_attributes(G, 0.1, "weight")
    G.add_edge(5, 6, weight=0.3)
    assert len(nx.degree_mixing_dict(G, weight="weight", backend="graphblas")) == 2
    assert math.isnan(func(G, weight="weight", backend="graphblas"))


def test_complex_weights():
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 1 + 2j), (1, 2, 2 - 1j), (2, 0, 3j), (0, 2, 4)])
    compare(nx.average_neighbor_degree, G, weight="weight")
    for func in [
        nx.average_degree_connectivity,
        nx.degree_assortativity_coefficient,
        nx.degree_pearson_correlation_coefficient,
    ]:
        with pytest.raises(TypeError):
            func(G, weight="weight", backend="graphblas")


def test_invalid_x_and_y():
    G = nx.DiGraph([(0, 1), (1, 2)])
    for func in [nx.degree_mixing_dict, nx.degree_assortativity_coefficient]:
        with pytest.raises(KeyError):
            func(G, x="in+out", backend="graphblas")


def test_attribute_mixing(G):
    """A node without the attribute counts as one with the value None."""
    for attribute in ["color", "size", "absent"]:
        kwargs = {"attribute": attribute}
        compare(nx.attribute_mixing_dict, G, **kwargs)
        compare(nx.attribute_mixing_dict, G, normalized=True, **kwargs)
        compare(nx.attribute_assortativity_coefficient, G, **kwargs)
        # A mapping may leave out values that occur and have others that do not
        for mapping in [{"red": 0, None: 1, "blue": 2, 3: 3}, {2: 1, "red": 2, "green": 0}]:
            compare(nx.attribute_mixing_matrix, G, mapping=mapping, normalized=False, **kwargs)
        for nodes in [None, [3, 1, 4, 99]]:
            pairs = nx.node_attribute_xy(G, nodes=nodes, **kwargs, backend="networkx")
            result = nx.node_attribute_xy(G, nodes=nodes, **kwargs, backend="graphblas")
            assert Counter(result) == Counter(pairs)
    matrix = nx.attribute_mixing_matrix(G, "color", backend="graphblas")
    assert matrix.shape == (4, 4)
    assert matrix.sum() == pytest.approx(1)


def test_numeric_assortativity(G):
    H = (ga.DiGraph if G.is_directed() else ga.Graph).from_networkx(G, node_attrs="size")
    for nodes in [None, [0, 1, 3, 4, 6, 7], [0, 2, 3, 5, 6, 8]]:  # the last two lack a value
        expected = nx.numeric_assortativity_coefficient(G, "size", nodes)
        assert not math.isnan(expected)
        assert nx.numeric_assortativity_coefficient(H, "size", nodes) == pytest.approx(expected)
    with pytest.raises(KeyError):
        nx.numeric_assortativity_coefficient(H, "size", [99])
    with pytest.raises(KeyError):
        nx.numeric_assortativity_coefficient(H, "color")
    nx.set_node_attributes(H, "red", "color")
    with pytest.raises(TypeError, match="'color' must be bools, floats"):
        nx.numeric_assortativity_coefficient(H, "color")
    nx.set_node_attributes(H, 5, "size")
    assert math.isnan(nx.numeric_assortativity_coefficient(H, "size"))


def test_attributes_of_a_networkx_graph_in_a_direct_call(G):
    expected = nx.attribute_mixing_dict(G, "color")
    assert ga.nxapi.attribute_mixing_dict(G, "color") == expected


def test_attributes_where_ids_are_not_in_node_order(G):
    cls = ga.DiGraph if G.is_directed() else ga.Graph
    H = cls(cls.from_networkx(G)._A, key_to_id={node: node for node in reversed(list(G))})
    nx.set_node_attributes(H, nx.get_node_attributes(G, "color"), "color")
    expected = nx.attribute_mixing_dict(G, "color")
    assert nx.attribute_mixing_dict(H, "color") == expected
    pairs = Counter(nx.node_attribute_xy(G, "color"))
    assert Counter(nx.node_attribute_xy(H, "color")) == pairs


def test_numeric_assortativity_of_values_that_are_close():
    """Times in seconds, say: they differ, but by little beside their size."""
    G = nx.path_graph(5)
    nx.set_node_attributes(G, dict(enumerate([0, 3, 1, 4, 2])), "size")
    expected = nx.numeric_assortativity_coefficient(G, "size")
    nx.set_node_attributes(G, {n: 1.7e9 + size / 2**14 for n, size in G.nodes("size")}, "size")
    result = nx.numeric_assortativity_coefficient(G, "size", backend="graphblas")
    assert result == pytest.approx(expected)


def test_numeric_assortativity_of_large_integers():
    """The correlation does not change when every value moves by the same amount."""
    G = nx.path_graph(5, create_using=nx.DiGraph)
    values = [0, 1, 5, 2, 7]
    nx.set_node_attributes(G, dict(enumerate(values)), "size")
    expected = nx.numeric_assortativity_coefficient(G, "size")
    nx.set_node_attributes(G, {node: 2**53 + value for node, value in enumerate(values)}, "size")
    H = ga.DiGraph.from_networkx(G, node_attrs="size")
    got = Dispatcher.numeric_assortativity_coefficient(H, "size")
    assert got == pytest.approx(expected, rel=1e-12)
