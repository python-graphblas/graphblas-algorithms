import math
from collections import Counter
from collections.abc import Mapping

import networkx as nx
import numpy as np
import pytest

KINDS = ["in", "out", "in+out"]


def compare(func, G, **kwargs):
    """Check `func` against NetworkX, for all of `G`, for some of its nodes, and for none."""
    for nodes in [None, [3, 1, 4, 99], []]:
        expected = func(G, nodes=nodes, **kwargs, backend="networkx")
        result = func(G, nodes=nodes, **kwargs, backend="graphblas")
        if func is not nx.degree_mixing_dict:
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
