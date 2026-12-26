import math
from collections import Counter

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.interface import Dispatcher
from graphblas_algorithms.tests._graphs import native

KINDS = ["in", "out", "in+out"]


def compare(func, G, **kwargs):
    """Check `func` against NetworkX, for all of `G`, for some of its nodes, and for none."""
    for nodes in [None, [3, 1, 4, 99], []]:
        expected = func(G, nodes=nodes, **kwargs, backend="networkx")
        result = func(G, nodes=nodes, **kwargs, backend="graphblas")
        if func not in {nx.attribute_mixing_dict, nx.degree_mixing_dict}:
            expected = pytest.approx(expected, nan_ok=True)
        assert result == expected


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
    assert nx.degree_mixing_dict(G, weight="weight", backend="graphblas") == {0.3: {0.3: 14}}
    assert math.isnan(func(G, weight="weight", backend="graphblas"))


def _tenths(cls, weights=(1, 2, 3, 7), n=60, m=400):
    """A graph with weights such as 0.1, and one with ten times these, which are exact."""
    rng = np.random.default_rng(1)
    exact = cls()
    exact.add_nodes_from(range(n))
    for (u, v), weight in zip(rng.integers(n, size=(m, 2)), rng.choice(weights, m), strict=True):
        exact.add_edge(int(u), int(v), weight=int(weight))
    G = cls()
    G.add_nodes_from(exact)
    G.add_weighted_edges_from([(u, v, w / 10) for u, v, w in exact.edges(data="weight")])
    return G, exact


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
def test_degrees_that_differ_by_rounding_are_one(cls):
    G, exact = _tenths(cls)
    assert len(set(dict(G.degree(weight="weight")).values())) > len(
        set(dict(exact.degree(weight="weight")).values())
    )
    H, exact_H = (native(graph) for graph in [G, exact])
    kinds = KINDS if G.is_directed() else ["out"]
    for x in kinds:
        for y in kinds:
            for nodes in [None, range(40)]:
                kwargs = {"weighted": True, "nodes": nodes}
                degrees, counts = ga.degree_mixing(H, x, y, **kwargs)
                expected, exact_counts = ga.degree_mixing(exact_H, x, y, **kwargs)
                np.testing.assert_allclose(degrees, expected / 10, rtol=1e-14)
                assert counts.isequal(exact_counts)


def test_degrees_of_other_sizes_stay_apart():
    degrees = [1e-3, 2e-3, 0.5, 0.5 + 1e-9, 1e12, 1e12 + 10, math.inf]
    G = nx.DiGraph()
    G.add_weighted_edges_from([(i, i + 10, degree) for i, degree in enumerate(degrees)])
    G.add_weighted_edges_from([(20, 21, -math.inf), (21, 22, math.nan)])
    found, counts = ga.degree_mixing(native(G), weighted=True)
    np.testing.assert_array_equal(found, [-math.inf, *degrees, math.nan])
    assert counts.reduce_scalar().get() == G.number_of_edges()


def _degrees(G):
    """The weighted degrees that the nodes of `G` have, as NetworkX adds them."""
    views = [G.in_degree, G.out_degree] if G.is_directed() else [G.degree]
    return sorted({degree for view in views for _, degree in view(weight="weight")})


def _by_tenth(matrix, keys):
    """The `matrix` for `keys` as one for ten times the degrees, as whole numbers."""
    tenths = [round(10 * float(key)) for key in keys]
    is_tenth = np.equal.outer(tenths, sorted(set(tenths))).astype(int)
    return is_tenth.T @ matrix @ is_tenth


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize("weights", [(1, 2, 3, 7), (1, 2, 3, -3)])
def test_mapping_finds_the_degrees_of_networkx(cls, weights):
    G, _ = _tenths(cls, weights)
    keys = _degrees(G)
    ours = nx.degree_mixing_dict(G, weight="weight", backend="graphblas")
    assert not ours.keys() <= set(keys)
    mapping = {key: i for i, key in enumerate(keys)}
    for nodes in [None, range(40)]:
        kwargs = {"weight": "weight", "mapping": mapping, "nodes": nodes, "normalized": False}
        # NetworkX too has some degrees more than once
        expected = _by_tenth(nx.degree_mixing_matrix(G, **kwargs), keys)
        for graph in [G, native(G)]:
            result = nx.degree_mixing_matrix(graph, **kwargs, backend="graphblas")
            np.testing.assert_array_equal(_by_tenth(result, keys), expected)
    # NetworkX's version calls `degree_mixing_matrix`, which comes to this backend
    expected = nx.degree_assortativity_coefficient(G, weight="weight")
    with nx.config(backend_priority=["graphblas"]):
        result = nx.degree_assortativity_coefficient(G, weight="weight", backend="networkx")
    assert result == pytest.approx(expected)


def test_mapping_finds_sums_in_float32():
    G, exact = _tenths(nx.DiGraph)
    for _, _, attrs in G.edges(data=True):
        attrs["weight"] = np.float32(attrs["weight"])
    H = native(G)
    assert H.matrix.dtype == "FP32"
    kwargs = {"weight": "weight", "normalized": False}
    mapping = {degree: i for i, degree in enumerate(_degrees(exact))}
    expected = nx.degree_mixing_matrix(exact, mapping=mapping, **kwargs)
    by_row, by_column = H.matrix.reduce_rowwise().new(), H.matrix.reduce_columnwise().new()
    for keys in [_degrees(G), np.union1d(by_row.to_dense(0), by_column.to_dense(0)).tolist()]:
        mapping = {key: i for i, key in enumerate(keys)}
        for graph in [G, H]:
            result = nx.degree_mixing_matrix(graph, mapping=mapping, **kwargs, backend="graphblas")
            np.testing.assert_array_equal(_by_tenth(result, keys), expected)


def _mix(edges, mapping, **kwargs):
    G = nx.DiGraph()
    G.add_weighted_edges_from(edges)
    kwargs |= {"weight": "weight", "normalized": False, "backend": "graphblas"}
    return nx.degree_mixing_matrix(G, mapping=mapping, **kwargs).tolist()


def test_mapping_leaves_out_other_degrees():
    edges = [(0, 1, 0.5), (2, 3, 0.01), (4, 5, 1e12)]
    assert _mix(edges, {0.01: 0, 1e12: 1}) == [[1, 0], [0, 1]]
    assert _mix(edges, {0.01: 0, 0.5 + 1e-9: 1}) == [[1, 0], [0, 0]]
    assert _mix(edges, {}) == []
    # Also where another edge has a negative weight
    edges = [("a", "b", 1e12), ("c", "d", 0.5), ("e", "f", 0.01), ("g", "h", -1.0)]
    assert _mix(edges, {1e12: 0, 0.01: 1, -1.0: 2}) == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    # Whole numbers are exact, also where so many in float32 could be off by 3 in all
    edges = [(i, "ab"[k], np.float32(1)) for k in range(2) for i in range(5000 + k)]
    assert _mix(edges, {2: 0, 5000: 1}) == [[0, 5000], [0, 0]]


def test_an_exact_key_comes_first():
    for degree in [0.3, 0.6, 1.1, 1e6 + 0.1, -0.7]:
        keys = [degree, *np.nextafter(degree, [-math.inf, math.inf]).tolist()]
        edges = [(2 * i, 2 * i + 1, key) for i, key in enumerate(keys)]
        assert _mix(edges, {key: i for i, key in enumerate(keys)}) == np.eye(3).tolist()


def test_mapping_adds_two_degrees_with_one_key():
    # Two nodes have the weights 0 in all, but 0.1 + 0.2 - 0.3 leaves 5.6e-17
    some = [(0, 1, 0.1), (0, 2, 0.2), (0, 3, -0.3), (4, 1, 0.3), (4, 2, -0.3), (5, 6, 1.0)]
    assert _mix(some, {0.0: 0, 0.4: 1, -0.1: 2, -0.3: 3, 1: 4})[0] == [0, 2, 2, 1, 0]


@pytest.mark.parametrize("order", [list, reversed])
def test_mapping_adds_counts_with_one_index(G, order):
    """They are those of a mapping without repeats, added. NetworkX keeps the last."""
    H = native(G, weight="int", node_attrs="color")
    for func, kwargs, index in [
        (nx.degree_mixing_matrix, {}, {1: 0, 2: 1, 3: 0, 4: 1, 1000: 1}),
        (nx.degree_mixing_matrix, {"weight": "int"}, {n: n % 2 for n in range(1, 9)}),
        (nx.attribute_mixing_matrix, {"attribute": "color"}, {"red": 1, None: 0, "blue": 1}),
    ]:
        has_index = np.equal.outer(list(index.values()), range(len(index))).astype(int)
        for nodes in [None, range(3, 99)]:
            kwargs |= {"nodes": nodes, "normalized": False}
            each = {value: i for i, value in enumerate(index)}
            by_value = func(G, mapping=each, **kwargs, backend="networkx")
            expected = has_index.T @ by_value @ has_index
            assert np.count_nonzero(expected) < np.count_nonzero(by_value)
            mapping = dict(order(index.items()))
            for graph in [G, H]:
                result = func(graph, mapping=mapping, **kwargs, backend="graphblas")
                np.testing.assert_array_equal(result, expected)
            kwargs["normalized"] = True
            result = func(H, mapping=mapping, **kwargs)
            np.testing.assert_allclose(result, expected / expected.sum())


def test_mapping_adds_the_floats_of_one_degree():
    edges = [(0, 1, 0.1), (0, 2, 0.2), (3, 4, 0.3)]
    assert 0.1 + 0.2 != 0.3
    for mapping in [{0.1 + 0.2: 0, 0.3: 0, 0.1: 1}, {0.3: 0, 0.1: 1, 0.1 + 0.2: 0}]:
        assert _mix(edges, mapping) == [[1, 1, 0], [0, 0, 0], [0, 0, 0]]
        assert _mix(edges, mapping | {0.2: 1})[0] == [1, 2, 0, 0]


def test_repeated_index_without_a_backend_named():
    """NetworkX's answer is another, so it gives it, but it could not with our weighted degrees."""
    G = nx.path_graph(5)
    nx.add_star(G, [0, 5, 6, 7])
    nx.set_node_attributes(G, dict(G.degree), "size")
    nx.set_edge_attributes(G, 0.1, "weight")
    for mapping in [{1: 0, 2: 0, 4: 1}, {2: 0, 1: 0, 4: 1}]:
        kwargs = {"mapping": mapping, "normalized": False}
        for func, args in [
            (nx.degree_mixing_matrix, (G,)),
            (nx.attribute_mixing_matrix, (G, "size")),
        ]:
            ours = func(*args, **kwargs, backend="graphblas")
            assert ours.tolist() == [[6, 4, 0], [4, 0, 0], [0, 0, 0]]
            expected = func(*args, **kwargs, backend="networkx")
            with nx.config(backend_priority=["graphblas"]):
                np.testing.assert_array_equal(func(*args, **kwargs), expected)
            assert Dispatcher.should_run(func.__name__, args, kwargs) is not True
            assert Dispatcher.should_run(func.__name__, args, {"mapping": {1: 1, 2: 0}}) is True
            assert Dispatcher.should_run(func.__name__, args, {}) is True
    kwargs |= {"mapping": {0.1: 0, 0.2: 0, 0.4: 1}, "weight": "weight"}
    assert Dispatcher.should_run("degree_mixing_matrix", (G,), kwargs) is True


@pytest.mark.parametrize(
    ("func", "kwargs"),
    [
        (nx.degree_mixing_matrix, {}),
        (nx.degree_mixing_matrix, {"weight": "weight"}),
        (nx.attribute_mixing_matrix, {"attribute": "size"}),
    ],
)
def test_mapping_of_another_type(func, kwargs):
    """NetworkX asks for its length and `items()`. To iterate a Series gives values, not keys."""
    pd = pytest.importorskip("pandas")
    G, _ = _tenths(nx.Graph)
    nx.set_node_attributes(G, dict(G.degree), "size")
    values = sorted({degree for _, degree in G.degree(weight=kwargs.get("weight"))})
    for step in [1, 2]:
        mapping = {value: i // step for i, value in enumerate(values)}
        arrays = {value: np.array(i) for value, i in mapping.items()}
        for other in [pd.Series(mapping), arrays]:
            for options in [{"backend_priority": ["graphblas"]}, {}]:
                graph = G if options else native(G, node_attrs="size")
                with nx.config(**options):
                    expected = func(graph, mapping=mapping, normalized=False, **kwargs)
                    result = func(graph, mapping=other, normalized=False, **kwargs)
                assert expected.any()
                np.testing.assert_array_equal(result, expected)


def test_mapping_finds_whole_degrees_of_fractions():
    # Less than 1 in floats, but SuiteSparse:GraphBLAS adds these weights in an order that gives 1
    edges = [(i, j, w) for i in "abc" for j, w in zip("abc", [0.7, 0.2, 0.1], strict=True)]
    assert _mix(edges, {0.7 + 0.2 + 0.1: 0}, x="out", y="out") == [[9]]


def test_mapping_finds_the_degrees_of_this_backend():
    # 0.3 and 10.7 - 10.4 count as one degree, and the least of them is the key
    G = nx.DiGraph()
    G.add_weighted_edges_from([("a", "x", 0.3), ("b", "y", 10.7), ("b", "z", -10.4)])
    degrees = nx.degree_mixing_dict(G, weight="weight", backend="graphblas")
    assert sorted(degrees) == [-10.4, 10.7 - 10.4, 10.7]
    assert np.sum(_mix(G.edges(data="weight"), {key: i for i, key in enumerate(degrees)})) == 3


@pytest.mark.parametrize("dtype", [np.float32, float])
def test_mapping_finds_a_node_with_many_edges(dtype):
    n = 100_000  # added one by one, equal weights are all rounded the same way
    weights = np.full(n, 0.1, dtype)
    G = ga.DiGraph.from_coo(np.arange(1, n + 1), np.zeros(n, int), weights)
    mapping = {weights[0]: 0, np.cumsum(weights, dtype=dtype)[-1]: 1}
    kwargs = {"weight": "weight", "mapping": mapping, "normalized": False}
    assert nx.degree_mixing_matrix(G, **kwargs).tolist() == [[0, n], [0, 0]]


@pytest.mark.parametrize("dtype", [int, bool, float])
def test_mapping_with_keys_that_are_no_degrees(dtype):
    """Only a number is near to another, and an exact key comes first."""
    others = ["1", None, (1, 2), math.nan, math.inf, -math.inf, 1j, 10**400, 1 + 1e-14, 2**60]
    mapping = {key: i for i, key in enumerate([*others, 1, 0])}
    edges = [(0, 1, dtype(1)), (1, 2, dtype(1))]
    expected = np.zeros((12, 12))
    expected[10, 10] = 2
    assert _mix(edges, mapping) == expected.tolist()
    assert _mix(edges, dict.fromkeys(["a", math.nan], 0)) == [[0, 0], [0, 0]]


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
    H = native(G, weight=None, node_attrs="size")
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


def test_numeric_assortativity_of_values_that_are_close():
    """Times in seconds, say: they differ, but by little beside their size."""
    G = nx.path_graph(5)
    nx.set_node_attributes(G, dict(enumerate([0, 3, 1, 4, 2])), "size")
    expected = nx.numeric_assortativity_coefficient(G, "size")
    nx.set_node_attributes(G, {n: 1.7e9 + size / 2**14 for n, size in G.nodes("size")}, "size")
    result = nx.numeric_assortativity_coefficient(G, "size", backend="graphblas")
    assert result == pytest.approx(expected)


def test_numeric_assortativity_of_booleans():
    G = nx.star_graph(3)
    G.add_edge(1, 2)
    nx.set_node_attributes(G, {node: node < 2 for node in G}, "flag")
    expected = nx.numeric_assortativity_coefficient(G, "flag")
    result = nx.numeric_assortativity_coefficient(G, "flag", backend="graphblas")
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
