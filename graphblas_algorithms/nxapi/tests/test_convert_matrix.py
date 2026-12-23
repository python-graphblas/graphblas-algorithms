"""SciPy, NumPy and pandas from a graph, against NetworkX."""

import re

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga

NAN = float("nan")


def _graph(cls, weight, value=float):
    """Labels of two kinds, self-loops, isolated nodes, and rows not in the labels' order."""
    rng = np.random.default_rng(4)
    G = cls()
    G.add_nodes_from([5, "a", 0, "b", 3, "c", 1])
    nodes = list(G)
    for u, v in rng.integers(0, 6, (12, 2)).tolist():
        data = {} if weight is None else {weight: value(rng.integers(1, 9) / 2)}
        G.add_edge(nodes[u], nodes[v], **data)
    return G


GRAPHS = {
    f"{cls.__name__}, {weight}, {value.__name__}": _graph(cls, weight, value)
    for cls in (nx.Graph, nx.DiGraph)
    for weight, value in [(None, float), ("weight", float), ("weight", int), ("cap", float)]
}
each_graph = pytest.mark.parametrize("G", GRAPHS.values(), ids=GRAPHS)


def _native(G):
    weight = next((name for *_, data in G.edges(data=True) for name in data), None)
    cls = ga.DiGraph if G.is_directed() else ga.Graph
    return cls.from_networkx(G, weight=weight)


@each_graph
@pytest.mark.parametrize("nodelist", [None, ["b", 5, "a"]])
@pytest.mark.parametrize("options", [{}, {"weight": None}, {"weight": "cap"}, {"dtype": "float32"}])
def test_to_arrays(G, nodelist, options):
    expected = nx.to_numpy_array(G, nodelist, backend="networkx", **options)
    for graph, backend in [(_native(G), {}), (G, {"backend": "graphblas"})]:
        A = nx.to_numpy_array(graph, nodelist, **options, **backend)
        S = nx.to_scipy_sparse_array(graph, nodelist, format="csc", **options, **backend)
        assert A.dtype == expected.dtype
        assert (expected == A).all()
        assert S.format == "csc"
        assert (S.toarray() == expected).all()


@each_graph
def test_to_numpy_array_marks_what_is_no_edge(G):
    expected = nx.to_numpy_array(G, nonedge=np.nan, order="F", backend="networkx")
    A = nx.to_numpy_array(_native(G), nonedge=np.nan, order="F")
    assert np.array_equal(A, expected, equal_nan=True)
    assert np.isnan(A).any()
    assert A.flags.f_contiguous


@each_graph
def test_to_pandas(G):
    pd = pytest.importorskip("pandas")
    H = _native(G)
    pd.testing.assert_frame_equal(
        nx.to_pandas_adjacency(H, ["a", 5]), nx.to_pandas_adjacency(G, ["a", 5], backend="networkx")
    )

    def edges(df):
        """In any order, and an undirected edge from either end."""
        weights = [tuple(row) for row in df.iloc[:, 2:].to_numpy().tolist()]
        ends = zip(df["from"], df["target"], strict=True)
        kind = tuple if G.is_directed() else frozenset
        return {(kind(pair), weight) for pair, weight in zip(ends, weights, strict=True)}

    for nodelist in [None, ["a", "c"]]:
        expected = nx.to_pandas_edgelist(G, source="from", nodelist=nodelist, backend="networkx")
        result = nx.to_pandas_edgelist(H, source="from", nodelist=nodelist)
        assert list(result.columns) == list(expected.columns)
        assert list(result.dtypes) == list(expected.dtypes)
        assert len(result) == len(expected)
        assert edges(result) == edges(expected)


def test_a_frame_and_back():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"source": ["x", "x", "y"], "target": ["y", "z", "z"], "cost": [1, 2, 3]})
    G = ga.DiGraph.from_edges(df["source"], df["target"], df["cost"], weight="cost")
    pd.testing.assert_frame_equal(nx.to_pandas_edgelist(G), df)


@pytest.mark.parametrize("weight", [{}, {"weight": 2}])
@pytest.mark.parametrize("edge", [("a", "b"), ("1", "2"), (1, 2), ((0, 1), (1, 1)), (1.5, 2)])
@pytest.mark.parametrize("dtype", [int, float, "float32", str, object])
def test_an_edgelist_of_a_dtype_is_networkx_s(dtype, edge, weight):
    """Labels too are converted, or not, or refused."""
    pd = pytest.importorskip("pandas")
    G = nx.Graph([(*edge, weight)])
    try:
        expected = nx.to_pandas_edgelist(G, dtype=dtype, backend="networkx")
    except ValueError as e:
        with pytest.raises(ValueError, match=re.escape(str(e))):
            nx.to_pandas_edgelist(G, dtype=dtype, backend="graphblas")
    else:
        result = nx.to_pandas_edgelist(G, dtype=dtype, backend="graphblas")
        pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize("name", ["to_numpy_array", "to_scipy_sparse_array", "to_pandas_edgelist"])
def test_what_is_refused(name):
    pytest.importorskip("pandas")
    G = GRAPHS["Graph, weight, float"]
    calls = [{"nodelist": ["a", "zz"]}, {"nodelist": ["a", "a"]}, {"format": "zz"}]
    if name == "to_pandas_edgelist":
        calls = [{"source": "weight"}, {"target": "weight"}]
    elif name == "to_numpy_array":
        calls.pop()
    for kwargs in calls:
        errors = []
        for graph, backend in [(G, {"backend": "networkx"}), (_native(G), {})]:
            with pytest.raises(nx.NetworkXError) as info:
                getattr(nx, name)(graph, **kwargs, **backend)
            errors.append(str(info.value))
        assert errors[0] == errors[1]


def test_a_structured_dtype_is_declined():
    G = _native(GRAPHS["Graph, weight, float"])
    dtype = np.dtype([("weight", float), ("cost", int)])
    with pytest.raises(NotImplementedError):
        nx.to_numpy_array(G, dtype=dtype, weight=None)


@pytest.mark.parametrize(
    "name",
    ["adjacency_matrix", "to_numpy_array", "to_pandas_adjacency", "to_scipy_sparse_array"],
)
@pytest.mark.parametrize("nodelist", [None, [1, 0]])
@pytest.mark.parametrize(
    ("weight", "dtype", "error"),
    [
        (300, "uint8", OverflowError),
        (-1, "uint8", OverflowError),
        (256.0, "uint8", OverflowError),
        (2**40, "int32", OverflowError),
        (2.0**63, int, OverflowError),
        (float("inf"), int, OverflowError),
        (NAN, int, ValueError),
        (255, "uint8", None),
        (2.5, "uint8", None),  # as NumPy does, without the fraction
        (2.0**62, int, None),
        (NAN, "float32", None),
    ],
)
def test_a_dtype_that_cannot_hold_a_weight(name, nodelist, weight, dtype, error):
    G = nx.DiGraph([(0, 1, {"weight": weight}), (0, 0, {"weight": 1})])
    H = ga.DiGraph.from_networkx(G, weight="weight")
    func = getattr(nx, name)
    if error is None:
        expected, got = (func(graph, nodelist, dtype=dtype) for graph in (G, H))
        if hasattr(got, "toarray"):
            expected, got = expected.toarray(), got.toarray()
        np.testing.assert_array_equal(got, expected, strict=isinstance(got, np.ndarray))
        return
    for graph in (G, H):
        with pytest.raises(error):
            func(graph, nodelist, dtype=dtype)


def test_an_integer_nonedge_that_cannot_hold_a_weight():
    H = ga.Graph.from_networkx(nx.Graph([(0, 1, {"weight": NAN})]), weight="weight")
    with pytest.raises(ValueError, match="cannot convert float NaN"):
        nx.to_numpy_array(H, nonedge=0)


def test_a_dtype_must_hold_only_the_weights_that_are_asked_for():
    H = ga.Graph.from_coo([0, 1], [1, 2], [7, 300])
    assert nx.to_scipy_sparse_array(H, [0, 1], dtype="uint8").toarray().tolist() == [[0, 7], [7, 0]]
    assert nx.to_scipy_sparse_array(H, dtype="uint8", weight=None).toarray().max() == 1


def test_an_undirected_self_loop_in_an_unsigned_dtype():
    """NetworkX raises OverflowError: on the way it needs the weight's negative."""
    H = ga.Graph.from_coo([0, 0], [0, 1], [3, 255])
    got = nx.to_scipy_sparse_array(H, dtype="uint8")
    assert got.dtype == "uint8"
    assert got.toarray().tolist() == [[3, 255], [255, 0]]
