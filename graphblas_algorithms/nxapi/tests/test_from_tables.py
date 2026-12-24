"""The functions that make a graph from a table, a matrix, a list or a dict.

And `biadjacency_matrix`.
"""

import inspect

import networkx as nx
import numpy as np
import pytest
import scipy.sparse as sp
from networkx.algorithms import bipartite

import graphblas_algorithms as ga
from graphblas_algorithms.tests._graphs import native

pd = pytest.importorskip("pandas")

each_class = pytest.mark.parametrize("create_using", [None, nx.Graph, nx.DiGraph])


def _data(G):
    """Nodes in order with their types, and all data."""
    if isinstance(G, ga.Graph):
        G = G.to_networkx()
    edges = {
        (u, v) if G.is_directed() else frozenset([u, v]): data for u, v, data in G.edges(data=True)
    }
    nodes = [(type(node), node, data) for node, data in G.nodes(data=True)]
    return G.is_directed(), nodes, edges, G.graph


def _same(func, *args, **kwargs):
    """Ours, with `backend=` and by configuration, has what NetworkX's graph has."""
    expected = func(*args, **kwargs, backend="networkx")
    result = func(*args, **kwargs, backend="graphblas")
    assert type(result) is (ga.DiGraph if expected.is_directed() else ga.Graph)
    assert _data(result) == _data(expected)
    with nx.config.backend_priority(generators=["graphblas"]):
        again = func(*args, **kwargs)
    assert type(again) is type(result)
    assert _data(again) == _data(expected)
    return result


def _left_to_networkx(func, *args, reason, **kwargs):
    with pytest.raises(NotImplementedError) as info:
        func(*args, **kwargs, backend="graphblas")
    assert reason in str(info.value.__cause__)
    with nx.config.backend_priority(generators=["graphblas"]):
        try:
            result = func(*args, **kwargs)
        except (TypeError, ValueError):  # NetworkX's own
            return None
    assert isinstance(result, nx.Graph)
    return result


LABELS = {
    "integers": [3, 1, 3, 2, 9, 1],
    "strings": ["c", "a", "c", "b", "z", "a"],
    "floats": [0.5, 1.0, 0.5, 2.0, 9.5, 1.0],
    "both": [3, "a", 3, 2.0, "z", "a"],
    "tuples": [(3, "x"), (1, "x"), (3, "x"), (2, "x"), (9, "x"), (1, "x")],
    "categories": pd.Categorical(["c", "a", "c", "b", "z", "a"]),
    "dates": pd.to_datetime([f"2026-01-0{i}" for i in (3, 1, 3, 2, 9, 1)]),
}


@each_class
@pytest.mark.parametrize("labels", LABELS)
def test_from_pandas_edgelist(labels, create_using):
    """With repeated edges, whose last row counts, one of them turned round, and a self-loop."""
    ends = pd.Series(LABELS[labels])
    df = pd.DataFrame(
        {"source": ends, "target": ends[[1, 0, 1, 3, 0, 2]].reset_index(drop=True)}
    ).assign(cost=[1, 2, 3, 4, 5, 6], miles=[0.5, 1, 0, -1, np.inf, 2])
    options = {"create_using": create_using}
    _same(nx.from_pandas_edgelist, df, **options)
    for name in ["cost", ["miles"], ("cost",)]:
        _same(nx.from_pandas_edgelist, df, edge_attr=name, **options)
    _same(nx.from_pandas_edgelist, df.drop(columns="cost"), edge_attr=True, **options)
    _same(nx.from_pandas_edgelist, df, "target", "source", "miles", **options)


def test_from_pandas_edgelist_with_no_rows():
    df = pd.DataFrame({"source": [], "target": [], "w": []})
    assert _same(nx.from_pandas_edgelist, df).number_of_nodes() == 0
    assert _same(nx.from_pandas_edgelist, df, edge_attr="w").number_of_nodes() == 0


def test_from_pandas_edgelist_with_missing_values():
    """NaN is a number. `pd.NA` is not, and NumPy would make it NaN."""
    df = pd.DataFrame({"source": [0, 1, 2], "target": [1, 2, 3]})
    for dtype in ["Int64", "Float64"]:
        _same(nx.from_pandas_edgelist, df.assign(w=pd.array([1, 2, 3], dtype=dtype)), edge_attr="w")
        gap = df.assign(w=pd.array([1, None, 3], dtype=dtype))
        reason = "values (the column 'w') has <NA> at position 1. Drop"
        G = _left_to_networkx(nx.from_pandas_edgelist, gap, edge_attr="w", reason=reason)
        assert G[1][2]["w"] is pd.NA
    G = nx.from_pandas_edgelist(df.assign(w=[1, np.nan, 3]), edge_attr="w", backend="graphblas")
    assert np.isnan(G[1][2]["w"])


def test_from_pandas_edgelist_errors():
    df = pd.DataFrame({"source": [0], "target": [1]})
    for edge_attr in ["cost", [], True]:
        with pytest.raises(nx.NetworkXError, match="Invalid edge_attr argument"):
            nx.from_pandas_edgelist(df, edge_attr=edge_attr, backend="graphblas")
    with pytest.raises(KeyError):
        nx.from_pandas_edgelist(df, "from", backend="graphblas")


@pytest.mark.parametrize(
    ("column", "options", "reason"),
    [
        ([1, 2], {"edge_attr": ["w", "source"]}, "Pass one name of ['w', 'source'] as `edge_attr`"),
        ([1, 2], {"create_using": nx.MultiGraph}, "Pass the class `nx.Graph` or `nx.DiGraph`"),
        (["x", "y"], {"edge_attr": "w"}, "(the column 'w') must be numbers; got 'x'"),
        ([1, None], {"edge_attr": "w"}, "(the column 'w') has None at position 1"),
        ([2**53 + 1, 0.5], {"edge_attr": "w"}, "(the column 'w') has the integer 9007199254740993"),
        ([None, "a"], {"target": "w"}, "target (the column 'w') has no label at position 0"),
    ],
)
def test_from_pandas_edgelist_leaves_the_rest_to_networkx(column, options, reason):
    df = pd.DataFrame(
        {"source": ["a", "b"], "target": ["b", "c"], "w": pd.Series(column, dtype=object)}
    )
    _left_to_networkx(nx.from_pandas_edgelist, df, reason=reason, **options)


@each_class
@pytest.mark.parametrize("labels", LABELS)
def test_from_edgelist(labels, create_using):
    """With repeated edges, whose last value counts, one of them turned round, and a self-loop."""
    source = list(LABELS[labels])
    pairs = list(zip(source, [source[k] for k in [1, 0, 1, 3, 0, 2]], strict=True))
    costs = [(*pair, {"cost": cost}) for pair, cost in zip(pairs, range(6), strict=True)]
    for edges in [pairs, costs, [*pairs[:3], (*pairs[3], {})], dict.fromkeys(pairs), []]:
        G = _same(nx.from_edgelist, edges, create_using=create_using)
        again = nx.from_edgelist(iter(edges), create_using=create_using, backend="graphblas")
        assert _data(again) == _data(G)


@each_class
def test_from_edgelist_of_an_array(create_using):
    A = np.array([[3, 1], [1, 3], [2, 2], [9, 3]])
    G = nx.from_edgelist(A, create_using=create_using, backend="graphblas")
    assert _data(G) == _data(nx.from_edgelist(A.tolist(), create_using=create_using))
    with pytest.raises(TypeError, match="must be a dict"):
        nx.from_edgelist(np.ones((2, 3)), backend="graphblas")


@each_class
def test_from_dicts(create_using):
    """Keys come first, also without a neighbor, and then neighbors that are no keys."""
    options = {"create_using": create_using}
    lists = {"c": ["z", "a", "c", "a"], 5: [], "a": ["c", (1, 2)], "b": []}
    G = _same(nx.from_dict_of_lists, lists, **options)
    assert list(G) == ["c", 5, "a", "b", "z", (1, 2)]
    iterators = {node: iter(neighbors) for node, neighbors in lists.items()}
    H = nx.from_dict_of_lists(iterators, **options, backend="graphblas")
    assert _data(H) == _data(G)
    # The two directions of an edge differ
    dicts = {"c": {"z": 1, "a": 2, "c": 3}, 5: {}, "a": {"c": 4.5, (1, 2): 0}, "b": {}}
    for data in [lambda x: {"cost": x}, lambda _: {}]:
        d = {u: {v: data(x) for v, x in nbrs.items()} for u, nbrs in dicts.items()}
        G = _same(nx.from_dict_of_dicts, d, **options)
        assert _data(nx.from_dict_of_dicts(G.adj, **options, backend="graphblas")) == _data(G)
    for func in [nx.from_dict_of_lists, nx.from_dict_of_dicts]:
        _same(func, {}, **options)
        _same(func, {0: {}, 1: {}}, **options)


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (({"a": 1, "b": 2}, {"a": 1}), "the attributes ['a', 'b']. Give"),
        (({"a": 1}, {"b": 2}), "the attributes ['a', 'b']. Give"),
        (({"a": 1}, {}), "Some edges have 'a' and some have no data"),
        (({"a": 1}, {"a": "x"}), "must be numbers; got 'x'"),
    ],
)
def test_edge_data_that_networkx_keeps(data, reason):
    edges = [(0, 1, data[0]), (1, 2, data[1])]
    expected = nx.Graph(edges)
    d = {0: {1: data[0]}, 1: {2: data[1]}}
    for func, arg in [(nx.from_edgelist, edges), (nx.from_dict_of_dicts, d)]:
        G = _left_to_networkx(func, arg, reason=reason)
        assert nx.utils.graphs_equal(G, expected)
    # NetworkX could not read these edges again
    for once in [iter(edges), _Once(edges)]:
        with (
            nx.config.backend_priority(generators=["graphblas"]),
            pytest.raises(ValueError, match="pass a list of the edges"),
        ):
            nx.from_edgelist(once)


class _Once:
    """What can be read once, but is not an iterator itself."""

    def __init__(self, items):
        self._items = iter(items)

    def __iter__(self):
        return self._items


@pytest.mark.parametrize("once", [iter, _Once])
def test_edge_data_that_can_be_read_once(once):
    pairs = [("a", 1), ("b", 2)]
    for func, make in [
        (nx.from_edgelist, lambda: [(0, 1, {"a": 1}), (1, 2, once(pairs))]),
        (nx.from_dict_of_dicts, lambda: {0: {1: {"a": 1}}, 1: {2: once(pairs)}}),
    ]:
        G = _left_to_networkx(func, make(), reason="The data of an edge must be a dict")
        assert G[1][2] == dict(pairs)


def test_from_lists_and_dicts_errors():
    for edges, error in [
        ([(0, 1), (0, 1, 2, 3)], nx.NetworkXError),
        ([(0, 1, 2.5)], TypeError),
        ([5], TypeError),
    ]:
        for backend in ["networkx", "graphblas"]:
            with pytest.raises(error):
                nx.from_edgelist(edges, backend=backend)
    _left_to_networkx(nx.from_edgelist, [(0, None)], reason="target has no label at position 0")
    parallel = {0: {1: {0: {"w": 1}, 1: {"w": 2}}}}
    reason = "`multigraph_input` is not supported"
    _left_to_networkx(nx.from_dict_of_dicts, parallel, multigraph_input=True, reason=reason)
    for func in [nx.from_edgelist, nx.from_dict_of_lists, nx.from_dict_of_dicts]:
        for create_using in [nx.MultiGraph, nx.Graph()]:
            _left_to_networkx(func, {}, create_using=create_using, reason="Pass the class")


def test_a_graph_to_fill_is_filled_by_networkx():
    df = pd.DataFrame({"source": [0], "target": [1]})
    G = nx.DiGraph([(7, 8)])
    result = _left_to_networkx(
        nx.from_pandas_edgelist, df, create_using=G, reason="a graph that is given cannot be filled"
    )
    assert result is G
    assert list(G.edges) == [(0, 1)]


# With a stored 0, an entry given twice, a self-loop, and two directions with different values
ROWS, COLS, VALUES = [0, 1, 1, 2, 0, 3, 0], [1, 0, 1, 0, 2, 0, 1], [1, 2, 3, 0, 5, 6, 7]


@each_class
@pytest.mark.parametrize("fmt", ["coo", "csr", "csc", "dok", "lil"])
@pytest.mark.parametrize("dtype", [np.int64, np.float32, np.uint8, bool])
def test_from_scipy_sparse_array(fmt, dtype, create_using):
    A = sp.coo_array((np.array(VALUES, dtype), (ROWS, COLS)), (5, 5)).asformat(fmt)
    _same(nx.from_scipy_sparse_array, A, create_using=create_using)
    G = _same(nx.from_scipy_sparse_array, A, create_using=create_using, edge_attribute="cost")
    assert G._weight == "cost"


@each_class
@pytest.mark.parametrize("dtype", [np.int32, np.float64, np.float16, ">i8", bool])
def test_from_numpy_array(dtype, create_using):
    A = np.zeros((5, 5), dtype)
    A[ROWS, COLS] = VALUES
    _same(nx.from_numpy_array, A, create_using=create_using)
    names = ["d", "a", "c", "b", "e"]
    _same(nx.from_numpy_array, A, create_using=create_using, nodelist=names, edge_attr="cost")
    for edge_attr in [None, False, 0]:
        G = _same(nx.from_numpy_array, A, create_using=create_using, edge_attr=edge_attr)
        assert G._weight is None
    if "nonedge" in inspect.signature(nx.from_numpy_array.orig_func).parameters:
        _same(nx.from_numpy_array, A, create_using=create_using, nonedge=1)
        if A.dtype.kind == "f":
            A[A == 0] = np.nan
            _same(nx.from_numpy_array, A, create_using=create_using, nonedge=np.nan)


@each_class
def test_from_numpy_array_of_another_kind(create_using):
    """What is under a mask is no edge."""
    A = np.zeros((5, 5))
    A[ROWS, COLS] = VALUES
    masked = np.ma.masked_equal(A, 5)
    assert _same(nx.from_numpy_array, masked, create_using=create_using)._A.nvals > 0
    _same(nx.from_numpy_array, np.ma.masked_equal(A, 0), create_using=create_using)
    _same(nx.from_numpy_array, np.ma.array(A), create_using=create_using)
    _same(nx.from_numpy_array, np.ma.array(A, mask=True), create_using=create_using)
    with pytest.warns(PendingDeprecationWarning):
        M = np.asmatrix(A)
    _same(nx.from_numpy_array, M, create_using=create_using)


@pytest.mark.parametrize("func", [nx.from_numpy_array, nx.from_scipy_sparse_array])
def test_a_matrix_that_is_not_square(func):
    A = np.ones((2, 3)) if func is nx.from_numpy_array else sp.coo_array((2, 3))
    with pytest.raises(nx.NetworkXError, match="not square"):
        func(A, backend="graphblas")


def test_from_numpy_array_errors():
    with pytest.raises(nx.NetworkXError, match="must be 2D"):
        nx.from_numpy_array(np.ones(3), backend="graphblas")
    with pytest.raises(ValueError, match="same length"):
        nx.from_numpy_array(np.ones((2, 2)), nodelist=[0], backend="graphblas")
    pairs = np.ones((2, 2), [("a", int), ("b", int)])
    _left_to_networkx(nx.from_numpy_array, pairs, reason="must be of numbers")
    _left_to_networkx(nx.from_numpy_array, np.ones((2, 2)), nodelist=[5, 5], reason="more than one")


@each_class
def test_from_pandas_adjacency(create_using):
    """Nodes go by the rows, and each needs a column, in any order."""
    A = np.zeros((5, 5))
    A[ROWS, COLS] = VALUES
    df = pd.DataFrame(A, list("dacbe"), list("dacbe"))
    for table in [df, df[list("abcde")], df.astype(np.int8), df.astype({"a": int}), df > 0]:
        G = _same(nx.from_pandas_adjacency, table, create_using=create_using)
        assert list(G) == list("dacbe")
    _same(nx.from_pandas_adjacency, df.assign(more=1.0), create_using=create_using)
    _same(nx.from_pandas_adjacency, pd.DataFrame(A), create_using=create_using)
    back = nx.to_pandas_adjacency(G).loc[df.index, df.columns]
    assert ((back > 0) >= (df > 0)).all(axis=None)
    if "nonedge" in inspect.signature(nx.from_pandas_adjacency.orig_func).parameters:
        gaps = df.where(df > 0)
        _same(nx.from_pandas_adjacency, gaps, create_using=create_using, nonedge=np.nan)


def test_from_pandas_adjacency_errors():
    df = pd.DataFrame(np.ones((2, 2)), ["a", "b"], ["a", "c"])
    for backend in ["networkx", "graphblas"]:
        with pytest.raises(nx.NetworkXError, match=r"Columns must match Indices.*'b'.* not in"):
            nx.from_pandas_adjacency(df, backend=backend)
    text = pd.DataFrame([["x", "y"], ["y", "x"]])
    _left_to_networkx(nx.from_pandas_adjacency, text, reason="must be of numbers")


@each_class
@pytest.mark.parametrize("names", [{}, {"row_order": "abcde", "column_order": range(10, 14)}])
def test_from_biadjacency_matrix(names, create_using):
    A = sp.coo_array((VALUES, (ROWS, COLS)), (5, 4))
    names = {key: list(val) for key, val in names.items()}
    for B in [A, A.tocsr()]:
        G = _same(bipartite.from_biadjacency_matrix, B, create_using=create_using, **names)
        rows, columns = list(G)[:5], list(G)[5:]
        result = bipartite.biadjacency_matrix(G, rows, columns)
        expected = bipartite.biadjacency_matrix(G.to_networkx(), rows, columns)
        assert (result.toarray() == expected.toarray()).all()


def test_none_is_not_a_node():
    ones = np.ones((2, 2))
    for func, name, A in [
        (nx.from_numpy_array, "nodelist", ones),
        (bipartite.from_biadjacency_matrix, "row_order", sp.csr_array(ones)),
        (bipartite.from_biadjacency_matrix, "column_order", sp.csr_array(ones)),
    ]:
        for backend in ["networkx", "graphblas"]:
            with pytest.raises(ValueError, match="None cannot be a node"):
                func(A, **{name: ["a", None]}, backend=backend)


def test_from_biadjacency_matrix_errors():
    A = sp.coo_array(np.ones((2, 3)))
    for name in ["row_order", "column_order"]:
        with pytest.raises(ValueError, match=f"Length of {name}"):
            bipartite.from_biadjacency_matrix(A, **{name: [1]}, backend="graphblas")


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize("weight", ["weight", None, "cost"])
def test_biadjacency_matrix(cls, weight):
    """Also of rows and columns that share nodes, and of nodes that the graph lacks."""
    G = cls()
    G.add_nodes_from("abcdef")
    G.add_weighted_edges_from(
        [("a", "d", 2.5), ("b", "a", 3), ("a", "c", 4), ("e", "a", 0), ("c", "c", 6), ("b", "f", 1)]
    )
    H = native(G, weight="weight")
    for rows, columns in [("ab", "fdec"), ("abc", "cab"), ("cxa", "dyac"), ("abcdef", "abcdef")]:
        rows, columns = list(rows), list(columns)
        expected = bipartite.biadjacency_matrix(G, rows, columns, weight=weight)
        for graph, options in [(G, {"backend": "graphblas"}), (H, {})]:
            result = bipartite.biadjacency_matrix(graph, rows, columns, weight=weight, **options)
            assert result.format == "csr"
            assert result.nnz == expected.nnz
            assert (result.toarray() == expected.toarray()).all()
    others = bipartite.biadjacency_matrix(H, ["a", "e"], format="coo", dtype="float32")
    assert (others.shape, others.format, others.dtype) == ((2, 4), "coo", np.float32)
    assert bipartite.biadjacency_matrix(H, ["d"], ["e"]).nnz == 0  # NetworkX fails for no edge


def test_biadjacency_matrix_errors():
    H = ga.Graph.from_networkx(nx.path_graph(4))
    for rows, columns, options, message in [
        ([], [1], {}, "empty list"),
        ([0, 0], [1], {}, "`row_order` contained duplicates"),
        ([0], [1, 1], {}, "`column_order` contained duplicates"),
        ([0], [1], {"format": "nope"}, "Unknown sparse array format"),
    ]:
        with pytest.raises(nx.NetworkXError, match=message):
            bipartite.biadjacency_matrix(H, rows, columns, **options)
