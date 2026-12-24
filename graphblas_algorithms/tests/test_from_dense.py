"""`from_dense`, a graph of a table with a row and a column for each node, and `to_edges`."""

import numpy as np
import pytest
import scipy.sparse as sp
from graphblas import Matrix, binary

import graphblas_algorithms as ga

each_class = pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])

NAMES = ["x", "y", "z"]
TABLE = np.array([[1, 0.5, np.nan], [0.5, 0, -0.2], [np.nan, -0.2, 1]])
EDGES = {
    ("x", "x"): 1,
    ("x", "y"): 0.5,
    ("y", "x"): 0.5,
    ("y", "z"): -0.2,
    ("z", "y"): -0.2,
    ("z", "z"): 1,
}


def _entries(G):
    rows, cols, values = G.matrix.to_coo()
    names = zip(G.list_to_keys(rows), G.list_to_keys(cols), strict=True)
    return dict(zip(names, values.tolist(), strict=True))


@each_class
def test_an_array(cls):
    before = TABLE.copy()
    G = cls.from_dense(TABLE, id_to_key=NAMES, weight="r", name="G")
    assert type(G) is cls
    assert list(G) == NAMES
    assert _entries(G) == EDGES
    assert (G._weight, G.graph) == ("r", {"name": "G"})
    G.matrix[0, 1] = 9
    np.testing.assert_array_equal(TABLE, before)
    assert list(cls.from_dense(TABLE)) == [0, 1, 2]
    assert cls.from_dense([[0, 2], [2, 0]]).matrix.dtype == "INT64"
    assert cls.from_dense(np.zeros((0, 0))).number_of_nodes() == 0
    assert cls.from_dense(TABLE, key_to_id={"b": 1, "a": 0, "c": 2}).has_edge("a", "b")


@each_class
@pytest.mark.parametrize("dtype", [np.float16, np.float32, ">f8", np.int8, np.uint64, complex])
@pytest.mark.parametrize("order", ["C", "F"])
def test_the_numbers_of_an_array(cls, dtype, order):
    A = np.array([[0, 3, 0], [3, 7, 0], [0, 0, 0]]).astype(dtype, order=order)
    A.flags.writeable = False
    G = cls.from_dense(A)
    assert (G.matrix.to_dense(fill_value=0) == A).all()
    assert G.matrix.nvals == 3


@each_class
def test_what_is_no_edge(cls):
    both = {(0, 1), (1, 0)}
    for table in [
        [[0, 1.5], [1.5, 0]],
        [[np.nan, 1.5], [1.5, -0.0]],
        np.array([[None, 1.5], [1.5, 0]], object),
        np.ma.masked_equal([[4, 1.5], [1.5, 4]], 4),
    ]:
        assert set(_entries(cls.from_dense(table))) == both
    G = cls.from_dense([[0, np.inf], [np.inf, 0]])
    assert set(_entries(G)) == both


@each_class
def test_bools_say_which_edges_exist(cls):
    G = cls.from_dense(TABLE > 0)
    assert G._weight is None
    assert set(_entries(G)) == {(0, 0), (0, 1), (1, 0), (2, 2)}
    assert set(_entries(G).values()) == {1}
    G = cls.from_dense(np.array([[None, True], [True, False]], object))
    assert G._weight is None
    assert set(_entries(G)) == {(0, 1), (1, 0)}


@each_class
def test_a_dataframe(cls):
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame(TABLE, NAMES, NAMES)
    for table in [df, df.loc[["z", "x", "y"]], df.astype("Float64"), df.astype(object)]:
        G = cls.from_dense(table)
        assert list(G) == NAMES
        assert _entries(G) == EDGES
    G = cls.from_dense(df[["y", "z", "x"]])
    assert list(G) == ["y", "z", "x"]
    assert _entries(G) == EDGES
    pairs = pd.MultiIndex.from_tuples([("g", 1), ("g", 2), ("p", 1)])
    G = cls.from_dense(pd.DataFrame(TABLE, pairs, pairs).iloc[::-1])
    assert list(G) == [("g", 1), ("g", 2), ("p", 1)]
    assert G.has_edge(("g", 1), ("g", 2))
    assert cls.from_dense(pd.DataFrame()).number_of_nodes() == 0


@each_class
def test_a_null_of_polars_is_no_edge(cls):
    pl = pytest.importorskip("polars")
    G = cls.from_dense(pl.DataFrame({"a": [None, 2], "b": [2, None]}))
    assert _entries(G) == {("a", "b"): 2, ("b", "a"): 2}


def test_the_rows_of_a_dataframe_are_where_an_edge_starts():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame([[0, 1], [2, 0]], ["b", "a"], ["a", "b"])
    G = ga.DiGraph.from_dense(df)
    assert _entries(G) == {("a", "a"): 2, ("b", "b"): 1}


@each_class
def test_a_dataframe_that_names_no_graph(cls):
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame(TABLE, NAMES, NAMES)
    for table, message in [
        (df.set_axis(["p", "q", "r"]), "the row 'p' is no column. If .* `table.index = table.col"),
        (df.reset_index(drop=True), "the row 0 is no column"),
        (df.reset_index(), r"3 rows and 4 columns.* start with `table.set_index\('index'\)`"),
        (df.iloc[:1], "got 1 rows and 3 columns$"),
        (df.set_axis(["x", "y", "y"]), "'y' is given to more than one node"),
        (df.set_axis(["x", "y", "y"], axis=1), "'y' is given to more than one node"),
        (df.set_axis(["x", "y", None], axis=1), "a column without a name"),
    ]:
        with pytest.raises(ValueError, match=message):
            cls.from_dense(table)
    with pytest.raises(TypeError, match="The columns of a DataFrame name the nodes"):
        cls.from_dense(df, id_to_key=NAMES)
    text = df.astype(object)
    text.loc["y", "z"] = "?"
    with pytest.raises(TypeError, match=r"but table.loc\['y', 'z'\] is '\?'"):
        cls.from_dense(text)


@each_class
def test_what_is_no_table(cls):
    for table, shape in [([1, 2], r"list of shape \(2,\)"), (np.ones((2, 3)), r"ndarray .*2, 3")]:
        with pytest.raises(ValueError, match=f"must be a DataFrame or an array .* got {shape}"):
            cls.from_dense(table)
    for table in [Matrix(int, 2, 2), sp.csr_array((2, 2))]:
        with pytest.raises(TypeError, match=r"The class itself, .* takes a Matrix"):
            cls.from_dense(table)
    with pytest.raises(TypeError, match="must be numbers"):
        cls.from_dense([["a", "b"], ["b", "a"]])
    with pytest.raises(TypeError, match=r"but table\[1, 0\] is 'b'"):
        cls.from_dense(np.array([[1, 2], ["b", 3]], object))
    with pytest.raises(ValueError, match="1 labels for 3 nodes"):
        cls.from_dense(TABLE, id_to_key=["a"])


def test_a_table_that_is_not_symmetric():
    """The error has the greatest difference, however the types would subtract."""
    A = np.array([[0, 3, 9], [5, 0, 1], [8, 7, 0]])
    ways = r"6\. Use `ga.DiGraph.from_dense` .* `\(table \+ table.T\) / 2`"
    for dtype in [np.uint8, np.int64, np.float32, complex]:
        with pytest.raises(ValueError, match=r"table\[1, 2\] is .* greatest difference, " + ways):
            ga.Graph.from_dense(A.astype(dtype))
    with pytest.raises(ValueError, match=r"greatest difference, 1\.") as info:
        ga.Graph.from_dense(np.array([[0, 2**62], [2**62 + 1, 0]]))
    assert info.value.__cause__ is None
    with pytest.raises(ValueError, match=r"one direction only, use `ga.DiGraph.from_dense"):
        ga.Graph.from_dense(np.triu(np.ones((3, 3))))
    with pytest.raises(ValueError, match=r"or `table \| table.T` for an edge"):
        ga.Graph.from_dense(np.array([[0, 1, 1], [1, 0, 0], [0, 1, 0]], bool))
    # The same edges, where the numbers are no weights
    assert ga.Graph.from_dense(A, weight=None).number_of_edges() == 3


@pytest.mark.parametrize("dtype", [np.float32, float, complex])
def test_a_table_that_is_symmetric_up_to_rounding(dtype):
    """Rounding goes with the numbers that were added, so an entry near 0 may be far off."""
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((300, 80)).astype(dtype)
    table = (Z * rng.random(80).astype(dtype)) @ Z.T
    table[0, 1] = table[1, 0] = np.inf
    table[2, 3], table[3, 2] = 0, np.finfo(dtype).eps  # may be an edge or not, but both ways
    table[4, 5] = table[5, 4] * (1 + 4 * np.finfo(dtype).eps)
    before = table.copy()
    A = ga.Graph.from_dense(table).matrix
    assert A.isequal(A.T.new(), check_dtype=True)
    np.testing.assert_allclose(A.to_dense(fill_value=0), table, rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(table, before)
    table[6, 7] = table[7, 6] + 1e-3
    with pytest.raises(ValueError, match=r"table\[6, 7\] is .* greatest difference, 0.001"):
        ga.Graph.from_dense(table)
    whole = np.array([[0, 10**15], [10**15 + 1, 0]])
    with pytest.raises(ValueError, match=r"greatest difference, 1\."):
        ga.Graph.from_dense(whole)


@each_class
@pytest.mark.parametrize("nodes", [["b", "a", "d", "c"], [7, 5, 6, 2**40], [(1, "u"), 0, "x", 2.5]])
@pytest.mark.parametrize("values", [None, [2, 3, 4], 1.5])
def test_to_edges(cls, nodes, values):
    b, a, _, c = nodes
    G = cls.from_edges([a, c, a], [b, a, a], values, nodes=nodes)
    source, target, weights = G.to_edges()
    assert len(source) == len(target) == 3
    found = set(zip(source.tolist(), target.tolist(), strict=True))
    if G.is_directed():
        assert found == {(a, b), (c, a), (a, a)}
    else:
        assert {frozenset(edge) for edge in found} == {frozenset(e) for e in [(a, b), (a, c), (a,)]}
    assert (weights is None) == (values is None)
    integers = {type(node) for node in nodes} == {int}
    assert source.dtype == target.dtype == (np.int64 if integers else object)
    again = cls.from_edges(source, target, weights, nodes=list(G))
    assert list(again) == nodes
    assert again._weight == G._weight
    assert again.matrix.isequal(G.matrix, check_dtype=True)


@each_class
def test_to_edges_without_labels(cls):
    G = cls.from_coo([2, 0], [1, 1], [0.5, 1.5], n=5)
    source, target, values = G.to_edges()
    assert source.dtype == target.dtype == np.int64
    assert cls.from_coo(source, target, values, n=5).matrix.isequal(G.matrix)
    assert [len(part) for part in cls.from_coo([], [], 1.0, n=3).to_edges()] == [0, 0, 0]
    big = cls.from_edges([2**70], [1])
    assert big.to_edges()[0].tolist() in ([2**70], [1])


def test_an_amount_each_way():
    """A table of flows, made undirected as its errors say."""
    A = np.array([[0, 3], [5, 0]])
    source, target, values = ga.DiGraph.from_dense(A).to_edges()
    G = ga.Graph.from_edges(source, target, values, dup_op=binary.plus)
    assert G.matrix[0, 1].new() == 8
