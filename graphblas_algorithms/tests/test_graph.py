"""Building a Graph or DiGraph from a Matrix or from arrays of edges, and its labels."""

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, Vector, binary

from graphblas_algorithms import DiGraph, Graph, connected_components, triangles

each_class = pytest.mark.parametrize("cls", [Graph, DiGraph])


@each_class
def test_without_labels_a_node_is_its_row_number(cls):
    """As `{0: 0, 1: 1, 2: 2}` labels it, for every key a dict would and would not find."""
    G = cls(Matrix(float, 3, 3))
    expected = {0: 0, 1: 1, 2: 2}
    for key in [0, 2, 2.0, True, np.int64(1), 3, -1, 1.5, "1", None, (1,), float("nan")]:
        assert (key in G) == (key in expected)
        assert G._key_to_id.get(key) == expected.get(key)
    with pytest.raises(TypeError, match="unhashable"):
        G._key_to_id[[1]]
    assert G._key_to_id == expected
    assert expected == G._key_to_id
    assert G._key_to_id == cls(Matrix(float, 3, 3))._key_to_id
    assert G._key_to_id != cls(Matrix(float, 4, 4))._key_to_id
    assert list(G) == [0, 1, 2]
    assert G.list_to_keys([2, 0]) == [2, 0]


@each_class
@pytest.mark.parametrize(
    "labels",
    [{"id_to_key": ["ada", "bo", "cy"]}, {"key_to_id": {"cy": 2, "ada": 0, "bo": 1}}],
    ids=["id_to_key", "key_to_id"],
)
def test_labels_are_given_by_row_or_by_label(cls, labels):
    G = cls(Matrix(float, 3, 3), **labels)
    assert G._key_to_id == {"ada": 0, "bo": 1, "cy": 2}
    assert list(G.id_to_key) == ["ada", "bo", "cy"]
    v = Vector.from_coo([0, 2], [1.0, 2.0], size=3)
    assert G.vector_to_nodemap(v) == {"ada": 1.0, "cy": 2.0}
    assert G.vector_to_nodemap(v, fill_value=0.0) == {"ada": 1.0, "bo": 0.0, "cy": 2.0}


@each_class
def test_every_node_needs_a_label_of_its_own(cls):
    A = Matrix(float, 3, 3)
    for labels in [["ada", "bo"], ["ada", "bo", "cy", "di"]]:
        with pytest.raises(ValueError, match="for 3 nodes"):
            cls(A, id_to_key=labels)
        with pytest.raises(ValueError, match="for 3 nodes"):
            cls(A, key_to_id={label: i for i, label in enumerate(labels)})
    with pytest.raises(ValueError, match="more than once"):
        cls(A, id_to_key=["ada", "bo", "ada"])
    with pytest.raises(TypeError, match="not both"):
        cls(A, id_to_key=["ada", "bo", "cy"], key_to_id={"ada": 0, "bo": 1, "cy": 2})


@each_class
def test_the_nodes_are_in_row_order(cls):
    A = Matrix.from_coo([0, 1], [1, 0], [1.0, 1.0], nrows=3, ncols=3)
    given = {"cy": 2, "ada": 0, "bo": 1}
    G = cls(A, key_to_id=given)
    assert list(G) == list(G.nodes) == list(G.to_networkx()) == ["ada", "bo", "cy"]
    assert G.list_to_keys([2, 0]) == ["cy", "ada"]
    assert set(G.edges) == ({("ada", "bo"), ("bo", "ada")} if G.is_directed() else {("ada", "bo")})
    assert list(given) == ["cy", "ada", "bo"]  # the caller's own dict is as it was


@each_class
@pytest.mark.parametrize("rows", [(1, 2, 3), (0, 1, 1), (-1, 0, 1), (0, 2, 5)])
def test_key_to_id_numbers_each_row_once(cls, rows):
    with pytest.raises(ValueError, match="the rows 0 to 2"):
        cls(Matrix(float, 3, 3), key_to_id=dict(zip(["ada", "bo", "cy"], rows, strict=True)))


@each_class
def test_labels_go_by_position_whatever_holds_them(cls):
    pd = pytest.importorskip("pandas")
    v = Vector.from_coo([0], [1.0], size=3)
    series = pd.Series(["ada", "bo", "cy"], index=[2, 1, 0])  # series[0] is "cy"
    for labels in [series, np.array(["ada", "bo", "cy"]), {"ada": 7, "bo": 8, "cy": 9}.keys()]:
        ranks = cls.from_coo([0], [1], id_to_key=labels).vector_to_nodemap(v)
        assert ranks == {"ada": 1.0}
        assert type(next(iter(ranks))) is str  # not np.str_
    days = np.array(["2026-01-01", "2026-01-02"], "M8[ns]")  # `tolist` makes integers of these
    assert days[1] in cls.from_coo([0], [1], id_to_key=days)
    labels = ["ada", "bo", "cy"]
    G = cls.from_coo([0], [1], id_to_key=labels)
    labels[0] = "di"
    assert G.vector_to_nodemap(v) == {"ada": 1.0}


def test_an_undirected_graph_takes_each_edge_once_in_either_direction():
    G = Graph.from_coo([0, 2, 2, 3], [1, 0, 1, 3], [1.5, 2.0, 3.0, 4.0], n=5)
    expected = [[0, 1.5, 2, 0, 0], [1.5, 0, 3, 0, 0], [2, 3, 0, 0, 0], [0, 0, 0, 4, 0], [0] * 5]
    assert G.matrix.to_dense(0).tolist() == expected
    assert triangles(G).to_dense(0).tolist() == [1, 1, 1, 0, 0]
    assert list(connected_components(G)) == [{0, 1, 2}, {3}, {4}]


def test_a_directed_graph_keeps_the_directions():
    G = DiGraph.from_coo([0, 1, 2], [1, 0, 2], [1, 2, 3])
    assert G.matrix.to_dense(0).tolist() == [[0, 1, 0], [2, 0, 0], [0, 0, 3]]


@each_class
def test_edges_without_values_make_an_unweighted_graph(cls):
    G = cls.from_coo([0, 1, 0], [1, 2, 1])  # an edge given twice is one edge
    assert G._weight is None
    assert G.matrix.ss.is_iso
    assert G.matrix[0, 1].new() == 1
    assert G.matrix.nvals == (2 if G.is_directed() else 4)
    assert cls.from_coo([0], [1], [2.5])._weight == "weight"
    bools = cls.from_coo([0, 1], [1, 2], [True, False])
    assert bools._weight == "weight"
    assert bools.matrix[1, 2].new() == 0
    assert cls.from_coo([0], [1], [2.5], weight="cost", name="roads").graph == {"name": "roads"}


@pytest.mark.parametrize(
    ("cls", "source", "target"), [(Graph, [0, 1], [1, 0]), (DiGraph, [0, 0], [1, 1])]
)
def test_an_edge_given_twice_needs_one_value_or_a_dup_op(cls, source, target):
    assert cls.from_coo(source, target, [2, 2]).matrix[0, 1].new() == 2
    with pytest.raises(ValueError, match="more than once with different values"):
        cls.from_coo(source, target, [2, 3])
    assert cls.from_coo(source, target, [2, 3], dup_op=binary.plus).matrix[0, 1].new() == 5
    assert cls.from_coo(source, target, 1, dup_op=binary.plus).matrix[0, 1].new() == 2
    assert cls.from_coo(source, target, dup_op=binary.plus).matrix[0, 1].new() == 1
    # NaN is a value like any other here, though GraphBLAS's min and max skip it.
    nan = float("nan")
    with pytest.raises(ValueError, match="more than once with different values"):
        cls.from_coo(source, target, [nan, 2])
    assert np.isnan(cls.from_coo(source, target, [nan, nan]).matrix[0, 1].new().value)
    # The two directions of an edge are one edge only where there are no directions.
    assert DiGraph.from_coo([0, 1], [1, 0], [2, 3]).matrix.nvals == 2


def test_a_complex_value_given_twice():
    G = Graph.from_coo([0, 1], [1, 0], [1 + 2j, 1 + 2j])
    assert G[0][1]["weight"] == 1 + 2j
    for other in (1 + 3j, 2 + 2j, complex(1, float("nan"))):
        with pytest.raises(ValueError, match="more than once with different values"):
            Graph.from_coo([0, 1], [1, 0], [1 + 2j, other])


@each_class
def test_the_number_of_nodes(cls):
    assert len(cls.from_coo([0, 4], [1, 2])) == 5
    assert len(cls.from_coo([0, 4], [1, 2], n=9)) == 9
    assert len(cls.from_coo([0], [1], id_to_key="abc")) == 3
    assert len(cls.from_coo([0], [1], key_to_id={"a": 0, "b": 1, "c": 2})) == 3
    assert len(cls.from_coo([], [])) == 0
    assert len(cls.from_coo([], [], n=3)) == 3


@each_class
@pytest.mark.parametrize(
    ("source", "target", "values", "error", "message"),
    [
        ([0], [1, 2, 3], None, ValueError, "1 sources and 3 targets"),
        ([0, 1], [1, 2], [1.0], ValueError, "1 values for 2 edges"),
        ([0, -1], [1, 2], None, ValueError, "negative row number: -1"),
        ([0, 1.5], [1, 2], None, TypeError, "integers; got float64"),
        (["ada"], ["bo"], None, TypeError, "must hold row numbers"),
        ([[0, 1], [1, 2]], [1, 2], None, ValueError, "got 2 dimensions"),
        (0, 1, None, ValueError, "got 0 dimensions"),
        ([0, 5], [1, 2], None, ValueError, "Row number 5 is out of range for 3 nodes"),
    ],
)
def test_edges_that_make_no_sense_are_refused(cls, source, target, values, error, message):
    with pytest.raises(error, match=message):
        cls.from_coo(source, target, values, n=3)


NAN, INF = float("nan"), float("inf")


@pytest.mark.parametrize(
    ("there", "back"),
    [(5.0, 7.0), (NAN, 1.0), (INF, -INF), (2**60, 2**60 + 1), (1j, -1j), (1.0, 1.001)],
)
def test_undirected_graph_refuses_two_weights_for_one_edge(there, back):
    A = Matrix.from_coo([0, 1, 2, 1], [1, 0, 1, 2], [there, back, 1, 1])
    with pytest.raises(ValueError, match=r"must be symmetric, but A\[0, 1\] is .* and A\[1, 0\]"):
        Graph(A)
    # Without weights only the structure matters.
    assert Graph(A, weight=None).number_of_edges() == 2


@pytest.mark.parametrize("weight", ["weight", None])
@pytest.mark.parametrize("dtype", [bool, int, float])
def test_undirected_graph_refuses_edges_in_one_direction(weight, dtype):
    A = Matrix.from_coo([0, 1, 1], [1, 0, 2], 1, nrows=3, ncols=3, dtype=dtype)
    with pytest.raises(ValueError, match=r"A\[1, 2\] is an edge and A\[2, 1\] is not"):
        Graph(A, weight=weight)
    assert DiGraph(A, weight=weight).number_of_edges() == 3
    assert DiGraph(A, weight=weight).to_undirected().number_of_edges() == 2
    assert Graph(A, weight=weight, assume_symmetric=True).matrix.nvals == 3


def test_a_matrix_symmetric_up_to_rounding():
    S = np.array([[0, 1.1, 2.3], [1.1, 0, 0.7], [2.3, 0.7, NAN]])
    scale = np.sqrt([3.0, 7.0, 11.0])
    N = S / scale[:, None] / scale
    assert (N[:2] != N.T[:2]).any()
    A = Matrix.from_dense(N, missing_value=0)
    assert Graph(A).matrix is A
    assert Graph(Matrix(float, 0, 0)).number_of_nodes() == 0


@pytest.mark.parametrize(
    ("dtype", "there", "back", "same"),
    [
        ("float64", 1.0, 1 + 1e-13, True),
        ("float64", 1700000000.0, 1700010000.0, False),  # two times, almost three hours apart
        ("float32", 1.0, 1.000002, True),
        ("float32", 1.0, 1.001, False),
        ("complex128", 1j, 1j + 1e-6, False),
    ],
)
def test_how_far_apart_two_directions_may_be(dtype, there, back, same):
    A = Matrix.from_coo([0, 1], [1, 0], np.array([there, back], dtype))
    if same:
        assert Graph(A).matrix is A
    else:
        with pytest.raises(ValueError, match="must be symmetric"):
            Graph(A)


def test_graphs_made_of_a_symmetric_one_are_not_checked_again(monkeypatch):
    """Each check transposes the matrix, and some functions make many graphs."""
    G = nx.Graph([("a", "b"), ("b", "c"), ("c", "c")])
    H = Graph.from_networkx(G)
    monkeypatch.setattr("graphblas_algorithms.classes._utils.check_symmetric", None)
    assert Graph.from_coo([0, 1], [1, 2], [1.0, 2.0]).to_networkx().size() == 2
    assert nx.k_core(H.subgraph("ab"), 1).to_networkx().size() == 1
    assert nx.complement(H).to_networkx().size() == 1
    assert nx.compose(H, nx.disjoint_union(H, H)).number_of_nodes() == 9
    assert nx.symmetric_difference(H, H).to_networkx().size() == 0
    assert DiGraph.from_networkx(nx.DiGraph(G)).to_undirected().to_networkx().size() == 3
