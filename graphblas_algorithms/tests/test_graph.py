"""Building a Graph or DiGraph from a Matrix or from arrays of edges, and its labels."""

import copy
import itertools
import sys
import warnings
from datetime import date
from decimal import Decimal
from functools import partial

import graphblas as gb
import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, Vector, binary, monoid, select
from graphblas.io import to_scipy_sparse

import graphblas_algorithms as ga
from graphblas_algorithms import (
    DiGraph,
    Graph,
    algorithms,
    connected_components,
    triangles,
)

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


def test_the_labels_of_a_graph_without_labels_are_read_as_a_dicts():
    ids = Graph(Matrix(float, 3, 3))._key_to_id
    expected = {0: 0, 1: 1, 2: 2}
    assert list(ids.values()) == [0, 1, 2]
    assert list(ids.items()) == list(expected.items())
    assert ids.copy() == expected
    assert type(ids.copy()) is dict
    assert ids == expected
    assert expected == ids
    for other in [{}, {0: 0}, expected, {2: 0, 1: 0, 0: 0}, {5: 0, 6: 0, 7: 0}]:
        assert (ids.keys() == other.keys()) == (expected.keys() == other.keys())
        assert (other.keys() == ids.keys()) == (other.keys() == expected.keys())
        assert (ids.keys() != other.keys()) == (expected.keys() != other.keys())
        assert ids.keys().isdisjoint(other.keys()) == expected.keys().isdisjoint(other.keys())
    empty = Graph(Matrix(float, 0, 0))._key_to_id
    assert ids.keys() != empty.keys()
    assert ids.keys().isdisjoint(empty.keys())
    assert not ids.keys().isdisjoint(ids.keys())


def test_labels_of_other_sizes_are_unequal_without_a_look_at_each(monkeypatch):
    ids = Graph(Matrix(float, 3, 3))._key_to_id
    assert ids != {0: 0, 1: 1, 2: 1}
    monkeypatch.setattr(type(ids), "items", None)
    for other in [{}, {0: 0, 1: 1}, {0: 0, 1: 1, 2: 2, 3: 3}]:
        assert ids != other
        assert other != ids
    assert ids != [0, 1, 2]
    assert ids.keys() != [0, 1, 2]


@pytest.mark.parametrize(
    "nodes", [[2, 0], [0, 0], [], [1.0, True], [np.int64(2)], [3, 1], [-1], [2**70]]
)
@pytest.mark.parametrize("kind", [list, np.array])
def test_nodes_are_found_in_a_graph_without_labels_as_with_them(nodes, kind):
    nodes = kind(nodes)
    A = Matrix(float, 3, 3)
    G, H = DiGraph(A), DiGraph(A, key_to_id={0: 0, 1: 1, 2: 2})
    v = G.set_to_vector(nodes, ignore_extra=True)
    assert v.isequal(H.set_to_vector(nodes, ignore_extra=True))
    if all(node in H for node in nodes):
        assert G.list_to_ids(iter(nodes)).tolist() == H.list_to_ids(nodes).tolist()
    else:
        with pytest.raises(KeyError):
            G.list_to_ids(nodes)


def test_an_array_of_labels():
    A = Matrix(float, 3, 3)
    numbered = Graph(A, id_to_key=[2, 0, 1])
    assert numbered.list_to_ids(np.array([0, 1, 2], np.uint8)).tolist() == [1, 2, 0]
    named = Graph(A, id_to_key=["ann", "bo", "cy"])
    assert named.list_to_ids(np.array(["cy", "ann"])).tolist() == [2, 0]
    assert Graph(A).list_to_ids(np.array([], int)).tolist() == []
    for missing, message in [([0, 3], "3 is not"), (["ann"], "'ann' is not")]:
        with pytest.raises(KeyError, match=message):
            Graph(A).list_to_ids(np.array(missing))
    with pytest.raises(TypeError):
        Graph(A).list_to_ids(np.array([[0, 1], [1, 2]]))  # two arrays are not two labels


@pytest.mark.parametrize("cls", [Graph, DiGraph])
def test_the_ends_of_edges_need_an_order(cls):
    """Sets would make or remove other edges."""
    G = cls.from_edges([3, 0, 1, 2], [0, 1, 2, 3])
    source, target = [3, 1], [0, 2]
    assert G.without_edges(source, target).number_of_edges() == 2
    calls = [cls.from_edges, cls.from_coo, G.with_edges, G.without_edges]
    pairs = dict(zip(source, target, strict=True))
    for call in [cls.from_edges, G.with_edges, G.without_edges]:
        assert call(pairs.keys(), pairs.values()).edges == call(source, target).edges
    for unordered in (set, frozenset, G.list_to_vector):
        for call in calls:
            for ends in [(unordered(source), target), (source, unordered(target))]:
                with pytest.raises(
                    TypeError, match="source and target are read as pairs, in order"
                ):
                    call(*ends)


def test_values_of_nodes_need_an_order():
    G = Graph.from_edges([3, 0, 1], [0, 1, 2])
    nodes, values = [3, 1], [30, 10]
    expected = {3: 30, 1: 10}
    assert G.vector_to_dict(G.list_to_vector(nodes, values=values)) == expected
    assert G.vector_to_dict(G.list_to_vector(expected.keys(), values=values)) == expected
    for unordered in (set, frozenset, G.list_to_vector):
        assert G.vector_to_dict(G.list_to_vector(unordered(nodes), values=5)) == {3: 5, 1: 5}
        with pytest.raises(TypeError, match="nodes and values are read as pairs, in order"):
            G.list_to_vector(unordered(nodes), values=values)
    with pytest.raises(TypeError, match="nodes and values are read as pairs, in order"):
        G.list_to_vector(nodes, values=set(values))


def test_none_in_place_of_nodes_stays_none():
    G = Graph(Matrix(float, 3, 3))
    for name in ["dict_to_vector", "list_to_ids", "list_to_keys", "list_to_mask", "list_to_vector"]:
        assert getattr(G, name)(None) is None
    assert G.set_to_vector(None) is None


def test_a_vector_is_a_set_of_nodes_by_row():
    G = Graph(Matrix(float, 3, 3), id_to_key=[2, 0, 1])
    for v in [Vector.from_coo([1, 2], 0, size=3), Vector.from_dense([False, True, True])]:
        assert G.list_to_ids(v).tolist() == [1, 2]
        assert list(G.subgraph(v)) == [0, 1]
        for method in (G.set_to_vector, G.list_to_vector):
            assert method(v).to_dict() == {1: True, 2: True}
        assert G.set_to_vector(v, ignore_extra=True).to_dict() == {1: True, 2: True}
    with pytest.raises(ValueError, match="The Vector has size 2, but the graph has 3 nodes"):
        G.subgraph(Vector(bool, 2))


@each_class
def test_disjoint_union_numbers_the_nodes_and_keeps_their_attributes(cls):
    G = cls.from_edges(["a", "b"], ["b", "c"])
    H = cls(Matrix.from_coo([0, 1], [1, 0], 1, nrows=2, ncols=2))
    nx.set_node_attributes(G, {"c": "red"}, "color")
    nx.set_node_attributes(H, {1: "blue"}, "color")
    for rv in [nx.disjoint_union(G, H), nx.disjoint_union_all([G, H])]:
        assert list(rv) == [0, 1, 2, 3, 4]
        assert {type(node) for node in rv} == {int}
        assert nx.get_node_attributes(rv, "color") == {2: "red", 4: "blue"}
        assert rv.has_edge(1, 2)
        assert rv.has_edge(3, 4)
        assert not rv.has_edge(2, 3)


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
    assert G.vector_to_dict(v) == {"ada": 1.0, "cy": 2.0}
    assert G.vector_to_dict(v, fill_value=0.0) == {"ada": 1.0, "bo": 0.0, "cy": 2.0}


@each_class
def test_every_node_needs_a_label_of_its_own(cls):
    A = Matrix(float, 3, 3)
    for labels in [["ada", "bo"], ["ada", "bo", "cy", "di"]]:
        with pytest.raises(ValueError, match="for 3 nodes"):
            cls(A, id_to_key=labels)
        with pytest.raises(ValueError, match="for 3 nodes"):
            cls(A, key_to_id={label: i for i, label in enumerate(labels)})
    with pytest.raises(ValueError, match="'ada' is given to more than one node"):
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
    assert G.list_to_keys(np.array([2, 0])) == ["cy", "ada"]
    with pytest.raises(TypeError, match=r"np\.flatnonzero"):
        G.list_to_keys(np.array([True, False, True]))
    with pytest.raises(TypeError, match=r"got a Vector.*`G\.vector_to_list\(v\)`"):
        G.list_to_keys(Vector.from_coo([0], [2], size=3))  # node 0 or node 2?
    assert set(G.edges) == ({("ada", "bo"), ("bo", "ada")} if G.is_directed() else {("ada", "bo")})
    assert list(given) == ["cy", "ada", "bo"]  # the caller's own dict is as it was


def test_nodes_can_be_picked_by_a_condition():
    G = Graph.from_networkx(nx.relabel_nodes(nx.lollipop_graph(4, 3), dict(enumerate("abcdefg"))))
    picked = ga.core_number(G) >= 3
    for v in [picked, picked.new()]:
        assert G.vector_to_set(v) == set("abcd")
        assert G.vector_to_list(v) == list(G.subgraph(v)) == list("abcd")


@each_class
@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([True, False, True], ["b", "d"]),
        (True, ["a", "b", "d"]),
        (False, []),
        ([0, 1, 2], ["a", "b", "d"]),  # a number is a value, also 0
        (0.0, ["a", "b", "d"]),
    ],
)
def test_false_is_not_in_a_set_of_nodes(cls, values, expected):
    G = cls.from_edges("abc", "bcd")
    v = G.list_to_vector(["d", "a", "b"], values=values)
    assert G.vector_to_list(v) == expected
    assert G.vector_to_set(v) == set(expected)
    assert G.list_to_keys(G.list_to_ids(v)) == expected
    assert G.vector_to_list(G.list_to_vector(v)) == expected
    assert G.vector_to_dict(v).keys() == {"a", "b", "d"}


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
        ranks = cls.from_coo([0], [1], id_to_key=labels).vector_to_dict(v)
        assert ranks == {"ada": 1.0}
        assert type(next(iter(ranks))) is str  # not np.str_
    days = np.array(["2026-01-01", "2026-01-02"], "M8[ns]")  # `tolist` makes integers of these
    assert days[1] in cls.from_coo([0], [1], id_to_key=days)
    labels = ["ada", "bo", "cy"]
    G = cls.from_coo([0], [1], id_to_key=labels)
    labels[0] = "di"
    assert G.vector_to_dict(v) == {"ada": 1.0}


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
    with pytest.raises(ValueError, match=r'different values.*dup_op="min".*dup_op="plus"'):
        cls.from_coo(source, target, [2, 3])
    assert cls.from_coo(source, target, [2, 3], dup_op=binary.min).matrix[0, 1].new() == 2
    assert cls.from_coo(source, target, [2, 3], dup_op=binary.plus).matrix[0, 1].new() == 5
    assert cls.from_coo(source, target, 1, dup_op=binary.plus).matrix[0, 1].new() == 2
    # NaN is a value like any other here, though GraphBLAS's min and max skip it.
    nan = float("nan")
    with pytest.raises(ValueError, match="more than once with different values"):
        cls.from_coo(source, target, [nan, 2])
    assert np.isnan(cls.from_coo(source, target, [nan, nan]).matrix[0, 1].new().value)
    # The two directions of an edge are one edge only where there are no directions.
    assert DiGraph.from_coo([0, 1], [1, 0], [2, 3]).matrix.nvals == 2


@each_class
def test_a_dup_op_without_values_counts_the_edges(cls):
    source, target = [0, 0, 1, 2], [1, 1, 0, 0]
    names = list("abcd")
    ends = [names[i] for i in source], [names[i] for i in target]
    both = 2 if cls is DiGraph else 3
    for op, count in [("plus", both), (binary.plus, both), ("min", 1), (binary.second, 1)]:
        for G in [
            cls.from_coo(source, target, dup_op=op, id_to_key=names[:3]),
            cls.from_edges(*ends, dup_op=op),
            cls.from_edges([], [], nodes=names[:3]).with_edges(*ends, dup_op=op),
        ]:
            assert G["a"]["b"] == {"weight": count}
            assert G["c"]["a"] == {"weight": 1}
            assert G.number_of_edges() == (3 if cls is DiGraph else 2)
    assert cls.from_edges(*ends, dup_op="plus", weight="trips")["a"]["b"] == {"trips": both}
    # Without a `dup_op`, the edges only say which nodes are linked
    G = cls.from_edges(*ends)
    assert G["a"]["b"] == {}
    # Those of the graph count 1 as well, or what they weigh
    H = G.with_edges(["a", "a", "a", "c"], ["b", "b", "b", "d"], dup_op="plus")
    assert (H["a"]["b"], H["c"]["a"], H["c"]["d"]) == tuple({"weight": n} for n in (4, 1, 1))
    G = cls.from_edges(["a", "c"], ["b", "a"], [5, 7], weight="km")
    H = G.with_edges(["a", "a"], ["b", "b"], dup_op="plus")
    assert (H["a"]["b"], H["c"]["a"]) == ({"km": 7}, {"km": 7})
    for values in [None, 1, [1, 2, 3, 4]]:
        with pytest.raises(ValueError, match=r"`weight` is None.*leave out `values` and `dup_op`"):
            cls.from_edges(*ends, values, dup_op="plus", weight=None)
        # The values may differ, as they are not kept
        assert cls.from_edges(*ends, values, weight=None).to_edges()[2] is None


@each_class
def test_who_wants_to_count_is_told_how(cls):
    ends = ["a", "a", "b"], ["b", "b", "c"]
    G = cls.from_edges("ab", "bc")
    text = r'Without values, `dup_op="plus"` counts the edges'
    for build in [cls.from_edges, G.with_edges]:
        with pytest.raises(ValueError, match=f"dup_op='count' is not an operator.*{text}"):
            build(*ends, dup_op="count")
        text = r'different values. To count.*`dup_op="plus"` and leave out the values.* weight of 0'
        with pytest.raises(ValueError, match=text):
            build(*ends, [True, False, False])
        text = "Without values"
    assert cls.from_edges(*ends, dup_op="plus")["a"]["b"] == {"weight": 2}
    G = cls.from_edges(*ends, [True, False, False], dup_op="plus")
    assert (G["a"]["b"], G["b"]["c"]) == ({"weight": 1}, {"weight": 0})
    with pytest.raises(ValueError, match="dup_op='sum' is not an operator"):
        DiGraph.from_edges(*ends).to_undirected(dup_op=sum)


@each_class
@pytest.mark.parametrize("stored", ["by_row", "by_col"])
@pytest.mark.parametrize(
    ("op", "combine"),
    [
        ("plus", lambda x, y: x + y),
        ("minus", lambda x, y: x - y),  # from the old weight, each in turn
        ("min", min),
        (max, max),
        (binary.first, lambda x, y: x),
        ("second", lambda x, y: y),
    ],
)
def test_with_edges_combines_old_values_with_new_ones(cls, stored, op, combine, monkeypatch):
    monkeypatch.setitem(gb.ss.config, "format", stored)
    rng = np.random.default_rng(3)
    types = [None, bool, np.int8, np.uint8, np.int64, np.float32]
    for old, new in itertools.product(types, types):
        batches = []
        for names, dtype in [("abcde", old), ("gfedcba", new)]:
            ends = ([names[i] for i in rng.integers(0, len(names), 9)] for _ in range(2))
            values = None if dtype is None else rng.integers(0, 5, 9).astype(dtype)
            batches.append([*ends, values])
        G = cls.from_edges(*batches[0], nodes="abcde", dup_op=None if old is None else "second")
        want = {_edge(cls, u, v): w for u, v, w in G.edges(data="weight", default=1)}
        u, v, values = batches[1]
        for a, b, w in zip(u, v, [1] * 9 if new is None else values.tolist(), strict=True):
            e = _edge(cls, a, b)
            want[e] = combine(want[e], int(w)) if e in want else int(w)
        H = G.with_edges(u, v, values, dup_op=op)
        assert {_edge(cls, u, v): w for u, v, w in H.edges(data="weight")} == want
        assert list(H)[:5] == list("abcde")
        cls(H.matrix)  # that of a Graph is symmetric


def _edge(cls, u, v):
    return (u, v) if cls is DiGraph else (min(u, v), max(u, v))


@each_class
def test_with_edges_adds_up_in_integers(cls):
    G = cls.from_edges("ab", "bc", [2**62, 1])
    with pytest.raises(OverflowError, match=r"come to about 9.223e\+18.* weights to float"):
        G.with_edges(["a"], ["b"], [2**62], dup_op="plus")
    assert G.with_edges(["a"], ["b"], [2.0**62], dup_op="plus")["a"]["b"]["weight"] == 2.0**63
    assert G.with_edges(["b"], ["c"], [2**62], dup_op="plus")["b"]["c"]["weight"] == 2**62 + 1
    # NumPy and GraphBLAS make floats of uint64 with int64, and 2**63 + 2 would be 2**63
    G = cls.from_edges("ab", "bc", np.array([2**63 + 1, 1], np.uint64))
    for values in [None, True, [1], np.array([1], np.int8)]:
        H = G.with_edges(["a"], ["b"], values, dup_op="plus")
        assert H["a"]["b"]["weight"] == 2**63 + 2
        assert G.with_edges(["c"], ["d"], values, dup_op="plus")["a"]["b"]["weight"] == 2**63 + 1
    with pytest.raises(OverflowError, match="come to about -1, which UINT64 cannot hold"):
        G.with_edges(["b"], ["c"], np.uint64([2]), dup_op="minus")
    # As int64 or uint64, whichever holds the result, and an edge that is not in it
    old = np.array([2**53 + 1, 2**53 + 3], np.uint64)
    for x, y, both in [
        (old, [-1], np.uint64),
        (old, [-(2**53) - 2], np.int64),
        (old.astype(int), np.uint64([2**63]), np.uint64),
    ]:
        H = cls.from_edges("ab", "bc", x, name="G").with_edges(["a"], ["b"], y, dup_op="plus")
        assert H["a"]["b"]["weight"] == 2**53 + 1 + int(y[0])
        assert H["b"]["c"]["weight"] == 2**53 + 3
        assert (H.matrix.dtype, H.name) == (both, "G")
    # The graph keeps its type if that holds all, so it can count on from 2**63 - 1
    H = cls.from_edges("a", "b", np.uint64([2**63 - 2]))
    for source, target in [("b", "c"), ("a", "b"), ("a", "b")]:
        H = H.with_edges([source], [target], dup_op="plus").with_edges(["c"], ["d"], [1])
        assert H.matrix.dtype == np.uint64
    assert H["a"]["b"]["weight"] == 2**63
    # Also for an edge that it does not have yet
    H = cls.from_edges("a", "b", [1])
    H = H.with_edges(["c", "c"], ["d", "d"], np.uint64([2, 5]), dup_op="minus")
    assert H["c"]["d"]["weight"] == -3
    # What counts is the result: 5 - 1 is no negative number
    H = cls.from_edges("ab", "bc", np.uint64([2**63, 5]))
    assert H.with_edges(["b"], ["c"], [-1], dup_op="plus")["b"]["c"]["weight"] == 4
    for x, y in [(np.uint64([2**63, 5]), [-6]), ([-1, 5], np.uint64([2**63]))]:
        G = cls.from_edges("ab", "bc", x)
        with pytest.raises(
            OverflowError, match=r"go from -1 to 92233720368547758\d\d, and no"
        ) as exc:
            G.with_edges(["b"], ["c"], y, dup_op="plus")
        assert str(exc.value).endswith("to float: `G.with_matrix(G.matrix.dup(float))`")
        H = G.with_matrix(G.matrix.dup(float)).with_edges(["b"], ["c"], y, dup_op="plus")
        assert H["b"]["c"]["weight"] == 5.0 + float(y[0])
    # Beside floats, one that would be rounded: here, among the new ones, and that of another edge
    for x, y, big in [([5, BIG], [0.5], BIG), ([0.5, 5], [-BIG], -BIG), ([BIG, 5], [0.5], BIG)]:
        for op in [None, "plus"]:
            with pytest.raises(OverflowError, match=f"The weight {big} would be rounded"):
                cls.from_edges("ab", "bc", x).with_edges(["b"], ["c"], y, dup_op=op)
    none = cls.from_edges([], [], np.uint64([]))  # which has no weights to hold
    assert none.with_edges(["a"], ["b"], [-3], dup_op="plus")["a"]["b"]["weight"] == -3
    H = cls.from_edges("a", "b", [2**53 + 1]).with_edges(
        ["a"], ["b"], np.uint64([1]), dup_op="plus"
    )
    assert H["a"]["b"]["weight"] == 2**53 + 2
    # As in `from_edges`, a minimum skips a NaN, and a sum does not
    G = cls.from_edges("a", "b", [np.nan])
    assert G.with_edges(["a"], ["b"], [3], dup_op="min")["a"]["b"]["weight"] == 3
    assert np.isnan(G.with_edges(["a"], ["b"], [3], dup_op="plus")["a"]["b"]["weight"])
    with pytest.raises(ValueError, match="There are 2 values for 1 edges"):
        G.with_edges(["a"], ["b"], [3, 4], dup_op="plus")
    with pytest.raises(ValueError, match="one number for each edge, and got an array of 1 x 2"):
        G.with_edges(["a"], ["b"], np.array([[3, 4]]), dup_op="plus")
    # The 1 of an edge without a weight has the type of the new ones
    H = cls.from_edges("a", "b").with_edges(["a"], ["b"], np.float32([0.5]), dup_op="plus")
    assert H["a"]["b"]["weight"] == 1.5
    assert H.matrix.dtype == np.float32


@pytest.mark.parametrize("dtype", [bool, np.int8, np.uint8, np.int64, np.uint64])
@pytest.mark.parametrize("plus", [binary.plus, monoid.plus, "+", binary.plus["INT8"]])
def test_small_types_add_up_too(dtype, plus):
    """Three times True gave 1, and 300 in 8 bits gave 44."""
    values = np.ones(301, dtype)
    values[0] = 0
    G = DiGraph.from_edges(["a"] * 301, ["b"] * 301, values, dup_op=plus)
    assert G["a"]["b"]["weight"] == 300
    G = DiGraph.from_edges(["a"] * 301, ["b"] * 301, dtype(1), dup_op=plus)
    assert G["a"]["b"]["weight"] == 301
    for op, want in [(binary.lor, 1), (binary.land, 0), (binary.first, 0), (binary.second, 1)]:
        G = DiGraph.from_edges(["a"] * 301, ["b"] * 301, values, dup_op=op)
        assert G["a"]["b"]["weight"] == want
    if dtype is not bool:
        assert G.matrix.dtype == dtype  # of the last one, `second`, which makes no new value


@pytest.mark.parametrize("cls", [Graph, DiGraph])
@pytest.mark.parametrize(
    ("values", "dup_op", "total"),
    [
        ([2**62, 2**62 - 1], "plus", 2**63 - 1),
        ([2**62, 2**62], "plus", None),
        ([-(2**62), -(2**62)], "plus", -(2**63)),
        ([-(2**62), -(2**62), -1], "plus", None),
        ([2**62, 2**62, -(2**62)], "plus", 2**62),  # though the first two do not fit
        (np.array([2**63, 2**63 - 1], np.uint64), "plus", 2**64 - 1),
        (np.array([2**63, 2**63], np.uint64), "plus", None),
        ([2**31, 2**31], "times", 2**62),
        ([2**32, 2**32], "times", None),
        ([2.0**62, 2.0**62], "plus", 2.0**63),
        (np.array([100, 100], np.int8), "plus", 200),
    ],
)
def test_an_edge_given_twice_adds_up_or_raises(cls, values, dup_op, total):
    """In 64 bits, 2**62 + 2**62 is -2**63."""
    # "x" to "y" is given twice too, and "b" to "c" once
    source, target = [*"xb", *"a" * len(values), "x"], [*"yc", *"b" * len(values), "y"]
    values = np.array([1, 1, *values, 1], getattr(values, "dtype", None))
    other = cls.from_edges("pq", "qr", values[:2])
    for op in [getattr(binary, dup_op), getattr(monoid, dup_op), dup_op]:
        for build in [cls.from_edges, other.with_edges]:
            if total is None:
                with pytest.raises(OverflowError, match=r"values of an edge come to.* to float"):
                    build(source, target, values, dup_op=op)
            else:
                G = build(source, target, values, dup_op=op)
                assert G["a"]["b"]["weight"] == total


@pytest.mark.parametrize("name", ["plus", "times"])
def test_an_operator_of_ones_own_may_be_called_plus(name):
    pytest.importorskip("numba", exc_type=ImportError)  # it refuses a NumPy that is too new
    mean = binary.register_anonymous(lambda x, y: (x + y) // 2, name)
    for op in [mean, mean["INT64"]]:
        assert DiGraph.from_edges("aa", "bb", [10, 20], dup_op=op)["a"]["b"]["weight"] == 15


def test_flags_and_bools_are_combined_as_they_are():
    """The operators on bits take no signed integers, and `ne` on bools is an exclusive or."""
    G = DiGraph.from_edges("aa", "bb", np.array([1, 4], np.uint8), dup_op=monoid.bor)
    assert G["a"]["b"]["weight"] == 5
    G = DiGraph.from_edges("aaa", "bbb", [True, True, True], dup_op=binary.ne)
    assert G["a"]["b"]["weight"] == 1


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


@pytest.mark.parametrize("stored", ["by_row", "by_col"])
@pytest.mark.parametrize(
    "values",
    [
        np.array(["a", "bb", "c"]),
        np.array([(1, 2.0), (1, 2.5), (3, 4.0)], [("cost", int), ("length", float)]),
        np.array([[1, 2, 3], [1, 2, 4], [5, 5, 5]]),
        np.array([[1.5, 2, 3], [1.5, 2, 4], [5, 5, 5]]),
    ],
    ids=["strings", "records", "arrays of int", "arrays of float"],
)
def test_undirected_graph_whose_weights_are_not_numbers(values, stored):
    A = Matrix.from_coo([0, 1, 2], [1, 0, 2], values[[0, 0, 2]])
    A.ss.config["format"] = stored
    assert Graph(A).matrix is A
    A = Matrix.from_coo([0, 1, 2], [1, 0, 2], values)
    A.ss.config["format"] = stored
    with pytest.raises(ValueError, match=r"must be symmetric, but A\[0, 1\] is .* and A\[1, 0\]"):
        Graph(A)
    assert Graph(A, weight=None).matrix.to_coo()[2].tolist() == [1, 1, 1]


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
    monkeypatch.setattr("graphblas_algorithms.classes.graph.check_symmetric", None)
    assert Graph.from_coo([0, 1], [1, 2], [1.0, 2.0]).to_networkx().size() == 2
    assert nx.k_core(H.subgraph("ab"), 1).to_networkx().size() == 1
    assert nx.complement(H).to_networkx().size() == 1
    assert nx.compose(H, nx.disjoint_union(H, H)).number_of_nodes() == 9
    assert nx.symmetric_difference(H, H).to_networkx().size() == 0
    assert DiGraph.from_networkx(nx.DiGraph(G)).to_undirected().to_networkx().size() == 3


@pytest.fixture(params=["with pandas", "blocked pandas", "without pandas"])
def numbering(request, monkeypatch):
    """`from_edges` numbers labels with pandas if the caller has it loaded."""
    if request.param == "with pandas":
        pytest.importorskip("pandas")
    elif request.param == "blocked pandas":
        monkeypatch.setitem(sys.modules, "pandas", None)
    else:
        monkeypatch.delitem(sys.modules, "pandas", raising=False)


def test_one_name_gets_one_number(monkeypatch):
    """A long name with a lone surrogate can get two from pandas, depending on the memory."""
    pd = pytest.importorskip("pandas")
    factorize = pd.factorize

    def split_the_last(labels):
        ids, unique = factorize(labels)
        return np.append(ids[:-1], len(unique)), np.append(unique, labels[-1:])

    monkeypatch.setattr(pd, "factorize", split_the_last)
    G = Graph.from_edges(["a", "b"], ["b", "a"])
    assert list(G) == ["a", "b"]
    assert G.number_of_edges() == 1


@pytest.mark.usefixtures("numbering")
@pytest.mark.parametrize(
    "labels",
    [
        [3, 1, 3, 2, 1, 0],
        np.array([10**12, 7, 7, 3, 10**12, 5]),
        np.array(["b", "a", "b", "ccc", "a", "d"]),
        [1, "a", 1.0, (0, 1), "b", True],
        [0.5, float("inf"), 0.5, -1.0, 2, 3],
        ["a", b"a", frozenset([1]), 2**80, "a", 1j],
        ["a\0", "a", "b\0c", "b\0d", "a\0", "b"],
        np.array(["b\0c", "b\0d", "a", "b\0c", "b", "\0a"]),
        ["\udce9", "\udce8", "a\udce9", "a", "\udce8", "a\udce8"],  # file names that are not UTF-8
    ],
)
def test_labels_are_numbered_as_a_dict_would(labels):
    expected = list(dict.fromkeys(labels[k] for k in (0, 3, 1, 4, 2, 5)))
    G = DiGraph.from_edges(labels[:3], labels[3:])
    assert list(G) == expected
    assert set(G.edges) == set(zip(labels[:3], labels[3:], strict=True))
    assert not any(isinstance(node, np.generic) for node in G)


@pytest.mark.usefixtures("numbering")
@each_class
def test_from_edges_numbers_the_labels_as_they_appear(cls):
    source, target = ["b", "a", "b", 7], ["a", "c", "a", "b"]
    weight = [1.0, 2.0, 1.0, 5.0]
    G = cls.from_edges(source, np.array(target), weight)
    assert list(G) == ["b", "a", "c", 7]
    H = nx.DiGraph() if cls is DiGraph else nx.Graph()
    H.add_weighted_edges_from(zip(source, target, weight, strict=True))
    assert list(H) == list(G)
    assert dict(H.adj) == {node: dict(nbrs) for node, nbrs in G.adj.items()}
    assert "d" not in G
    assert len(G) == 4


@each_class
def test_from_edges_takes_every_node(cls):
    G = cls.from_edges(["a", "b"], ["b", "c"], nodes=np.array(["x", "c", "b", "a"]))
    assert list(G) == ["x", "c", "b", "a"]
    assert G.matrix.nvals == (2 if cls is DiGraph else 4)
    assert G.matrix.get(3, 2)
    assert list(cls.from_edges([], [], nodes=["a"])) == ["a"]
    assert len(cls.from_edges([], [])) == 0
    with pytest.raises(ValueError, match="An edge has the node 'c', which is not in `nodes`"):
        cls.from_edges(["a", "b"], ["b", "c"], nodes=["a", "b"])
    with pytest.raises(ValueError, match="label 'a' is given to more than one node"):
        cls.from_edges(["a"], ["b"], nodes=["a", "b", "a"])


@each_class
def test_from_edges_numbers_are_labels(cls):
    G = cls.from_edges(np.array([10**12, 7]), np.array([7, 3]), name="ids")
    assert list(G) == [10**12, 7, 3]
    assert [type(node) for node in G] == [int] * 3
    assert G.name == "ids"
    with pytest.raises(TypeError, match="use `from_edges`"):
        cls.from_coo(["a"], ["b"])


@each_class
def test_from_edges_combines_an_edge_given_twice(cls):
    with pytest.raises(ValueError, match="more than once with different values"):
        cls.from_edges("aa", "bb", [1, 2])
    assert cls.from_edges("aa", "bb", [1, 2], dup_op=binary.plus).matrix[0, 1].new() == 3


@pytest.mark.usefixtures("numbering")
@each_class
@pytest.mark.parametrize("missing", [None, NAN, np.datetime64("NaT", "ns")])
def test_from_edges_refuses_a_missing_label(cls, missing):
    with pytest.raises(ValueError, match="target has no label at position 1"):
        cls.from_edges(["a", "b"], ["b", missing])
    with pytest.raises(ValueError, match="nodes has a missing value"):
        cls.from_edges(["a"], ["b"], nodes=["a", "b", missing])
    with pytest.raises(ValueError, match="2 sources and 1 targets"):
        cls.from_edges(["a", "b"], ["b"])


def test_from_edges_with_columns_of_a_dataframe():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"a": ["x", "y"], "b": ["y", "z"], "w": [1.5, 2.5]}, index=[5, 0])
    G = DiGraph.from_edges(df["a"], df["b"], df["w"])
    assert list(G.edges(data="weight")) == [("x", "y", 1.5), ("y", "z", 2.5)]
    with pytest.raises(ValueError, match="source has no label at position 1"):
        DiGraph.from_edges(pd.array(["a", pd.NA], dtype="string"), ["b", "c"])


@each_class
def test_labels_that_are_no_sequence_are_refused(cls):
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"a": ["x"], "b": ["y"]})
    for labels in [{"x": 0}, {"x"}]:
        with pytest.raises(TypeError, match=r"source (must be a sequence|and target are read as)"):
            cls.from_edges(labels, ["y"])
        with pytest.raises(TypeError, match="nodes must be a sequence of labels"):
            cls.from_edges(["x"], ["x"], nodes=labels)
    with pytest.raises(ValueError, match=r"target must have 1 dimension; got 2.*df\['name'\]"):
        cls.from_edges(df["a"], df[["b"]])
    pairs = np.array([(0, 0), (0, 1)])
    with pytest.raises(ValueError, match=r"list of tuples: `list\(map\(tuple, source.tolist"):
        cls.from_edges(pairs, pairs)
    G = cls.from_edges(list(map(tuple, pairs.tolist())), "ab")
    assert set(G) == {(0, 0), (0, 1), "a", "b"}
    with pytest.raises(TypeError, match="the labels of all nodes as `nodes`"):
        cls.from_edges(["x"], ["y"], id_to_key=["x", "y"])


@each_class
@pytest.mark.parametrize("labels", [{0: "ada", 1: "bo"}, {"ada", "bo"}])
def test_id_to_key_must_be_a_sequence(cls, labels):
    with pytest.raises(TypeError, match="id_to_key must be a sequence of labels"):
        cls.from_coo([0], [1], id_to_key=labels)
    with pytest.raises(TypeError, match="id_to_key must be a sequence of labels"):
        cls(Matrix(float, 2, 2), id_to_key=labels)


@each_class
def test_values_that_are_no_numbers_are_refused(cls):
    for values in [["5"], "5", np.array(["2026-01-01"], "M8[D]"), np.array([1j, "a"], object)[1:]]:
        with pytest.raises(TypeError, match="values must be numbers; got"):
            cls.from_coo([0], [1], values)
    with pytest.raises(ValueError, match="values has None at position 0"):
        cls.from_coo([0], [1], [None])
    assert cls.from_coo([0], [1], np.array([5], object)).matrix.dtype == int


@each_class
@pytest.mark.parametrize(("dtype", "stored"), [("<f2", "FP32"), (">f2", "FP32"), (">f8", "FP64")])
@pytest.mark.parametrize("dup_op", [None, binary.plus])
def test_values_of_a_type_that_graphblas_lacks(cls, dtype, stored, dup_op):
    expected = cls.from_coo([0, 1], [1, 2], [2.5, 2.5]).matrix.dup(stored)
    for values in [np.array(2.5, dtype), np.array([2.5, 2.5], dtype)]:
        G = cls.from_coo([0, 1], [1, 2], values, dup_op=dup_op)
        assert G.matrix.isequal(expected, check_dtype=True)


@each_class
def test_a_graph_says_that_it_cannot_be_changed(cls):
    G = cls.from_edges("ab", "bc")
    for name in ["add_node", "add_edges_from", "remove_node", "clear", "update"]:
        assert not hasattr(G, name)
        with pytest.raises(AttributeError, match=f"so it has no `{name}`.*`with_edges`"):
            getattr(G, name)
    with pytest.raises(AttributeError, match="has no attribute 'colour_of'"):
        G.colour_of  # noqa: B018
    H = copy.deepcopy(G)
    assert list(H.edges) == list(G.edges)
    # NetworkX's readers fill the graph they are given.
    with pytest.raises(AttributeError, match="from_edges"):
        nx.from_edgelist([("a", "b")], create_using=cls)


@each_class
def test_what_is_no_matrix_gets_the_way_in_for_it(cls):
    pd = pytest.importorskip("pandas")
    A = Matrix.from_coo([0, 1], [1, 0], [2.0, 2.0])
    for data, hint in [
        (nx.path_graph(2), rf"use `ga.{cls.__name__}.from_networkx`"),
        (pd.DataFrame({"a": ["x"], "b": ["y"]}), r"use `ga.\w+.from_edges` for the columns"),
        (pd.Series(["x"]), r"use `ga.\w+.from_edges` for the columns of a Series$"),
        (to_scipy_sparse(A), "use `graphblas.io.from_scipy_sparse`"),
        (np.eye(2), r"use `ga.\w+.from_dense` for an array .*, or `from_edges\(a\[:, 0\], "),
        (A.T, r"use `.new\(\)` to make one of a TransposedMatrix"),
        (cls(A), "a graph already, whose Matrix is `G.matrix`"),
        ([(0, 1)], r"got list. Use `ga.\w+.from_edges\(source, target\)`.* `from_coo`"),
    ]:
        with pytest.raises(TypeError, match="wraps a graphblas.Matrix; .*" + hint):
            cls(data)
    with pytest.raises(ValueError, match="must be square; got 2 x 3"):
        cls(Matrix(float, 2, 3))


@each_class
def test_key_to_id_must_be_a_mapping(cls):
    for labels in [["a", "b", "c"], np.array(["a", "b", "c"])]:
        with pytest.raises(TypeError, match="as `id_to_key`"):
            cls(Matrix(float, 3, 3), key_to_id=labels)


@each_class
@pytest.mark.parametrize("rows", [[0.0, 1.0, 2.0], [2.0, 0.0, 1.0], np.arange(3)])
def test_rows_that_are_equal_to_ints_become_ints(cls, rows):
    given = dict(zip("abc", rows, strict=True))
    G = cls(Matrix.from_coo([0, 1], [1, 0], 1, nrows=3, ncols=3), key_to_id=given)
    assert all(type(row) is int for row in G._key_to_id.values())
    assert {frozenset(edge) for edge in G.edges} == {frozenset(list(G)[:2])}
    given.clear()  # the graph has a dict of its own
    assert "a" in G


@each_class
def test_without_self_loops(cls):
    G = cls.from_edges("aab", "abb", [1.0, 2.0, 3.0], nodes="bacd", name="G")
    H = G.without_self_loops()
    assert type(H) is cls
    assert (list(H), H.name) == (list("bacd"), "G")
    assert [(*sorted(edge), w) for *edge, w in H.edges(data="weight")] == [("a", "b", 2.0)]
    assert G.number_of_edges() == 3
    with pytest.raises(nx.NetworkXNotImplemented, match="without_self_loops"):
        nx.core_number(G)
    assert nx.core_number(H) == {"b": 1, "a": 1, "c": 0, "d": 0}


@each_class
def test_from_networkx_keeps_weights_and_node_attributes(cls):
    N = (nx.DiGraph if cls is DiGraph else nx.Graph)([("a", "b"), ("b", "c")])
    N.add_node("a", size=3)
    assert nx.utils.graphs_equal(cls.from_networkx(N).to_networkx(), N)
    N["a"]["b"]["weight"] = 0.5
    # An edge without a weight counts as 1, as in NetworkX's own functions
    G = cls.from_networkx(N)
    assert G["b"]["c"] == {"weight": 1}
    assert nx.pagerank(G) == pytest.approx(nx.pagerank(N, backend="networkx"))
    N["b"]["c"].update(weight=2, cost=7)
    assert cls.from_networkx(N)["b"]["c"] == {"weight": 2}
    assert cls.from_networkx(N, weight="cost")["a"]["b"] == {"cost": 1}
    assert cls.from_networkx(N, weight=None)["a"]["b"] == {}


@each_class
def test_from_networkx_takes_float16_as_float32(cls):
    N = nx.DiGraph([(0, 1, {"weight": np.float16(2.5)}), (1, 0, {"weight": np.float16(2.5)})])
    N = N if cls is DiGraph else N.to_undirected()
    G = cls.from_networkx(N)
    assert G.matrix.isequal(cls.from_coo([0, 1], [1, 0], 2.5).matrix.dup("FP32"), check_dtype=True)
    with pytest.raises(TypeError, match="no type for float16 numbers"):
        cls.from_networkx(N, dtype=np.float16)


@each_class
def test_from_networkx_refuses_a_weight_that_no_edge_has(cls):
    N = (nx.DiGraph if cls is DiGraph else nx.Graph)([("a", "b", {"cost": 2, "distance": 5})])
    with pytest.raises(ValueError, match=r"'length'\. They have 'cost', 'distance'"):
        cls.from_networkx(N, weight="length")
    with pytest.warns(UserWarning, match="numbers under 'cost', 'distance'"):
        assert cls.from_networkx(N).to_edges()[2] is None
    with pytest.raises(ValueError, match=r"'weight'\. They have 'cost', 'distance'"):
        cls.from_networkx(N, default=5)
    N["a"]["b"].clear()
    with pytest.raises(ValueError, match=r"'distance'\. They have none"):
        cls.from_networkx(N, weight="distance")
    N.remove_edge("a", "b")
    assert cls.from_networkx(N, weight="distance").number_of_edges() == 0


@each_class
def test_from_networkx_says_when_it_leaves_numbers_out(cls):
    """Else the length of a path is its number of edges, and looks like an answer."""
    N = (nx.DiGraph if cls is DiGraph else nx.Graph)([("a", "b"), ("b", "c", {"length": 2.5})])
    with pytest.warns(UserWarning, match="No edge has the attribute 'weight'") as record:
        G = cls.from_networkx(N)
    assert len(record) == 1
    assert "numbers under 'length'. To use one, give its name" in str(record[0].message)
    assert "to count edges, give `weight=None`" in str(record[0].message)
    assert record[0].filename == __file__
    assert G.to_edges()[2] is None
    N["b"]["c"].update(road="A1", toll=True, lanes=np.int64(2), speed=np.float32(80), a=3, b=4, c=5)
    with pytest.warns(
        UserWarning, match=r"numbers under 'length', 'lanes', 'speed', 'a', 'b'\. To"
    ):
        cls.from_networkx(N)
    road = type(N)([("a", "b", {"name": "x"}), ("b", "c", {"length": Decimal("2.5")})])
    with pytest.warns(UserWarning, match="numbers under 'length'"):
        cls.from_networkx(road)
    long = nx.path_graph(3000, create_using=type(N))
    long.edges[900, 901]["length"] = 2
    with pytest.warns(UserWarning, match="numbers under 'length'"):
        cls.from_networkx(long)
    del long.edges[900, 901]["length"]
    long.edges[2000, 2001]["length"] = 2  # farther than it looks, which would take long
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cls.from_networkx(long)
        cls.from_networkx(N, weight=None)
        cls.from_networkx(N, weight="length")
        nx.pagerank(N, backend="graphblas")  # NetworkX says what it asks for
        N["b"]["c"]["weight"] = 3
        cls.from_networkx(N)
        N["b"]["c"].clear()
        cls.from_networkx(N)
        N["b"]["c"].update(road="A1", toll=True)
        cls.from_networkx(N)


@each_class
def test_from_networkx_with_a_default(cls):
    N = (nx.DiGraph if cls is DiGraph else nx.Graph)()
    N.add_edge("a", "b", capacity=5)
    N.add_edge("b", "c")
    G = cls.from_networkx(N, weight="capacity", default=np.inf)
    assert G["a"]["b"] == {"capacity": 5}
    assert G["b"]["c"] == {"capacity": np.inf}
    assert G.matrix.dtype == float
    assert ga.maximum_flow(G, "a", "c").value == 5
    assert nx.maximum_flow(G, "a", "c") == nx.maximum_flow(N, "a", "c", backend="networkx")
    G = cls.from_networkx(N, weight="capacity", default=np.inf, dtype="FP32")
    assert G.matrix.dtype == "FP32"
    assert cls.from_networkx(N, "capacity", int, default=0)["b"]["c"] == {"capacity": 0}
    for default in [np.inf, np.nan, 2.5, 1j]:
        with pytest.raises(ValueError, match=r"the integer type .* cannot hold"):
            cls.from_networkx(N, "capacity", int, default=default)
    for default in [None, "inf", [1]]:
        with pytest.raises(TypeError, match="default must be a number"):
            cls.from_networkx(N, "capacity", float, default=default)
    with pytest.raises(ValueError, match="but that is None"):
        cls.from_networkx(N, weight=None, default=np.inf)
    N["b"]["c"]["capacity"] = 7  # then the default is not needed, and the integers stay
    assert cls.from_networkx(N, weight="capacity", default=np.inf).matrix.dtype == "INT64"


def _multigraph(cls, seed=0):
    """With parallel edges, self-loops, a node without an edge, and no "cost" on some edges."""
    rng = np.random.default_rng(seed)
    M = (nx.MultiDiGraph if cls is DiGraph else nx.MultiGraph)(name="roads")
    M.add_nodes_from("fbdace", size=3)
    source, target = rng.choice(list("abcde"), (2, 40)).tolist()
    for u, v, cost in zip(source, target, rng.integers(1, 99, 40).tolist(), strict=True):
        M.add_edge(u, v, **({"cost": cost} if cost > 9 else {"name": "A1"}))
    return M


@each_class
def test_from_networkx_combines_parallel_edges(cls):
    """As NetworkX's functions do: the least of them for paths, and their sum for the others."""
    M = _multigraph(cls)
    least = cls.from_networkx(M, weight="cost", dup_op="min")
    total = cls.from_networkx(M, weight="cost", dup_op="plus")
    assert list(least) == list(total) == list(M)
    assert least.graph == {"name": "roads"}
    assert least.nodes["f"] == {"size": 3}
    for G, combine in [(least, min), (total, sum)]:
        want = nx.to_numpy_array(M, weight="cost", multigraph_weight=combine)
        np.testing.assert_array_equal(nx.to_numpy_array(G, weight="cost"), want)
        assert G.matrix.dtype == "INT64"
    lengths = nx.single_source_dijkstra_path_length
    assert lengths(least, "a", weight="cost") == lengths(M, "a", weight="cost")
    assert nx.pagerank(total, weight="cost") == pytest.approx(nx.pagerank(M, weight="cost"))
    for op in [binary.min, monoid.min]:
        G = cls.from_networkx(M, weight="cost", dup_op=op)
        assert G.matrix.isequal(least.matrix, check_dtype=True)
    # An edge without a cost beside others that have one
    G = cls.from_networkx(M, weight="cost", dup_op="max", default=np.inf)
    for *_, data in M.edges(data=True):
        data.setdefault("cost", np.inf)
    want = nx.to_numpy_array(M, weight="cost", multigraph_weight=max)
    assert np.isinf(want).any()
    np.testing.assert_array_equal(nx.to_numpy_array(G, weight="cost"), want)


@each_class
def test_from_networkx_does_not_combine_parallel_edges_unasked(cls):
    N = nx.MultiDiGraph if cls is DiGraph else nx.MultiGraph
    M = N([("a", "b", {"time": 8}), ("b", "c", {"time": 5}), ("b", "c"), ("b", "c", {"time": 5})])
    text = r"""3 edges from 'b' to 'c' with a 'time' of 5, 1, 5, .*"min".*"plus".*weight=None"""
    with pytest.raises(ValueError, match=text):
        cls.from_networkx(M, weight="time")
    # Which nodes are linked is no question of weights
    G = cls.from_networkx(M, weight=None)
    assert G.to_edges()[2] is None
    assert G.number_of_edges() == 2
    with pytest.raises(ValueError, match=r"`weight` is None\. To count"):
        cls.from_networkx(M, weight=None, dup_op="plus")
    with pytest.raises(ValueError, match=r"'tme'\. They have 'time'"):
        cls.from_networkx(M, weight="tme", dup_op="min")
    with pytest.warns(UserWarning, match="numbers under 'time'.* its name as `weight`$") as record:
        cls.from_networkx(M, dup_op="min")
    assert record[0].filename == __file__
    M.remove_edges_from([("b", "c", 1), ("b", "c", 2)])
    assert cls.from_networkx(M, weight="time")["b"]["c"] == {"time": 5}
    for op in [sum, "sum"]:
        with pytest.raises(ValueError, match=r"dup_op='sum' is not an operator .*\"plus\"` to add"):
            cls.from_networkx(M, weight="time", dup_op=op)


@each_class
def test_from_networkx_counts_parallel_edges_without_a_weight(cls):
    M = _multigraph(cls)
    for *_, data in M.edges(data=True):
        data.clear()
    with pytest.raises(
        ValueError, match=r'edges from .*, and .*as `weight`.*"plus"` to count them'
    ):
        cls.from_networkx(M)
    G = cls.from_networkx(M, dup_op="plus")
    np.testing.assert_array_equal(nx.to_numpy_array(G), nx.to_numpy_array(M))
    assert nx.pagerank(G) == pytest.approx(nx.pagerank(M))
    # Without parallel edges, it is a graph without weights, as from any other nx.Graph
    path = nx.path_graph(3, create_using=type(M))
    simple = nx.path_graph(3, create_using=nx.DiGraph if cls is DiGraph else nx.Graph)
    for N in [path, simple]:
        assert cls.from_networkx(N).to_edges()[2] is None
        assert cls.from_networkx(N, dup_op="plus")[0][1] == {"weight": 1}
    empty = cls.from_networkx(type(M)(), dup_op="min")
    assert len(empty) == empty.number_of_edges() == 0


def test_from_networkx_reads_multigraphs_of_other_kinds():
    M = _multigraph(Graph)
    G = DiGraph.from_networkx(M, weight="cost", dup_op="min")  # each edge in both directions
    assert G.is_directed()
    assert G.matrix.isequal(Graph.from_networkx(M, weight="cost", dup_op="min").matrix)
    D = _multigraph(DiGraph)
    with pytest.raises(TypeError, match="the given graph is directed"):
        Graph.from_networkx(D, weight="cost", dup_op="min")
    with pytest.raises(NotImplementedError, match="undirected view"):
        Graph.from_networkx(D.to_undirected(as_view=True), weight="cost", dup_op="min")
    part = D.subgraph("abf")
    H = DiGraph.from_networkx(part, weight="cost", dup_op="plus")
    want = nx.to_numpy_array(part, weight="cost")
    np.testing.assert_array_equal(nx.to_numpy_array(H, weight="cost"), want)
    big = nx.MultiGraph([(0, 1, {"weight": 2**62}), (1, 0, {"weight": 2**62})])
    with pytest.raises(OverflowError, match="weights to float"):
        Graph.from_networkx(big, dup_op="plus")
    assert Graph.from_networkx(big, dtype=float, dup_op="plus")[0][1] == {"weight": 2.0**63}
    big[0][1][1]["weight"] = "heavy"
    with pytest.raises(TypeError, match=r"'weight' of the edge \(0, 1\) is 'heavy'"):
        Graph.from_networkx(big, dup_op="min")


@each_class
def test_from_edges_wants_one_column_of_values(cls):
    pd = pytest.importorskip("pandas")
    table = pd.DataFrame({"u": ["a", "b"], "v": ["b", "c"], "km": [1, 2], "min": [3, 4]})
    for columns in [["km", "min"], ["km", "v"], ["km"]]:
        names = ", ".join(map(repr, columns))
        with pytest.raises(ValueError, match=rf"a table with the columns {names}\. Pass only the "):
            cls.from_edges(table["u"], table["v"], table[columns])
    with pytest.raises(ValueError, match=r"an array of 2 x 1\. Pass only the column"):
        cls.from_coo([0, 1], [1, 2], np.ones((2, 1)))


@each_class
@pytest.mark.parametrize("weight", ["heavy", None, [1, 2], Decimal("1.5"), "1.5", 2**70])
def test_from_networkx_names_an_edge_whose_weight_is_no_number(cls, weight):
    N = (nx.DiGraph if cls is DiGraph else nx.Graph)()
    N.add_weighted_edges_from([("a", "b", 1), ("b", "c", weight)])
    with pytest.raises(
        TypeError, match=r"'weight' of the edge \('b', 'c'\) is .*weight=None"
    ) as exc:
        cls.from_networkx(N)
    assert cls.from_networkx(N, weight=None).number_of_edges() == 2
    if weight in ("heavy", None, [1, 2]):
        assert "give the edge a number" in str(exc.value)
    else:
        assert "dtype=float" in str(exc.value)
        assert cls.from_networkx(N, dtype=float)["b"]["c"] == {"weight": float(weight)}
    if weight in ("heavy", [1, 2]):  # with one that can be converted before it
        N["a"]["b"]["weight"] = "30"
        with pytest.raises(TypeError, match=r"edge \('b', 'c'\) is .*give the edge a number"):
            cls.from_networkx(N, dtype=float)


@each_class
@pytest.mark.parametrize("weight", [None, "cost"])
@pytest.mark.parametrize("names", ["cadbfe", range(6)])
def test_new_graphs_with_changes(cls, weight, names):
    """As NetworkX's methods change a graph, but for the old graph, which stays as it is."""
    rng = np.random.default_rng(5)
    names, more = list(names), [*names, "x", 77, ("y", 1)]
    N = (nx.DiGraph if cls is DiGraph else nx.Graph)(name="G")
    N.add_nodes_from(names, size=3)
    N.add_edge(names[0], names[1], **({weight: 7} if weight else {}))
    G = cls.from_networkx(N, weight=weight)
    for step in range(40):
        before, old = N.copy(), G
        k = int(rng.integers(0, 5))
        among = more if step % 4 == 0 else list(N)
        u, v = ([among[i] for i in rng.integers(0, len(among), k)] for _ in range(2))
        if step % 4 < 2:
            values = None if weight is None or step % 3 == 0 else rng.integers(1, 9, k) / 2
            G = G.with_edges(u, v, values, dup_op=None if values is None else binary.second)
            for i in range(k):
                data = N.get_edge_data(u[i], v[i], {weight: 1}) if values is None else None
                N.add_edge(u[i], v[i], **(data or {weight: values[i]}) if weight else {})
        elif step % 4 == 2:
            G = G.without_edges(u, v)
            N.remove_edges_from(zip(u, v, strict=True))
        else:
            G = G.without_nodes(u[:1])
            N.remove_nodes_from(u[:1])
        assert type(G) is cls
        for H, want in [(G, N), (old, before)]:
            assert (list(H), H.name) == (list(want), "G")
            assert nx.utils.graphs_equal(H.to_networkx(), want)


@each_class
def test_changes_to_weights(cls):
    G = cls.from_edges("ab", "bc")
    H = G.with_edges(["c"], ["d"], 2.5)
    assert {frozenset(e): w for *e, w in H.edges(data="weight")} == {
        frozenset("ab"): 1,
        frozenset("bc"): 1,
        frozenset("cd"): 2.5,
    }
    assert H.with_edges(["c"], ["d"])["c"]["d"]["weight"] == 2.5
    H = H.with_edges(["a", "a"], ["b", "b"], [1, 2], dup_op=binary.plus)
    assert H["a"]["b"]["weight"] == 4
    assert H.with_edges(["a"], ["b"], [2])["a"]["b"]["weight"] == 2
    with pytest.raises(ValueError, match="more than once with different values"):
        H.with_edges(["a", "a"], ["b", "b"], [1, 2])


@each_class
def test_changes_that_are_refused(cls):
    G = cls.from_edges(["ann", "bob"], ["bob", "cat"])
    for source, target in [("ann", "bob"), (["ann"], "b"), (1, 2)]:
        for change in [G.with_edges, G.without_edges]:
            with pytest.raises(TypeError, match="Expected a list of nodes; got"):
                change(source, target)
    for change in [lambda: G.without_edges(["ann"], ["bo"]), lambda: G.without_nodes(["bo"])]:
        with pytest.raises(KeyError, match="'bo' is not a node of the graph"):
            change()
    with pytest.raises(TypeError, match=r"give \['ann'\]"):
        G.without_nodes("ann")
    with pytest.raises(ValueError, match="2 sources and 1 targets"):
        G.without_edges(["ann", "bob"], ["cat"])
    pairs = cls.from_edges([("buyer", 1)], [("product", 5)])
    for change in [pairs.with_edges, pairs.without_edges]:
        with pytest.raises(TypeError, match=r"give \[\('buyer', 1\)\]"):
            change(("buyer", 1), ("product", 5))
    assert len(G.without_nodes(list(G))) == 0
    assert list(cls().with_edges(["b"], ["a"])) == ["b", "a"]


@pytest.mark.parametrize("values", [[7, 7, 0, 0], [0.5, 0.5, 2.0, 2.0], [True, True, False, False]])
@each_class
def test_a_graph_without_a_weight_holds_ones(cls, values):
    """However it is made, so that no algorithm can take what a Matrix held for weights."""
    rows, cols = [0, 1, 1, 2], [1, 0, 2, 1]
    A = Matrix.from_coo(rows, cols, values)
    G = cls(A, weight=None)
    old = copy.copy(G)
    old.__setstate__(old.__getstate__() | {"_A": A})  # as pickled before
    N = nx.path_graph(3, create_using=nx.DiGraph if G.is_directed() else nx.Graph)
    made = [
        G,
        old,
        cls.from_coo(rows, cols, values, weight=None),
        cls.from_edges(rows, cols, values, weight=None),
        cls.from_networkx(N, dtype=float),
        DiGraph(A, weight=None).to_undirected(),
        G.subgraph([0, 1]),
        nx.compose(G, G),
    ]
    for H in made:
        assert H.matrix.dtype == "INT64"
        assert set(H.matrix.to_coo()[2].tolist()) == {1}
    assert A.isequal(Matrix.from_coo(rows, cols, values), check_dtype=True)
    lengths = algorithms.distance_from(G, [0])
    assert lengths.to_coo()[1].tolist() == [0, 1, 2]


def test_a_product_without_entries():
    """SuiteSparse:GraphBLAS 10.5 still lists some of its rows, and has sums for them."""
    A = Matrix.from_coo([2, 5], [0, 0], [10, 20], nrows=32, ncols=32)
    empty = Matrix(int, 32, 32)
    empty.ss.config["format"] = "by_col"
    P = A.mxm(empty).new()
    G = DiGraph(P)
    assert G.matrix is P
    assert G.get_property("row_degrees+").nvals == 0
    assert ga.isolates(G).nvals == 32


def test_only_a_matrix_that_is_not_ones_is_replaced():
    ones = Matrix.from_coo([0, 1], [1, 0], 1)
    assert Graph(ones, weight=None).matrix is ones
    weights = Matrix.from_coo([0, 1], [1, 0], [2, 2])
    assert Graph(weights).matrix is weights


@each_class
def test_a_masked_entry_is_a_missing_value(cls):
    """NumPy would use what is under the mask."""
    masked = np.ma.array([1, 2], mask=[False, True])
    for make in [cls.from_coo, cls.from_edges]:
        with pytest.raises(ValueError, match="source has masked entries"):
            make(masked, [1, 2])
        with pytest.raises(ValueError, match="target has masked entries"):
            make([1, 2], masked)
        with pytest.raises(ValueError, match="values has masked entries"):
            make([1, 2], [2, 3], masked)
        assert make([0, 1], [1, 2], np.ma.array([1, 2])).number_of_edges() == 2


BIG = 2**53 + 1  # a float cannot hold it


@each_class
@pytest.mark.parametrize("values", [[BIG, 0.5], [0.5, BIG], [2**64 - 1, -1], [1, 2**70], [BIG, 1j]])
def test_no_integer_is_rounded(cls, values):
    for column in [values, np.array(values, object)]:
        with pytest.raises(ValueError, match="which would be rounded"):
            cls.from_coo([0, 1], [1, 2], column)


@each_class
def test_integers_beside_one_of_2_63_are_uint64(cls):
    """NumPy makes floats of such a list, which `from_edges` refused and `from_networkx` rounded."""
    N = nx.DiGraph if cls is DiGraph else nx.Graph
    for values in [[2**63, BIG], [np.int64(BIG), 2**64 - 1], [True, 2**63]]:
        M = N([("a", "b", {"weight": values[0]}), ("b", "c", {"weight": values[1]})])
        multi = (nx.MultiDiGraph if cls is DiGraph else nx.MultiGraph)(M)
        for G in [
            cls.from_edges("ab", "bc", values),
            cls.from_edges("ab", "bc", np.array(values, object)),
            cls.from_networkx(M),
            cls.from_networkx(multi, dup_op="plus"),
        ]:
            assert [G["a"]["b"]["weight"], G["b"]["c"]["weight"]] == values
            assert G.matrix.dtype == np.uint64
        assert cls.from_networkx(M, dtype=float).matrix.dtype == float
    # Nothing holds these, or they are floats
    M = N([("a", "b", {"weight": 2**63}), ("b", "c", {"weight": -1})])
    assert cls.from_networkx(M).matrix.dtype == float
    assert cls.from_edges("ab", "bc", [2.0**63, 5]).matrix.dtype == float


@pytest.mark.parametrize("order", ["<", ">"])
@each_class
def test_either_order_of_bytes(cls, order):
    """A FITS file has big-endian numbers, which pandas refuses."""
    one, other = np.array([5, 6], order + "i4"), np.array([6, 7], order + "u2")
    values = np.array([1.5, 2.5], order + "f8")
    expected = cls.from_edges([5, 6], [6, 7], [1.5, 2.5])
    for G in [
        cls.from_edges(one, other, values),
        cls.from_edges(one, other, values, nodes=np.array([5, 6, 7], order + "i8")),
        cls.from_coo([0, 1], [1, 2], values, id_to_key=np.array([5, 6, 7], order + "i8")),
        cls.from_edges([5], [6], [1.5]).with_edges(one[1:], other[1:], values[1:]),
    ]:
        assert nx.utils.graphs_equal(G.to_networkx(), expected.to_networkx())
        assert set(map(type, G)) == {int}
        v = G.list_to_vector(one, values=values)
        assert G.vector_to_dict(v) == {5: 1.5, 6: 2.5}


@each_class
def test_groups_named_by_integers_of_2_63(cls):
    """As floats, the first two are one number, and so were one group."""
    groups = {"a": 2**63, "b": 2**63 + 1, "c": 5}
    G = cls.from_edges("ab", "bc")
    labels = G.dict_to_vector(groups)
    assert labels.isequal(G.list_to_vector(list(groups), values=list(groups.values())))
    assert set(ga.contract(G, labels)) == {*groups.values()}
    assert G.vector_to_dict(labels) == groups


@each_class
def test_integers_that_fit_are_kept(cls):
    for values in [
        [BIG, 1],
        [2**53, 0.5],
        [2**63, 2**64 - 2**11],
        [True, 2.5],
        [np.True_, 2.5],
        [3, np.nan],
    ]:
        for column in [values, np.array(values, object)]:
            G = cls.from_coo([0, 1], [1, 2], column)
            got = [G.matrix[0, 1].new().value, G.matrix[1, 2].new().value]
            np.testing.assert_equal(got, values)


def test_errors_name_the_column():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"from": ["a", None], "to": ["b", "c"], "w": pd.array([BIG, None], "Int64")})
    with pytest.raises(
        ValueError, match=r"source \(the column 'from'\) has no label at position 1"
    ):
        Graph.from_edges(df["from"], df["to"])
    with pytest.raises(ValueError, match=r"values \(the column 'w'\) has <NA> at position 1"):
        Graph.from_edges(df["to"], df["to"], df["w"])
    with pytest.raises(TypeError, match=r"values \(the column 'to'\) must be numbers; got 'b'"):
        Graph.from_edges(df["to"], df["to"], df["to"])


@pytest.mark.parametrize("reciprocal", [False, True])
@pytest.mark.parametrize("op", ["plus", "max", "first", "minus"])
def test_to_undirected_combines_the_two_directions(op, reciprocal):
    combine = {
        "plus": lambda x, y: x + y,
        "max": max,
        "first": lambda x, y: x,
        "minus": lambda x, y: x - y,
    }[op]
    rng = np.random.default_rng(3)
    for dtype in [np.int8, np.int64, np.float32]:
        dense = rng.integers(60, 100, (8, 8)).astype(dtype)
        dense[rng.random((8, 8)) < 0.4] = 0
        G = DiGraph(Matrix.from_dense(dense, missing_value=0), id_to_key=list("abcdefgh"))
        expected = {}
        for i in range(8):
            for j in range(i, 8):  # the edge out of the earlier node comes first
                x, y = dense[i, j].item(), dense[j, i].item()
                if i == j and x:
                    expected[i, i] = x  # one edge, not two
                elif x and y:
                    expected[i, j] = combine(x, y)
                elif (x or y) and not reciprocal:
                    expected[i, j] = x or y
        for dup_op in [getattr(binary, op), op]:
            U = G.to_undirected(reciprocal, dup_op=dup_op)
            assert type(U) is Graph
            assert list(U) == list(G)
            Graph(U.matrix)  # it is symmetric
            edges = (array.tolist() for array in select.triu(U.matrix).new().to_coo())
            got = {(i, j): value for i, j, value in zip(*edges, strict=True)}
            assert got == expected


def test_to_undirected_takes_dup_op_by_name():
    G = DiGraph.from_coo([0, 1, 1], [1, 0, 2], [3, 1, 4])
    with pytest.raises(TypeError, match="pass `dup_op='min'`, by name"):
        G.to_undirected("min")


def test_to_undirected_with_dup_op():
    big = DiGraph.from_coo([0, 1], [1, 0], [2**62, 2**62])
    with pytest.raises(OverflowError, match=r"add up to, 2\*\*63"):
        big.to_undirected(dup_op=binary.plus)
    assert big.to_undirected(dup_op=binary.max)[0][1] == {"weight": 2**62}
    G = DiGraph.from_coo([0, 1], [1, 0], [2**31, 2**31])
    assert G.to_undirected(dup_op="times")[0][1] == {"weight": 2**62}
    big = DiGraph.from_coo([0, 1], [1, 0], [2**32, 2**32])  # the product is 0 in 64 bits
    with pytest.raises(OverflowError, match=r"a product of 2\*\*63"):
        big.to_undirected(dup_op="times")
    G = DiGraph.from_coo([0, 1], [1, 0], [1, 2])
    with pytest.raises(NotImplementedError, match="`dup_op` to combine them"):
        G.to_undirected(as_view=True)
    assert G.to_undirected(as_view=True, dup_op=binary.plus)[0][1] == {"weight": 3}
    # One of the two fits their type, but a sum may not
    G = DiGraph.from_coo([0, 1], [1, 0], np.array([100, 90], np.int8))
    assert G.to_undirected(dup_op=binary.max).matrix.dtype == np.int8
    assert G.to_undirected(dup_op=monoid.plus)[0][1] == {"weight": 190}
    # Each edge of a graph without weights counts 1, a self-loop too
    G = DiGraph.from_coo([0, 1, 1, 2], [1, 0, 2, 2])
    for op, count in [("plus", 2), (binary.max, 1)]:
        U = G.to_undirected(dup_op=op)
        assert list(U.edges(data="weight")) == [(0, 1, count), (1, 2, 1), (2, 2, 1)]
        R = G.to_undirected(reciprocal=True, dup_op=op)
        assert list(R.edges(data="weight")) == [(0, 1, count), (2, 2, 1)]
    assert G.to_undirected()[0][1] == {}


@pytest.mark.parametrize("cls", [Graph, DiGraph])
def test_with_matrix(cls):
    G = cls.from_edges(["a", "b"], ["b", "c"], [2, 4], weight="miles", place="here")
    G._node_attrs = {"color": {"a": "red"}}
    H = G.with_matrix(1 / G.matrix)  # an expression
    assert type(H) is cls
    assert list(H) == ["a", "b", "c"]
    assert H["a"]["b"] == {"miles": 0.5}
    assert H["b"]["c"] == {"miles": 0.25}
    assert H.graph == {"place": "here"}
    assert H.nodes["a"] == {"color": "red"}
    assert G["a"]["b"] == {"miles": 2}
    # Other edges, and no weights
    fewer = G.with_matrix(G.matrix.select(">", 2))
    assert list(fewer) == ["a", "b", "c"]
    assert list(fewer.edges) == [("b", "c")]
    assert G.with_matrix(G.matrix.dup(bool))["a"]["b"] == {}
    unweighted = cls.from_edges(["a"], ["b"])
    assert unweighted.with_matrix(2.5 * unweighted.matrix)["a"]["b"] == {"weight": 2.5}
    if cls is DiGraph:
        assert G.with_matrix(G.matrix.T)["b"]["a"] == {"miles": 2}


@each_class
def test_subgraph_of_takes_what_fits(cls):
    A = Matrix.from_coo([0, 1], [1, 0], [5, 5])
    for G, names in [(cls.from_edges("ab", "bc"), "abc"), (cls.from_coo([0, 1], [1, 2]), range(3))]:
        for rows in [[2, 0], (2, 0), np.array([2, 0]), np.array([2, 0], ">u2")]:
            assert list(G.subgraph_of(A, rows)) == [names[2], names[0]]
        assert len(G.subgraph_of(Matrix(int, 0, 0), [])) == 0
        for rows, message in [
            ([0, 0], "more than once"),
            (np.array([2, 2], np.uint64), "more than once"),
            ([-1, 0], "negative row number: -1"),
            ([3, 1], "row 3, but there are 3 nodes"),
            (np.ma.array([0, 2], mask=[False, True]), "masked"),
            ({0, 2}, "must be a list or a 1-dimensional array"),
        ]:
            with pytest.raises(ValueError, match=f"indices .*{message}"):
                G.subgraph_of(A, rows)
        for mask in [[True, False], np.array([True, False])]:
            with pytest.raises(TypeError, match=r"indices must hold row numbers.*flatnonzero"):
                G.subgraph_of(A, mask)
        with pytest.raises(TypeError, match="Vector"):
            G.subgraph_of(A, Vector.from_coo([0, 1], True))
        for B, rows in [(A, None), (A, [1]), (A, [0, 1, 2]), (Matrix(int, 2, 3), [0, 1])]:
            n = 3 if rows is None else len(rows)
            message = f"There are {n} nodes, and the matrix is {B.nrows} x {B.ncols}"
            with pytest.raises(ValueError, match=message):
                G.subgraph_of(B, rows)


@pytest.mark.parametrize("nodes", [["a", "b", "c"], [0, 1, 2], None])
@each_class
def test_what_is_under_a_mask_is_not_used(cls, nodes):
    G = cls.from_coo([0, 1], [1, 2], id_to_key=nodes)
    some, hidden = np.array(list(G))[[0, 2]], [False, True]
    for call in [G.list_to_ids, G.list_to_vector, G.without_nodes, partial(ga.distance_from, G)]:
        with pytest.raises(ValueError, match="nodes has masked entries"):
            call(np.ma.array(some, mask=hidden))
        call(np.ma.array(some, mask=[False, False]))
    with pytest.raises(ValueError, match="values has masked entries"):
        G.list_to_vector(some, values=np.ma.array([5, 7], mask=hidden))


class _ArrowColumn:
    """Does as an array of pyarrow's, so that the tests below need no pyarrow."""

    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __iter__(self):
        return (object() for _ in self.items)  # its scalars are equal to nothing else

    def __array__(self, dtype=None, copy=None):
        # The last item for a null, as in an array of chunks that are encoded as a dictionary
        items = [self.items[-1] if item is None else item for item in self.items]
        return np.array(items, "datetime64[D]" if isinstance(items[0], date) else dtype)

    def is_null(self):
        return [item is None for item in self.items]

    def to_pylist(self):
        return self.items


def _pyarrow_column(items):
    pa = pytest.importorskip("pyarrow")
    return pa.chunked_array([pa.array(items).dictionary_encode()])


def _polars_column(items):
    return pytest.importorskip("polars").Series(items)


each_column = pytest.mark.parametrize("column", [_ArrowColumn, _pyarrow_column, _polars_column])


@each_column
@each_class
def test_a_null_is_a_missing_value(cls, column):
    null = column([0, None, 2])
    G = cls.from_coo([0, 1], [1, 2])
    for call, name in [
        (lambda: cls.from_coo(null, [1, 2, 0]), "source"),
        (lambda: cls.from_coo([1, 2, 0], null), "target"),
        (lambda: cls.from_coo([0, 1, 2], [1, 2, 0], null), "values"),
        (lambda: cls.from_coo([0], [1], n=3, id_to_key=null), "id_to_key"),
        (lambda: cls.from_edges(null, [1, 2, 0]), "source"),
        (lambda: cls.from_edges([0], [2], nodes=null), "nodes"),
        (lambda: G.with_edges([1, 2, 0], null), "target"),
        (lambda: G.list_to_ids(null), "nodes"),
        (lambda: G.list_to_vector([0, 1, 2], values=null), "values"),
        (lambda: G.subgraph_of(G.matrix, null), "indices"),
    ]:
        with pytest.raises(ValueError, match=rf"^{name}\b.* has masked entries or nulls"):
            call()


@each_column
@each_class
def test_columns_give_labels_that_python_finds(cls, column):
    days = [date(2020, 1, day) for day in (1, 2, 3)]
    by_day = cls.from_edges(column(days[:2]), column(days[1:]))
    assert list(by_day) == days
    for G in [by_day, cls.from_edges("ab", "bc"), cls.from_coo([0, 1], [1, 2])]:
        first, _, last = G
        nodes = column([last, first])
        assert G.list_to_ids(nodes).tolist() == [2, 0]
        assert list(G.subgraph(nodes)) == [first, last]
        assert G.set_to_vector(nodes, ignore_extra=True).to_coo()[0].tolist() == [0, 2]


def test_with_matrix_refuses_another_size():
    G = Graph.from_coo([0, 1], [1, 2], [2, 4])
    with pytest.raises(ValueError, match="There are 3 nodes, and the matrix is 2 x 2"):
        G.with_matrix(Matrix(float, 2, 2))
    with pytest.raises(ValueError, match="must be symmetric"):
        G.with_matrix(select.triu(G.matrix))
    for A in [np.ones((3, 3)), Vector(float, 3)]:
        with pytest.raises(TypeError, match="wraps a graphblas"):
            G.with_matrix(A)
