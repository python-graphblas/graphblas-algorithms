"""The node map and node set classes, and the conversions that build them.

Scalar types are asserted with `type()`: a numpy scalar compares equal to its Python
counterpart, so an equality assertion would pass on the defect.
"""

import ast
from collections.abc import Mapping

import numpy as np
import pytest
from graphblas import Matrix, Vector

from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.nodemap import NodeMap, NodeNodeMap, VectorMap, VectorNodeMap
from graphblas_algorithms.classes.nodeset import NodeSet

nx = pytest.importorskip("networkx")


@pytest.mark.parametrize("dtype", [int, float], ids=["int", "float"])
def test_vector_to_dict_returns_python_scalars(dtype):
    """`json.dumps` refuses a numpy scalar, and NetworkX rejects one in a result."""
    GB = to_graph(nx.path_graph(3))
    degrees = GB.get_property("degrees+").dup(dtype=dtype)
    assert {type(v) for v in GB.vector_to_dict(degrees).values()} == {dtype}


def test_vector_to_dict_keys_are_the_graph_s_own_node_objects():
    G = nx.Graph([("a", "b"), ("b", "c")])
    GB = to_graph(G)
    as_dict = GB.vector_to_dict(GB.get_property("degrees+"))
    assert set(as_dict) == set(G)
    assert {type(k) for k in as_dict} == {str}


@pytest.mark.parametrize("by_index", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("shape", [(0, 0), (3, 3)], ids=["null", "no entries"])
def test_matrix_to_dicts_of_a_matrix_with_no_entries(shape, by_index):
    GB = to_graph(nx.empty_graph(shape[0]))
    use_row_index, use_column_index = by_index
    A = Matrix(float, *shape)
    got = GB.matrix_to_dicts(A, use_row_index=use_row_index, use_column_index=use_column_index)
    assert got == {}
    assert GB.matrix_to_dicts(A.T) == {}


@pytest.mark.parametrize("weighted", [False, True], ids=["iso", "valued"])
def test_matrix_to_dicts_keys_rows_and_columns_by_node(weighted):
    """An unweighted graph's matrix is stored with one value for all its entries."""
    G = nx.Graph([("a", "b", {"w": 2}), ("b", "c", {"w": 3})])
    G.add_node("d")
    GB = to_graph(G, weight="w" if weighted else None)
    assert GB._A.ss.is_iso is not weighted
    want = {
        u: {v: data["w"] if weighted else 1 for v, data in nbrs.items()}
        for u, nbrs in G.adj.items()
    }
    assert GB.matrix_to_dicts(GB._A) == {u: nbrs for u, nbrs in want.items() if nbrs}
    assert GB.matrix_to_dicts(GB._A.T) == GB.matrix_to_dicts(GB._A)


def a_node_map(fill_value=None):
    """Keys 0, 1, 2 with entries at 0 and 2, so key 1 has no stored value."""
    return NodeMap(
        Vector.from_coo([0, 2], [10.0, 30.0], size=3, name="m"),
        fill_value=fill_value,
        key_to_id={0: 0, 1: 1, 2: 2},
    )


@pytest.mark.parametrize("fill_value", [None, 0.0])
def test_deleting_a_key_removes_it(fill_value):
    """With a fill value every key reads as present, so deleting one has to record the hole."""
    m = a_node_map(fill_value=fill_value)
    size = len(m)
    del m[0]
    assert 0 not in m
    assert m.get(0) is None
    with pytest.raises(KeyError):
        m[0]
    assert 0 not in list(m)
    assert len(m) == size - 1


def test_deleting_a_key_with_no_stored_value_raises():
    m = a_node_map()
    assert 1 not in m
    with pytest.raises(KeyError):
        del m[1]


@pytest.mark.parametrize("fill_value", [None, 0.0])
def test_deleting_a_key_twice_or_one_the_graph_lacks_raises(fill_value):
    m = a_node_map(fill_value=fill_value)
    del m[2]
    with pytest.raises(KeyError):
        del m[2]
    with pytest.raises(KeyError):
        del m[9]


def test_setdefault_stores_what_it_returns():
    m = a_node_map()
    assert m.setdefault(1, 5.0) == 5.0
    assert m[1] == 5.0
    assert m.setdefault(0, 99.0) == 10.0  # an existing key is left alone, as dict does
    assert m[0] == 10.0


def test_setdefault_with_a_none_default_raises_as_storing_none_does():
    """A vector of numbers cannot hold None; returning it unstored would be the worse answer."""
    m = a_node_map()
    with pytest.raises(TypeError):
        m[1] = None
    with pytest.raises(TypeError):
        m.setdefault(1, None)
    assert 1 not in m


def test_setting_a_key_the_graph_does_not_have_raises():
    """Inherent: the vector is sized to the graph's nodes."""
    with pytest.raises(KeyError):
        a_node_map()["absent"] = 1.0


@pytest.mark.parametrize("fill_value", [None, 0.0])
@pytest.mark.parametrize(
    "store",
    [
        lambda m: m.__setitem__(0, 7.0),
        lambda m: m.setdefault(0, 7.0),
        lambda m: m.update({0: 7.0}),
    ],
    ids=["assignment", "setdefault", "update"],
)
def test_storing_a_deleted_key_brings_it_back(fill_value, store):
    m = a_node_map(fill_value=fill_value)
    del m[0]
    store(m)
    assert 0 in m
    assert m[0] == 7.0
    assert m.get(0) == 7.0
    assert 0 in list(m)


def _maps():
    """One map of each node-keyed class over keys 0, 1, 2."""
    A = Matrix.from_coo([0, 0, 2], [1, 2, 0], [1.0, 2.0, 3.0], nrows=3, ncols=3)
    key_to_id = {0: 0, 1: 1, 2: 2}
    return {
        "NodeMap": a_node_map(),
        "NodeMap with a fill value": a_node_map(fill_value=0.0),
        "VectorNodeMap": VectorNodeMap(A.dup(), key_to_id=key_to_id),
        "NodeNodeMap": NodeNodeMap(A.dup(), key_to_id=key_to_id),
        "NodeNodeMap with a fill value": NodeNodeMap(A.dup(), fill_value=0, key_to_id=key_to_id),
    }


@pytest.mark.parametrize("name", sorted(_maps()))
def test_a_key_the_graph_does_not_have_is_not_in_the_map(name):
    m = _maps()[name]
    assert "absent" not in m
    assert m.get("absent") is None
    assert m.get("absent", 5) == 5
    with pytest.raises(KeyError):
        m["absent"]


@pytest.mark.parametrize("name", ["NodeNodeMap", "NodeNodeMap with a fill value"])
def test_node_node_map_get_returns_the_row(name):
    m = _maps()[name]
    assert dict(m.get(0)) == dict(m[0])


@pytest.mark.parametrize("name", ["VectorNodeMap", "NodeNodeMap", "NodeNodeMap with a fill value"])
def test_deleting_a_row_removes_it(name):
    m = _maps()[name]
    size = len(m)
    del m[0]
    assert 0 not in m
    assert m.get(0) is None
    with pytest.raises(KeyError):
        m[0]
    assert 0 not in list(m)
    assert len(m) == size - 1
    with pytest.raises(KeyError):
        del m[0]


def test_storing_a_deleted_row_brings_it_back():
    m = _maps()["NodeNodeMap with a fill value"]
    del m[0]
    m[0] = {1: 5.0}
    assert 0 in m
    assert m[0][1] == 5.0


def test_floyd_warshall_s_answer_deletes_like_networkx_s():
    """Its map has a fill value (inf), so every row reads as present until one is deleted."""
    G = nx.path_graph(3)
    ours = nx.floyd_warshall(G, backend="graphblas")
    theirs = nx.floyd_warshall(G)
    del ours[0]
    del theirs[0]
    assert {u: dict(row) for u, row in ours.items()} == {u: dict(row) for u, row in theirs.items()}


def as_dicts(m):
    return {key: dict(val) if isinstance(val, Mapping) else val for key, val in m.items()}


@pytest.mark.parametrize("name", sorted(_maps()))
def test_a_map_prints_as_its_dict(name):
    m = _maps()[name]
    assert repr(m) == repr(as_dicts(m))
    assert str(m) == repr(m)


def test_a_vector_map_and_a_node_set_print_as_a_dict_and_a_set():
    v = Vector.from_coo([0, 2], [1, 5], size=3)
    assert repr(VectorMap(v)) == "{0: 1, 2: 5}"
    nodes = NodeSet(v, key_to_id={"a": 0, "b": 1, "c": 2})
    assert repr(nodes) == "{'a', 'c'}"
    assert ast.literal_eval(repr(nodes)) == set(nodes)
    nodes.clear()
    assert repr(nodes) == "set()"


def test_a_result_over_every_node_of_a_large_graph_prints_its_first_entries():
    """Past 1000 entries in all, the first three at each level, then "...", as numpy does."""
    m = NodeMap(Vector.from_dense(np.arange(1000)))
    assert repr(m) == repr(dict(m))
    m = NodeMap(Vector.from_dense(np.arange(1001)))
    assert repr(m) == "{0: 0, 1: 1, 2: 2, ...}"
    nodes = NodeSet(Vector.from_dense(np.ones(1001, bool)))
    assert repr(nodes) == "{0, 1, 2, ...}"
    # 40 rows of 40: each row is short, but the whole is not.
    ours = nx.floyd_warshall(nx.path_graph(40), backend="graphblas")
    assert repr(ours) == (
        "{0: {0: 0, 1: 1, 2: 2, ...}, 1: {0: 1, 1: 0, 2: 1, ...}, 2: {0: 2, 1: 1, 2: 0, ...}, ...}"
    )
    ours = nx.floyd_warshall(nx.path_graph(30), backend="graphblas")
    assert repr(ours) == repr(as_dicts(ours))


@pytest.mark.parametrize("cls", [VectorNodeMap, NodeNodeMap])
def test_a_map_of_short_rows_counts_every_entry_toward_the_threshold(cls):
    """40 rows of 40 hold 1600 entries in all, so the map is summarized though it has 40 keys."""
    m = cls(Matrix.from_dense(np.ones((40, 40), int)), key_to_id={i: i for i in range(40)})
    assert len(m) == 40
    assert repr(m) == (
        "{0: {0: 1, 1: 1, 2: 1, ...}, 1: {0: 1, 1: 1, 2: 1, ...}, 2: {0: 1, 1: 1, 2: 1, ...}, ...}"
    )


def test_a_fill_value_counts_toward_the_threshold():
    """With a fill value each row prints every node, though the matrix stores only the diagonal."""
    ours = nx.floyd_warshall(nx.empty_graph(40), backend="graphblas")
    assert ours.matrix.nvals == 40
    assert repr(ours) == (
        "{0: {0: 0, 1: inf, 2: inf, ...}, 1: {0: inf, 1: 0, 2: inf, ...}, "
        "2: {0: inf, 1: inf, 2: 0, ...}, ...}"
    )
    ours = nx.floyd_warshall(nx.empty_graph(30), backend="graphblas")
    assert repr(ours) == repr(as_dicts(ours))
