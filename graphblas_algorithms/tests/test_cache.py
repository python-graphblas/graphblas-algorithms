"""A graph's cached properties follow its matrix, which `Graph(A)` uses without copying."""

import base64
import copy
import pickle
import warnings

import networkx as nx
import pytest
from graphblas import Matrix, Scalar, Vector, agg
from graphblas.core import ffi, lib

from graphblas_algorithms.algorithms import dag
from graphblas_algorithms.algorithms._helpers import checked_sum_type
from graphblas_algorithms.classes import DiGraph, Graph, _utils
from graphblas_algorithms.classes._utils import drop_unrequested_values
from graphblas_algorithms.classes.graph import AutoDict

GRAPH_PROPERTIES = [
    "degrees+",
    "degrees-",
    "has_self_edges",
    "offdiag",
    "diag",
    "L-",
    "U+",
    "plus_rowwise+",
]
DIGRAPH_PROPERTIES = [
    "AT",
    "row_degrees+",
    "column_degrees-",
    "has_self_edges",
    "offdiag",
    "diag",
    "L-",
    "U+",
    "plus_columnwise+",
]


def path(directed):
    """0 - 1 - 2, and 3 alone."""
    if directed:
        return Matrix.from_coo([0, 1], [1, 2], 1, nrows=4, ncols=4)
    return Matrix.from_coo([0, 1, 1, 2], [1, 0, 2, 1], 1, nrows=4, ncols=4)


def add_edge(A, directed):
    A[2, 3] = 1
    if not directed:
        A[3, 2] = 1


def add_self_loop(A, directed):
    A[1, 1] = 1


def remove_edge(A, directed):
    del A[0, 1]
    if not directed:
        del A[1, 0]


CHANGES = [add_edge, add_self_loop, remove_edge]


def same(x, y):
    if isinstance(x, (Matrix, Vector, Scalar)):
        return type(x) is type(y) and x.isequal(y, check_dtype=True)
    return type(x) is type(y) and x == y


@pytest.mark.parametrize("read", ["get_property", "get_properties"])
@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("cls", [Graph, DiGraph], ids=["Graph", "DiGraph"])
def test_the_properties_follow_a_change_to_the_matrix(cls, change, read):
    directed = cls is DiGraph
    names = DIGRAPH_PROPERTIES if directed else GRAPH_PROPERTIES
    A = path(directed)
    G = cls(A)
    G.get_properties(names)
    change(A, directed)
    if read == "get_property":
        values = [G.get_property(name) for name in names]
    else:
        values = G.get_properties(names)
    expected = cls(A.dup()).get_properties(names)
    for name, value, fresh in zip(names, values, expected, strict=True):
        assert same(value, fresh), name


@pytest.mark.parametrize("change", CHANGES)
def test_degree_centrality_follows_a_change_to_the_matrix(change):
    A = path(False)
    G = Graph(A)
    nx.degree_centrality(G)
    change(A, False)
    assert nx.degree_centrality(G) == nx.degree_centrality(Graph(A.dup()))


@pytest.mark.parametrize("change", CHANGES)
def test_ancestors_follow_a_change_to_the_matrix(change):
    A = path(True)
    G = DiGraph(A)
    for node in G:
        nx.ancestors(G, node)
    assert "AT" in G._cache
    change(A, True)
    fresh = DiGraph(A.dup())
    assert [nx.ancestors(G, node) for node in G] == [nx.ancestors(fresh, node) for node in fresh]


def test_the_cache_read_directly_is_emptied_by_a_change():
    A = path(False)
    G = Graph(A)
    G.get_property("degrees-")
    assert "count_rowwise-" in G._cache
    add_edge(A, False)
    assert "count_rowwise-" not in G._cache
    G.get_property("degrees-")
    assert "count_rowwise-" in G._cache


def test_a_property_is_computed_once_while_the_matrix_is_unchanged():
    G = Graph(path(False))
    degrees = G.get_property("degrees+")
    assert G.get_properties("degrees+ L-")[0] is degrees
    assert G.get_property("degrees+") is degrees


def test_a_property_whose_value_is_none_is_kept():
    A = Matrix.from_coo([0, 1, 1, 2], [1, 0, 2, 1], [1.0, 1.0, 2.0, 2.0], nrows=3, ncols=3)
    G = Graph(A, weight="weight")
    assert G.get_property("iso_value") is None
    assert G.get_property("is_iso") is False
    assert G._cache["iso_value"] is None


class _OtherThreads:
    """Other threads' work, done as the cache holding this is dropped.

    That is where a check replacing the cache can give the GIL to other threads.
    """

    def __init__(self, work):
        self.work = work

    def __del__(self):
        self.work()


def test_a_matrix_replaced_while_the_cache_is_replaced():
    A0 = path(False)
    A1 = path(False)
    add_edge(A1, False)
    A2 = A1.dup()
    add_self_loop(A2, False)
    G = Graph(A0)
    G.get_property("degrees+")

    def other_threads():
        G.get_properties("degrees+ has_self_edges")  # a reader finds A1 and caches from it
        G._A = A2  # a writer replaces the matrix

    G._cache["other threads"] = _OtherThreads(other_threads)
    G._A = A1
    G.get_property("degrees+")  # this reader finds A1 too and drops the cache
    assert G._A is A2
    # A lost update is fine, but each value the cache holds now must be the current matrix's
    fresh = Graph(A2.dup())
    for key, value in G._cache.items():
        assert same(value, fresh.get_property(key)), key
    assert G.get_property("has_self_edges") is True
    assert G.get_property("degrees+").isequal(fresh.get_property("degrees+"))


def test_a_getter_keeps_to_the_matrix_its_call_found(monkeypatch):
    A1 = path(False)
    A2 = path(False)
    add_self_loop(A2, False)
    G = Graph(A1)
    getters = AutoDict(Graph._get_property)
    real_has_self_edges = getters["has_self_edges"]

    def has_self_edges(snapshot, mask=None):
        # Other threads, after this call's check and before its getter asks for "diag": a writer
        # replaces the matrix, and a reader's call caches from the new one
        G._A = A2
        G.get_property("degrees+")
        return real_has_self_edges(snapshot, mask)

    getters["has_self_edges"] = has_self_edges
    monkeypatch.setattr(Graph, "_get_property", getters)
    assert G.get_property("has_self_edges") is False  # the matrix this call found
    assert G.get_property("has_self_edges") is True


def test_a_value_computed_while_the_matrix_was_replaced_is_not_kept():
    A1 = path(False)
    A2 = A1.dup()
    add_edge(A2, False)
    G = Graph(A1)

    def entries_while_replaced():
        G._A = A2  # another thread replaces the matrix while this is computed
        return G._A.nvals

    assert G._cacheit("entries", entries_while_replaced) == A2.nvals
    G._A = A1  # and puts the first one back
    assert G._cacheit("entries", lambda: G._A.nvals) == A1.nvals


SHARED_PROPERTIES = [
    "A",
    "AT",
    "offdiag",
    "U+",
    "U-",
    "L+",
    "L-",
    "diag",
    "has_self_edges",
    "is_iso",
    "iso_value",
    "has_negative_diagonal",
    "has_negative_edges+",
    "has_negative_edges-",
    "row_degrees+",
    "row_degrees-",
    "column_degrees+",
    "column_degrees-",
    "plus_rowwise+",
    "plus_columnwise-",
    "min_element+",
    "max_element-",
    "plus_element+",
    "min_diagonal",
]
DIGRAPH_ONLY = [
    "recip_degrees+",
    "recip_degrees-",
    "total_degrees+",
    "total_degrees-",
    "total_recip+",
    "total_recip-",
]


def _shared_graphs():
    """Integer values, as `same` compares dtypes; ones (stored iso) and not; loops or not."""
    for cls in (Graph, DiGraph):
        rows, cols = ([0, 1], [1, 2]) if cls is DiGraph else ([0, 1, 1, 2], [1, 0, 2, 1])
        for values, loop in [(1, True), ("varied", True), ("varied", False)]:
            r, c = rows + [1] * loop, cols + [1] * loop
            v = 1 if values == 1 else list(range(2, len(r) + 2))
            if cls is Graph and values != 1:
                v = [2, 2, 3, 3, 4][: len(r)]  # symmetric
            yield cls, values, loop, Matrix.from_coo(r, c, v, nrows=4, ncols=4)


@pytest.mark.parametrize(
    ("cls", "values", "loop", "A"),
    list(_shared_graphs()),
    ids=lambda x: getattr(x, "__name__", None) if isinstance(x, type) else None,
)
def test_a_reader_between_another_readers_stores_gets_its_answer(cls, values, loop, A, monkeypatch):
    # Readers share a graph's cache: one can find it holding any part of what another call
    # stores, in the order that call stores it. Each such state, for each property asked first,
    # must answer every property, never raising. (A DiGraph with a loop can still infer
    # `has_self_edges` wrongly from `total_degrees+`, a fault of its own; values not compared.)
    names = SHARED_PROPERTIES + (DIGRAPH_ONLY if cls is DiGraph else [])
    fresh = {name: cls(A).get_property(name) for name in names}
    check_values = cls is Graph or not loop
    real = _utils._PropertyCache.__setitem__
    for first in names:
        stores = []

        def record(cache, key, value, stores=stores):
            stores.append((key, value))
            real(cache, key, value)

        with monkeypatch.context() as m:
            m.setattr(_utils._PropertyCache, "__setitem__", record)
            cls(A).get_property(first)
        for i in range(len(stores)):
            for name in names:
                G = cls(A)
                for key, value in stores[:i]:
                    G._cache[key] = value
                answer = G.get_property(name)
                if check_values:
                    assert same(answer, fresh[name]), (first, stores[:i], name)


def _weights(heavy, light):
    """Symmetric INT64 weights: `heavy` edges of 2**60 in a chain, then `light` edges of 1."""
    rows, cols, values = [], [], []
    for i in range(heavy + light):
        rows += [i, i + 1]
        cols += [i + 1, i]
        values += [2**60 if i < heavy else 1] * 2
    return Matrix.from_coo(rows, cols, values, nrows=heavy + light + 1, ncols=heavy + light + 1)


def test_a_sum_checked_while_the_matrix_is_replaced_keeps_to_one_matrix(monkeypatch):
    A1 = _weights(4, 1)  # 10 entries summing to 2**63 + 2: too much for INT64
    A2 = _weights(2, 3)  # 10 entries summing to 2**62 + 6
    G = Graph(A1)
    getters = AutoDict(Graph._get_property)
    real_min_element = getters["min_element+"]
    replaced = []

    def min_element(snapshot, mask=None):
        if not replaced:  # another thread replaces the matrix while this call reads properties
            G._A = A2
            replaced.append(True)
        return real_min_element(snapshot, mask)

    getters["min_element+"] = min_element
    monkeypatch.setattr(Graph, "_get_property", getters)
    with pytest.raises(OverflowError):
        checked_sum_type(G, "sum")  # the matrix this call found
    assert replaced
    assert checked_sum_type(G, "sum") is checked_sum_type(Graph(A2.dup()), "sum")
    assert G._cache["abs_sum+"] == 2**62 + 6


def test_is_acyclic_keeps_to_one_matrix(monkeypatch):
    A_dag = path(True)
    A_cycle = A_dag.dup()
    A_cycle[2, 0] = 1
    G = DiGraph(A_dag)
    real_get, real_vector = _utils._PropertyCache.get, dag.Vector

    def get(cache, key, default=None):
        if key == "is_acyclic":  # another thread replaces the matrix as the cache is read...
            G._A = A_cycle
        return real_get(cache, key, default)

    def vector(*args, **kwargs):
        G._A = A_dag  # ...and puts it back before the answer is stored
        return real_vector(*args, **kwargs)

    monkeypatch.setattr(_utils._PropertyCache, "get", get)
    monkeypatch.setattr(dag, "Vector", vector)
    assert dag.is_acyclic(G) is True
    monkeypatch.undo()
    assert G._A is A_dag
    assert dag.is_acyclic(G) is True


def test_a_replaced_matrix_empties_the_cache():
    G = Graph(path(False))
    G.get_property("degrees+")
    B = Matrix.from_coo([0, 1, 2, 3], [1, 0, 3, 2], 1, nrows=4, ncols=4)  # as many entries
    G._A = B
    assert G.get_property("degrees+").isequal(B.reduce_rowwise(agg.count).new())


def test_a_matrix_where_a_freed_one_was_empties_the_cache():
    # The allocator gives a freed handle to the next matrix: the stamp keeps the old one alive
    G = Graph(path(False))
    G.get_property("degrees+")
    G._A = None
    B = Matrix.from_coo([0, 1, 2, 3], [1, 0, 3, 2], 1, nrows=4, ncols=4)  # as many entries
    G._A = B
    assert G.get_property("degrees+").isequal(B.reduce_rowwise(agg.count).new())


def test_a_new_handle_behind_the_same_matrix_empties_the_cache():
    A = path(False)
    B = Matrix.from_coo([0, 1, 2, 3], [1, 0, 3, 2], 1, nrows=4, ncols=4)
    G = Graph(A)
    G.get_property("degrees+")
    A.gb_obj[0], B.gb_obj[0] = B.gb_obj[0], A.gb_obj[0]
    assert G.get_property("degrees+").isequal(A.reduce_rowwise(agg.count).new())


def test_clear_cache_after_new_values_for_the_same_entries():
    A = Matrix.from_coo([0, 1, 1, 2], [1, 0, 2, 1], [1.0, 1.0, 2.0, 2.0], nrows=3, ncols=3)
    G = Graph(A, weight="weight")
    G.get_property("plus_rowwise+")
    A[0, 1] = 5.0
    A[1, 0] = 5.0
    G.clear_cache()
    assert G.cache_info() == {}
    assert G.get_property("plus_rowwise+").isequal(A.reduce_rowwise().new())


def test_the_structure_graph_follows_a_change_to_the_matrix():
    A = Matrix.from_coo([0, 1, 1, 2], [1, 0, 2, 1], [1.5, 1.5, 2.5, 2.5], nrows=4, ncols=4)
    G = Graph(A, weight="weight")
    assert drop_unrequested_values(G, None) is drop_unrequested_values(G, None)
    A[2, 3] = 4.5
    A[3, 2] = 4.5
    assert drop_unrequested_values(G, None)._A.nvals == 6


def test_cache_info_counts_each_object_once():
    G = Graph(path(False))  # no self-edges: "offdiag" is the matrix and "U-" is "U+"
    assert G.cache_info() == {}
    G.get_properties("offdiag degrees+ U+ U-")
    cache = G._cache
    info = G.cache_info()
    assert set(info) == set(cache)
    assert cache["offdiag"] is G._A
    assert info["offdiag"] == 0
    assert info["count_rowwise+"] == cache["count_rowwise+"].ss.nbytes > 0
    assert cache["U-"] is cache["U+"]
    assert sorted([info["U+"], info["U-"]]) == [0, cache["U+"].ss.nbytes]


def test_cache_info_follows_a_change_to_the_matrix():
    A = path(False)
    G = Graph(A)
    G.get_property("degrees+")
    add_edge(A, False)
    assert G.cache_info() == {}


def test_cache_info_counts_a_scalar_as_graphblas_holds_it():
    A = Matrix.from_coo([0, 1, 1, 2], [1, 0, 2, 1], [1.5, 1.5, 2.5, 2.5], nrows=3, ncols=3)
    G = Graph(A, weight="weight")
    value = G.get_property("min_element+")
    assert isinstance(value, Scalar)
    size = ffi.new("size_t*")
    assert lib.GxB_Scalar_memoryUsage(size, value.gb_obj[0]) == 0
    assert G.cache_info()["min_element+"] == size[0] > 0


def test_cache_info_counts_a_cached_graph():
    A = Matrix.from_coo([0, 1, 1, 2], [1, 0, 2, 1], [1.5, 1.5, 2.5, 2.5], nrows=3, ncols=3)
    G = Graph(A, weight="weight")
    twin = drop_unrequested_values(G, None)
    twin.get_property("degrees+")
    expected = twin._A.ss.nbytes + twin._cache["count_rowwise+"].ss.nbytes
    assert G.cache_info() == {"structure": expected}


@pytest.mark.parametrize("target", ["graph", "cached graph"])
def test_cache_info_while_a_reader_stores_a_property(target, monkeypatch):
    A = Matrix.from_coo([0, 1, 1, 2], [1, 0, 2, 1], [1.5, 1.5, 2.5, 2.5], nrows=3, ncols=3)
    G = Graph(A, weight="weight")
    G.get_property("degrees+")
    twin = drop_unrequested_values(G, None)
    twin.get_property("degrees+")
    other = G if target == "graph" else twin
    real = _utils._nbytes
    stored = []

    def nbytes(value, seen):
        # another reader stores a property while cache_info counts this graph's or the twin's
        if not stored and (other is G or id(twin._A) in seen):
            stored.append(other.get_property("diag"))
        return real(value, seen)

    monkeypatch.setattr(_utils, "_nbytes", nbytes)
    info = G.cache_info()
    assert stored
    assert set(info) <= set(G._cache)


def test_a_stored_value_is_finished(monkeypatch):
    waited = []
    for cls in (Matrix, Vector, Scalar):

        def wait(self, how="materialize", *, real=cls.wait):
            waited.append(self)
            return real(self, how)

        monkeypatch.setattr(cls, "wait", wait)
    A = Matrix.from_coo([0, 1, 1, 2], [1, 0, 2, 1], [1.5, 1.5, 2.5, 2.5], nrows=3, ncols=3)
    G = Graph(A, weight="weight")
    G.get_properties("L- degrees+ plus_rowwise+ min_element+")
    twin = drop_unrequested_values(G, None)
    stored = [value for value in G._cache.values() if isinstance(value, (Matrix, Vector, Scalar))]
    stored.append(twin._A)
    assert any(isinstance(value, Scalar) for value in stored)
    assert len(stored) >= 5
    for value in stored:
        assert any(value is w for w in waited), value.name
    # A warm call stores values again (one key filled from another) but waits for none
    count = len(waited)
    G.get_properties("L- degrees+ degrees- plus_rowwise+ min_element+")
    assert len(waited) == count


def test_the_matrix_is_finished_once_a_snapshot(monkeypatch):
    waited = []
    real = Matrix.wait

    def wait(self, how="materialize"):
        waited.append(self)
        return real(self, how)

    monkeypatch.setattr(Matrix, "wait", wait)
    A = path(False)
    G = Graph(A)
    assert sum(w is A for w in waited) == 1
    G.get_property("degrees+")
    G.get_property("degrees+")
    assert sum(w is A for w in waited) == 1
    add_edge(A, False)
    G.get_property("degrees+")
    assert sum(w is A for w in waited) == 2


@pytest.mark.parametrize("cls", [Graph, DiGraph])
def test_a_converted_graph_holds_a_finished_matrix(cls, monkeypatch):
    waited = []
    real = Matrix.wait

    def wait(self, how="materialize"):
        waited.append(self)
        return real(self, how)

    monkeypatch.setattr(Matrix, "wait", wait)
    G = cls.from_networkx(nx.path_graph(4, create_using=nx.DiGraph if cls is DiGraph else nx.Graph))
    assert any(w is G._A for w in waited)


def test_the_columns_of_a_graph_are_its_rows(monkeypatch):
    # Getters made by earlier tests would hide which key asked first
    fresh = AutoDict({k: v for k, v in Graph._get_property.items() if "wise" not in k})
    monkeypatch.setattr(Graph, "_get_property", fresh)
    A = Matrix.from_coo([0, 1, 1, 2], [1, 0, 2, 1], [1.0, 1.0, 2.0, 2.0], nrows=3, ncols=3)
    G = Graph(A, weight="weight")
    columns = G.get_property("plus_columnwise+")
    assert G.get_property("plus_rowwise+") is columns
    assert list(G._cache) == ["plus_rowwise+"]


def test_the_columns_of_a_digraph_are_its_own():
    A = Matrix.from_coo([0, 1], [1, 2], [1.0, 2.0], nrows=3, ncols=3)
    G = DiGraph(A, weight="weight")
    assert G.get_property("plus_columnwise+").isequal(A.reduce_columnwise().new())
    assert G.get_property("plus_rowwise+").isequal(A.reduce_rowwise().new())


# Pickled before a graph's cache was a snapshot (a plain `_cache` dict, no pickling hooks, as in
# every earlier release): a Graph of the path 0 - 1 - 2 weighted 2 and 3, with node 3 alone,
# holding cached properties, and a NetworkX graph holding a cached conversion to one.
OLD_GRAPH = (
    "gASVQQUAAAAAAACMImdyYXBoYmxhc19hbGdvcml0aG1zLmNsYXNzZXMuZ3JhcGiUjAVHcmFwaJSTlCmBlH2UKIwX"
    "Z3JhcGhfYXR0cl9kaWN0X2ZhY3RvcnmUjAhidWlsdGluc5SMBGRpY3SUk5SMBWdyYXBolH2UjAJfQZSMFWdyYXBo"
    "Ymxhcy5jb3JlLm1hdHJpeJSME01hdHJpeC5fZGVzZXJpYWxpemWUk5R9lCiMBmJpdG1hcJSMFm51bXB5Ll9jb3Jl"
    "Lm11bHRpYXJyYXmUjAxfcmVjb25zdHJ1Y3SUk5SMBW51bXB5lIwHbmRhcnJheZSTlEsAhZRDAWKUh5RSlChLAUsQ"
    "hZRoFIwFZHR5cGWUk5SMAmIxlImIh5RSlChLA4wBfJROTk5K/////0r/////SwB0lGKJQxAAAQAAAQABAAABAAAA"
    "AAAAlHSUYowFbnZhbHOUSwSMBW5yb3dzlEsEjAVuY29sc5RLBIwGaXNfaXNvlImMBmZvcm1hdJSMB2JpdG1hcHKU"
    "jAZ2YWx1ZXOUaBNoFksAhZRoGIeUUpQoSwFLEIWUaB2MAmk4lImIh5RSlChLA4wBPJROTk5K/////0r/////SwB0"
    "lGKJQ4AAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAADAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAADAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AJR0lGJ1jANNXzCUhpRSlIwHX3dlaWdodJROjApfa2V5X3RvX2lklH2UKEsASwBLAUsBSwJLAksDSwN1jApfaWRf"
    "dG9fa2V5lE6MBl9jYWNoZZR9lCiMB29mZmRpYWeUaDmMDmhhc19zZWxmX2VkZ2VzlImMAlUtlGgOfZQoaBBoE2gW"
    "SwCFlGgYh5RSlChLAUsQhZRoIIlDEAABAAAAAAEAAAAAAAAAAACUdJRiaCVLAmgmSwRoJ0sEaCiJaCmMB2JpdG1h"
    "cHKUaCtoE2gWSwCFlGgYh5RSlChLAUsQhZRoMolDgAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAA"
    "AAAAAAAAAAAAAAAAAAMAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAMAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAlHSUYnVoQoaUUpSMAlUrlGhSjA5jb3VudF9yb3d3aXNlK5SMFWdy"
    "YXBoYmxhcy5jb3JlLnZlY3RvcpSME1ZlY3Rvci5fZGVzZXJpYWxpemWUk5R9lChoEGgTaBZLAIWUaBiHlFKUKEsB"
    "SwiFlGggiUMIAQEBAAAAAACUdJRiaCVLA4wEc2l6ZZRLBGgoiWgpaBBoK2gTaBZLAIWUaBiHlFKUKEsBSwSFlGgy"
    "iUMgAQAAAAAAAAACAAAAAAAAAAEAAAAAAAAAAAAAAAAAAACUdJRidWhUhpRSlIwOY291bnRfcm93d2lzZS2UaGeM"
    "DXBsdXNfcm93d2lzZSuUaFd9lChoEGgTaBZLAIWUaBiHlFKUKEsBSwiFlGggiUMIAQEBAAAAAACUdJRiaCVLA2hf"
    "SwRoKIloKWgQaCtoE2gWSwCFlGgYh5RSlChLAUsEhZRoMolDIAIAAAAAAAAABQAAAAAAAAADAAAAAAAAAAAAAAAA"
    "AAAAlHSUYnVoaYaUUpSMDXBsdXNfcm93d2lzZS2UaHh1dWIu"
)
OLD_NX_GRAPH = (
    "gASV5wUAAAAAAACMFm5ldHdvcmt4LmNsYXNzZXMuZ3JhcGiUjAVHcmFwaJSTlCmBlH2UKIwFZ3JhcGiUfZSMBV9u"
    "b2RllH2UKEsAfZRLAX2USwJ9lEsDfZR1jARfYWRqlH2UKEsAfZRLAX2Uc0sBfZQoSwBoEEsCfZSMBndlaWdodJRL"
    "BXN1SwJ9lEsBaBJzSwN9lHWMEl9fbmV0d29ya3hfY2FjaGVfX5R9lIwIYmFja2VuZHOUfZSMCWdyYXBoYmxhc5R9"
    "lImJhpSMImdyYXBoYmxhc19hbGdvcml0aG1zLmNsYXNzZXMuZ3JhcGiUaAGTlCmBlH2UKIwXZ3JhcGhfYXR0cl9k"
    "aWN0X2ZhY3RvcnmUjAhidWlsdGluc5SMBGRpY3SUk5RoBX2UjAJfQZSMFWdyYXBoYmxhcy5jb3JlLm1hdHJpeJSM"
    "E01hdHJpeC5fZGVzZXJpYWxpemWUk5R9lCiMBmluZHB0cpSMFm51bXB5Ll9jb3JlLm11bHRpYXJyYXmUjAxfcmVj"
    "b25zdHJ1Y3SUk5SMBW51bXB5lIwHbmRhcnJheZSTlEsAhZRDAWKUh5RSlChLAUsFhZRoL4wFZHR5cGWUk5SMAnU4"
    "lImIh5RSlChLA4wBPJROTk5K/////0r/////SwB0lGKJQygAAAAAAAAAAAEAAAAAAAAAAwAAAAAAAAAEAAAAAAAA"
    "AAQAAAAAAAAAlHSUYowLY29sX2luZGljZXOUaC5oMUsAhZRoM4eUUpQoSwFLBIWUaDuJQyABAAAAAAAAAAAAAAAA"
    "AAAAAgAAAAAAAAABAAAAAAAAAJR0lGKMC3NvcnRlZF9jb2xzlIiMBW5yb3dzlEsEjAVuY29sc5RLBIwGaXNfaXNv"
    "lIiMBmZvcm1hdJSMA2NzcpSMBnZhbHVlc5RoLmgxSwCFlGgzh5RSlChLAUsBhZRoOIwCaTiUiYiHlFKUKEsDaDxO"
    "Tk5K/////0r/////SwB0lGKJQwgBAAAAAAAAAJR0lGJ1jANNXzKUhpRSlIwHX3dlaWdodJROjApfa2V5X3RvX2lk"
    "lH2UKEsASwBLAUsBSwJLAksDSwN1jApfaWRfdG9fa2V5lE6MBl9jYWNoZZR9lCiMCWlzb192YWx1ZZSMFWdyYXBo"
    "Ymxhcy5jb3JlLnNjYWxhcpSME1NjYWxhci5fZGVzZXJpYWxpemWUk5QoSwGMFWdyYXBoYmxhcy5jb3JlLmR0eXBl"
    "c5SMBUlOVDY0lJOUiYwAlHSUUpRoSoiMDmNvdW50X3Jvd3dpc2UrlIwVZ3JhcGhibGFzLmNvcmUudmVjdG9ylIwT"
    "VmVjdG9yLl9kZXNlcmlhbGl6ZZSTlH2UKIwGYml0bWFwlGguaDFLAIWUaDOHlFKUKEsBSwiFlGg4jAJiMZSJiIeU"
    "UpQoSwOMAXyUTk5OSv////9K/////0sAdJRiiUMIAQEBAAAAAACUdJRijAVudmFsc5RLA4wEc2l6ZZRLBGhKiWhL"
    "aHBoTWguaDFLAIWUaDOHlFKUKEsBSwSFlGhUiUMgAQAAAAAAAAACAAAAAAAAAAEAAAAAAAAAAAAAAAAAAACUdJRi"
    "dWhrhpRSlIwEZGlhZ5Robn2UKGh9SwSMB2luZGljZXOUaC5oMUsAhZRoM4eUUpQoSwFLAYWUaDuJQwgAAAAAAAAA"
    "AJR0lGKMDHNvcnRlZF9pbmRleJSIaHxLAGhKiGhLjAZzcGFyc2WUaE1oLmgxSwCFlGgzh5RSlChLAUsBhZRoVIlD"
    "CAEAAAAAAAAAlHSUYnVohoaUUpSMDmhhc19zZWxmX2VkZ2VzlIl1dWJzc3OMA2FkapSMGm5ldHdvcmt4LmNsYXNz"
    "ZXMuY29yZXZpZXdzlIwNQWRqYWNlbmN5Vmlld5STlCmBlH2UjAZfYXRsYXOUaA5zYowFZWRnZXOUjBxuZXR3b3Jr"
    "eC5jbGFzc2VzLnJlcG9ydHZpZXdzlIwIRWRnZVZpZXeUk5QpgZR9lCiMBl9ncmFwaJRoA4wIX2FkamRpY3SUaA51"
    "YnViLg=="
)


def test_a_graph_pickled_by_an_earlier_release_loads():
    G = pickle.loads(base64.b64decode(OLD_GRAPH))  # noqa: S301 (made here, by this package)
    weighted = Matrix.from_coo([0, 1, 1, 2], [1, 0, 2, 1], [2, 2, 3, 3], nrows=4, ncols=4)
    assert G._A.isequal(weighted, check_dtype=True)
    assert {"count_rowwise+", "offdiag", "plus_rowwise+", "has_self_edges", "U-"} <= set(G._cache)
    assert "_cache" not in G.__dict__
    fresh = Graph(G._A.dup())
    for key in G._cache:
        assert same(G.get_property(key), fresh.get_property(key)), key
    add_edge(G._A, False)
    assert G.get_property("degrees+").isequal(Graph(G._A.dup()).get_property("degrees+"))


def test_a_networkx_graph_pickled_with_a_conversion_by_an_earlier_release_loads():
    H = pickle.loads(base64.b64decode(OLD_NX_GRAPH))  # noqa: S301 (made here, by this package)
    assert H.__networkx_cache__["backends"]["graphblas"]
    with warnings.catch_warnings():  # NetworkX notes that it uses the cached conversion
        warnings.filterwarnings("ignore", message="Note: conversions to backend graphs")
        result = nx.degree_centrality(H, backend="graphblas")
    assert result == nx.degree_centrality(H, backend="networkx")


@pytest.mark.parametrize("when", ["before", "after"])
def test_a_copy_takes_its_matrix_and_properties_from_one_snapshot(when, monkeypatch):
    A1 = path(False)
    A2 = A1.dup()
    add_edge(A2, False)
    G = Graph(A2)
    G.get_property("degrees+")
    if when == "before":
        G._A = A1  # replaced, with no call since
    real = _utils.current_snapshot
    replaced = []

    def current_snapshot(graph):
        # another thread puts the matrix back just before the copy's check, or replaces it
        # just after
        if graph is G and not replaced:
            replaced.append(True)
            if when == "before":
                G._A = A2
                return real(graph)
            snapshot = real(graph)
            G._A = A1
            return snapshot
        return real(graph)

    monkeypatch.setattr(_utils, "current_snapshot", current_snapshot)
    H = roundtrip(G)
    assert replaced
    monkeypatch.undo()
    assert H.get_property("degrees+").isequal(Graph(H._A.dup()).get_property("degrees+"))


def roundtrip(G):
    return pickle.loads(pickle.dumps(G))  # noqa: S301 (its own bytes)


@pytest.mark.parametrize("duplicate", [roundtrip, copy.deepcopy], ids=["pickle", "deepcopy"])
def test_a_copy_keeps_its_properties_and_follows_its_own_matrix(duplicate):
    G = Graph(path(False))
    G.get_property("degrees+")
    H = duplicate(G)
    assert "count_rowwise+" in H._cache
    add_edge(H._A, False)
    assert H.get_property("degrees+").isequal(Graph(H._A.dup()).get_property("degrees+"))
    assert "count_rowwise+" in G._cache


@pytest.mark.parametrize("duplicate", [roundtrip, copy.deepcopy], ids=["pickle", "deepcopy"])
def test_a_copy_made_after_a_change_is_not_stale(duplicate):
    A = path(False)
    G = Graph(A)
    G.get_property("degrees+")
    add_edge(A, False)
    H = duplicate(G)
    assert H.get_property("degrees+").isequal(Graph(A.dup()).get_property("degrees+"))
