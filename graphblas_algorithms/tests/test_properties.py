"""The cached properties of a graph, against the same facts from a dense array."""

import pickle

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, binary, select, unary

from graphblas_algorithms.classes import DiGraph, Graph
from graphblas_algorithms.classes._properties import new_sparse


def dense(directed, loops):
    A = np.array([[0, -2.0, 0, 3], [4, 0, 5, 0], [0, 0, 0, 1], [0, 0, 0, 0]])
    if not directed:
        A = np.triu(A) + np.triu(A).T
    if loops:
        A[1, 1] = 7
        A[2, 2] = -1
    return A


@pytest.mark.parametrize("loops", [True, False], ids=["loops", "no loops"])
@pytest.mark.parametrize("cls", [Graph, DiGraph])
def test_properties(cls, loops):
    A = dense(cls is DiGraph, loops)
    G = cls(Matrix.from_dense(A, missing_value=0))
    parts = {"+": A, "-": A * ~np.eye(4, dtype=bool)}
    expected = {"A": A, "AT": A.T, "offdiag": parts["-"], "diag": np.diag(A)}
    for sign, B in parts.items():
        edges = B != 0
        expected |= {
            f"U{sign}": np.triu(B),
            f"L{sign}": np.tril(B),
            f"row_degrees{sign}": edges.sum(axis=1),
            f"column_degrees{sign}": edges.sum(axis=0),
            f"plus_rowwise{sign}": B.sum(axis=1),
            f"plus_columnwise{sign}": B.sum(axis=0),
        }
        if cls is DiGraph:
            expected[f"total_degrees{sign}"] = edges.sum(axis=1) + edges.sum(axis=0)
            expected[f"recip_degrees{sign}"] = (edges & edges.T).sum(axis=1)
            assert G.get_property(f"total_recip{sign}") == (edges & edges.T).sum()
        assert G.get_property(f"min_element{sign}").value == B.min()
        assert G.get_property(f"has_negative_edges{sign}") is True
    for name, value in expected.items():
        assert (G.get_property(name).to_dense(0) == value).all(), name
    assert G.get_property("has_self_edges") is loops
    assert G.get_property("has_negative_diagonal") is loops
    assert G.get_property("min_diagonal").value == (-1 if loops else None)
    assert G.get_property("is_iso") is False
    if not loops:
        assert G.get_property("offdiag") is G.get_property("A")


@pytest.mark.parametrize("cls", [Graph, DiGraph])
@pytest.mark.parametrize("loops", [False, True])
@pytest.mark.parametrize("share", [0.05, 0.6, 1.0])
def test_matrices_for_products_are_sparse(cls, loops, share):
    n = 100
    M = np.random.default_rng(1).random((n, n)) < share
    M |= M.T
    np.fill_diagonal(M, loops)
    A = Matrix.from_dense(M.astype(float), missing_value=0.0)
    stored = A.ss.format
    is_sparse = stored.startswith(("csr", "csc", "hyper"))
    assert is_sparse == (share == 0.05)  # else this tests nothing
    G = cls(A)
    assert (G.get_property("A") is A) == is_sparse
    for name, expected in [("A", M), ("AT", M), ("offdiag", M & ~np.eye(n, dtype=bool))]:
        B = G.get_property(name)
        assert B.ss.format.startswith(("csr", "csc", "hyper")), name
        assert (B.to_dense(0.0) == expected).all(), name
    assert G.matrix is A
    assert A.ss.format == stored


def test_unknown_property():
    G = Graph(Matrix.from_dense(dense(False, True), missing_value=0))
    for name in ["spam", "spam+", "plus_sideways+"]:
        with pytest.raises(KeyError):
            G.get_property(name)


def test_names_of_properties_in_a_list():
    G = Graph(Matrix.from_dense(dense(False, True), missing_value=0))
    degrees, loops = G.get_properties(["degrees+", "has_self_edges"])
    assert degrees is G.get_property("degrees+")
    assert loops is True


def test_reciprocity_after_degree_centrality():
    """An answer does not depend on what was asked of the graph before."""
    nxG = nx.DiGraph([(0, 1), (1, 0), (1, 2), (2, 2)])
    G = DiGraph.from_networkx(nxG)
    nx.degree_centrality(G)
    assert nx.overall_reciprocity(G) == nx.overall_reciprocity(nxG)


def test_clear_cache():
    A = Matrix.from_coo([0, 1], [1, 2], 1.0, nrows=3, ncols=3)
    G = DiGraph(A)
    assert nx.out_degree_centrality(G)[2] == 0
    A[2, 0] = 1.0
    G.clear_cache()
    assert nx.out_degree_centrality(G)[2] == 0.5


def test_a_graph_pickled_by_an_old_release():
    G = DiGraph(Matrix.from_dense(dense(True, False), missing_value=0))
    del G._weight, G._node_attrs  # which graphs did not have
    G = pickle.loads(pickle.dumps(G))  # noqa: S301 (its own bytes)
    assert G._weight == "weight"
    assert G.to_networkx().size("weight") == 11


def test_a_pickle_with_labels_out_of_row_order():
    """A graph could have them before its nodes were in the order of its rows."""
    G = DiGraph(Matrix.from_coo([0, 0], [1, 2], 1, nrows=3, ncols=3))
    G.__setstate__(G.__getstate__() | {"_key_to_id": {"c": 2, "a": 0, "b": 1}})
    assert list(G) == ["a", "b", "c"]
    assert set(G.edges) == {("a", "b"), ("a", "c")}


def test_new_sparse():
    A = Matrix.from_dense(np.random.default_rng(1).random((100, 100)))
    for expr in [A.T, binary.plus(A & A.T), unary.sqrt(A)]:
        C = new_sparse(expr, "FP32", name="C")
        assert C.isequal(expr.new("FP32"), check_dtype=True)
        assert C.ss.format in {"csr", "csc"}
        assert C.name == "C"


def test_by_degree():
    n = 300
    ring = np.arange(n)
    # Fifty nodes know all others, and those know their neighbors in a ring
    u = np.concatenate([np.repeat(ring[:50], n), ring])
    v = np.concatenate([np.tile(ring, 50), (ring + 1) % n])
    order = np.random.default_rng(0).permutation(n)
    G = Graph.from_coo(order[u], order[v], n=n + 1)  # with self-loops, and a node without edges
    L, nodes = G.get_property("by_degree")
    assert set(nodes[:50]) == set(order[:50])
    assert sorted(nodes) == list(range(n))
    A = G.get_property("offdiag")
    assert L.isequal(select.tril(A[nodes, nodes].new(), -1).new())
    assert Graph(A[order, order].new()).get_property("by_degree") is not None

    even = np.abs(np.subtract.outer(ring, ring))
    even = Graph(Matrix.from_dense((even > 0) & (even < 50), missing_value=False))
    assert even.get_property("by_degree") is None

    # Cliques, and twice as many nodes in pairs: the largest degree is 8, then 9
    for size in (9, 10):
        u, v = np.triu_indices(size, 1)
        first = np.arange(0, 300 * size, size)[:, None]
        pairs = np.arange(300 * size, 900 * size, 2)
        u = np.concatenate([(first + u).ravel(), pairs])
        v = np.concatenate([(first + v).ravel(), pairs + 1])
        G = Graph.from_coo(u, v, n=900 * size)
        assert (G.get_property("by_degree") is None) == (size == 9)
