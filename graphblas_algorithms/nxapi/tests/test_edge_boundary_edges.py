"""edge_boundary gives the edges NetworkX gives, compared as multisets.

The order is not compared: NetworkX walks the set of `nbunch1`'s nodes in its iteration order
(hash order, which for strings follows PYTHONHASHSEED), then each node's adjacency. For the
same reason an undirected edge with both ends in `nbunch1` is compared without its orientation,
which NetworkX takes from the set's order.
"""

from collections import Counter
from contextlib import contextmanager

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms.nxapi import edge_boundary

pytestmark = pytest.mark.filterwarnings(
    "ignore:Note. conversions to backend graphs are saved:UserWarning"
)


@contextmanager
def graphblas_first():
    """The graphblas backend first in the priority, and no fallback."""
    config = nx.config
    saved = list(config.backend_priority.algos), config.fallback_to_nx
    config.backend_priority.algos = ["graphblas"]
    config.fallback_to_nx = False
    try:
        yield
    finally:
        config.backend_priority.algos, config.fallback_to_nx = saved


def multiset(G, edges, nbunch1):
    nset1 = {n for n in nbunch1 if n in G}

    def key(e):
        u, v, *rest = e
        ends = (u, v)
        if not G.is_directed() and u in nset1 and v in nset1:
            ends = tuple(sorted((u, v), key=repr))
        return (ends, repr(rest))

    return Counter(key(e) for e in edges)


def assert_same_edges(G, *args, **kwargs):
    want = list(nx.edge_boundary(G, *args, backend="networkx", **kwargs))
    got = list(nx.edge_boundary(G, *args, backend="graphblas", **kwargs))
    with graphblas_first():
        first = list(nx.edge_boundary(G, *args, **kwargs))
    nbunch1 = args[0]
    assert multiset(G, got, nbunch1) == multiset(G, want, nbunch1)
    assert multiset(G, first, nbunch1) == multiset(G, want, nbunch1)
    assert len(got) == len(want)


def test_directed_complement_keeps_a_node_without_out_edges():
    D = nx.DiGraph([(0, 1), (1, 2)])
    assert list(nx.edge_boundary(D, [1], backend="graphblas")) == [(1, 2)]
    assert_same_edges(D, [1])
    assert_same_edges(D, [0, 1])


def test_undirected_edge_inside_both_sets_comes_once():
    G = nx.path_graph(4)
    assert sorted(nx.edge_boundary(G, [0, 1], [0, 1, 2], backend="graphblas")) == [(0, 1), (1, 2)]
    assert_same_edges(G, [0, 1], [0, 1, 2])
    assert_same_edges(G, [0, 1, 2, 3], [0, 1, 2, 3])


def test_directed_edges_inside_both_sets_come_each_way():
    D = nx.DiGraph([(0, 1), (1, 0), (1, 2)])
    assert sorted(nx.edge_boundary(D, [0, 1], [0, 1, 2], backend="graphblas")) == [
        (0, 1),
        (1, 0),
        (1, 2),
    ]
    assert_same_edges(D, [0, 1], [0, 1, 2])


def test_directed_edge_into_nbunch1_from_a_node_also_in_nbunch2():
    """NetworkX keeps (u, v) when v is in nbunch1 and u in nbunch2, with the edge's own value."""
    D = nx.DiGraph()
    D.add_edge(2, 1, weight=0.25)
    D.add_edge(2, 3, weight=4.0)
    got = sorted(nx.edge_boundary(D, [1, 2], [2, 3], data="weight", backend="graphblas"))
    assert got == [(2, 1, 0.25), (2, 3, 4.0)]
    assert_same_edges(D, [1, 2], [2, 3], data="weight")


def graphs(directed):
    for seed in range(8):
        G = nx.gnp_random_graph(10, 0.35, seed=seed, directed=directed)
        for i, (u, v) in enumerate(G.edges):
            G[u][v]["weight"] = i + 0.5
        G.add_edge(2, 2, weight=9.0)
        G.add_node(11)
        yield G


SETS = [
    ([0, 1, 2], None),
    ([0, 1, 2], [2, 3, 4, 5]),
    ([0, 1, 2, 3], [0, 1, 2, 3]),
    ([2, 5, 99], [0, 2, 5, 7, 98]),
    ([7], [7]),
    ([], None),
    ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11], None),
    ([4, 4, 6], [6, 6, 1]),
]
VARIANTS = [{}, {"data": True}, {"data": "weight"}, {"data": "weight", "default": 1}]


@pytest.mark.parametrize("kwargs", VARIANTS, ids=repr)
@pytest.mark.parametrize("directed", [False, True], ids=["undirected", "directed"])
def test_the_edges_are_networkx_edges(directed, kwargs):
    for G in graphs(directed):
        for nbunch1, nbunch2 in SETS:
            args = (nbunch1,) if nbunch2 is None else (nbunch1, nbunch2)
            assert_same_edges(G, *args, **kwargs)


def some_weights_missing(directed):
    """`graphs(directed)` with every third edge's weight taken away."""
    for G in graphs(directed):
        for u, v in list(G.edges)[::3]:
            del G[u][v]["weight"]
        yield G


MISSING_VARIANTS = [
    {"data": "weight"},
    {"data": "weight", "default": None},
    {"data": "weight", "default": 1},
    {"data": "weight", "default": 7},
    {"data": "weight", "default": 1.0},
    {"data": "weight", "default": "no weight"},
    {"data": "colour", "default": 3},
    {"data": False},
]


@pytest.mark.parametrize("kwargs", MISSING_VARIANTS, ids=repr)
@pytest.mark.parametrize("directed", [False, True], ids=["undirected", "directed"])
def test_an_edge_without_the_attribute_gives_the_default(directed, kwargs):
    for G in some_weights_missing(directed):
        for nbunch1, nbunch2 in SETS:
            args = (nbunch1,) if nbunch2 is None else (nbunch1, nbunch2)
            assert_same_edges(G, *args, **kwargs)
            # Called directly with the NetworkX graph, not through the dispatcher.
            want = list(nx.edge_boundary(G, *args, backend="networkx", **kwargs))
            direct = list(edge_boundary(G, *args, **kwargs))
            assert multiset(G, direct, nbunch1) == multiset(G, want, nbunch1)


@pytest.mark.parametrize("directed", [False, True], ids=["undirected", "directed"])
def test_data_true_with_some_edges_bare_is_left_to_networkx(directed):
    for G in some_weights_missing(directed):
        with pytest.raises(NotImplementedError):
            list(nx.edge_boundary(G, [0, 1, 2], backend="graphblas", data=True))
        want = list(nx.edge_boundary(G, [0, 1, 2], backend="networkx", data=True))
        with graphblas_first():
            assert multiset(G, nx.edge_boundary(G, [0, 1, 2], data=True), [0, 1, 2]) == (
                multiset(G, want, [0, 1, 2])
            )


def test_missing_is_not_one():
    G = nx.Graph([(0, 1, {"weight": 2.5}), (0, 2), (0, 3, {"weight": 4.0}), (1, 2)])
    got = sorted(nx.edge_boundary(G, [0], data="weight", backend="graphblas"), key=repr)
    assert got == [(0, 1, 2.5), (0, 2, None), (0, 3, 4.0)]
    got = sorted(nx.edge_boundary(G, [0], data="weight", default=0, backend="graphblas"))
    assert got == [(0, 1, 2.5), (0, 2, 0), (0, 3, 4.0)]
    # A conversion cached for a call that reads a missing weight as 1 does not change this,
    # and one NetworkX would serve to this call is left to NetworkX.
    nx.pagerank(G, weight="weight", backend="graphblas")
    got = sorted(nx.edge_boundary(G, [0], data="weight", backend="graphblas"), key=repr)
    assert got == [(0, 1, 2.5), (0, 2, None), (0, 3, 4.0)]
    with pytest.raises(NotImplementedError):
        list(nx.edge_boundary(G, [0], data="weight", default=1, backend="graphblas"))
    with graphblas_first():
        got = sorted(nx.edge_boundary(G, [0], data="weight", default=1))
    assert got == [(0, 1, 2.5), (0, 2, 1), (0, 3, 4.0)]


# Values a matrix would not give back as they are: NetworkX yields them exactly.
INEXACT = {
    "2**53 + 1 beside a float": [2**53 + 1, 2.5],
    "2**60 + 1 beside a float": [2**60 + 1, 2.5],
    "2**63": [2**63, 3],
    "2**64 - 1": [2**64 - 1, 3],
    "2**63 - 1 beside 2**63": [2**63 - 1, 2**63],
    "2**53 + 2 beside a float": [2**53 + 2, 2.5],  # a float holds it, but not every int past 2**53
    "-(2**53) - 1 beside a float": [-(2**53) - 1, 2.5],
    "-(2**63) - 1": [-(2**63) - 1, 3],
    "np.uint64(2**63)": [np.uint64(2**63), np.uint64(3)],
}
if np.longdouble is not np.float64:  # GraphBLAS has no long double; numpy gives it its own type
    INEXACT["np.longdouble"] = [np.longdouble(1) / 3, 3.0]


def _two_edges(weights, directed=False):
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_edge(0, 1, weight=weights[0])
    G.add_edge(0, 2, weight=weights[1])
    G.add_edge(1, 2)
    return G


def _exact(edges):
    """The edges with each value's repr, so that 2**53 + 1 and 9007199254740992.0 differ."""
    return sorted((u, v, repr(w)) for u, v, w in edges)


@pytest.mark.parametrize("directed", [False, True], ids=["undirected", "directed"])
@pytest.mark.parametrize("weights", INEXACT.values(), ids=INEXACT.keys())
def test_values_a_matrix_would_change_are_left_to_networkx(weights, directed):
    G = _two_edges(weights, directed)
    for kwargs in [{"data": "weight"}, {"data": "weight", "default": 1}, {"data": True}]:
        want = list(nx.edge_boundary(G, [0], backend="networkx", **kwargs))
        with pytest.raises(NotImplementedError):
            list(nx.edge_boundary(G, [0], backend="graphblas", **kwargs))
        with graphblas_first():
            got = list(nx.edge_boundary(G, [0], **kwargs))
        if kwargs["data"] is True:
            assert sorted(map(repr, got)) == sorted(map(repr, want))
        else:
            assert _exact(got) == _exact(want)
    # Called directly, a value scipy has no dtype for fails in the conversion, as for any name.
    with pytest.raises((NotImplementedError, ValueError)):
        edge_boundary(G, [0], data="weight")
    # Read without the values, the graph is served.
    assert_same_edges(G, [0])


def test_uint64_from_2_63_in_a_uint64_matrix_is_left_to_networkx():
    # numpy uint64 on every edge, so the matrix is uint64 rather than float.
    G = nx.Graph()
    G.add_edge(0, 1, weight=np.uint64(2**63))
    G.add_edge(0, 2, weight=np.uint64(3))
    G.add_edge(1, 2, weight=np.uint64(1))
    want = list(nx.edge_boundary(G, [0], data="weight", backend="networkx"))
    with pytest.raises(NotImplementedError):
        list(nx.edge_boundary(G, [0], data="weight", backend="graphblas"))
    with graphblas_first():
        assert _exact(nx.edge_boundary(G, [0], data="weight")) == _exact(want)


@pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")
@pytest.mark.parametrize("weights", [[2**53 + 1, 2.5], [3, 2.5]], ids=["big int", "small"])
def test_a_conversion_another_name_cached_is_left_to_networkx(weights):
    G = _two_edges(weights)
    nx.pagerank(G, backend="graphblas")  # caches a conversion of "weight" with a default of 1
    want = list(nx.edge_boundary(G, [0], data="weight", default=1, backend="networkx"))
    with pytest.raises(NotImplementedError) as declined:
        list(nx.edge_boundary(G, [0], data="weight", default=1, backend="graphblas"))
    # NetworkX may wrap the backend's exception in its own.
    assert "converted for pagerank" in f"{declined.value} {declined.value.__cause__}"
    with graphblas_first():
        got = list(nx.edge_boundary(G, [0], data="weight", default=1))
    assert _exact(got) == _exact(want)


@pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")
def test_each_attribute_is_checked_on_its_own():
    G = _two_edges([2**53 + 1, 2.5])
    for u, v in G.edges:
        G[u][v]["cost"] = u + v
    assert _exact(nx.edge_boundary(G, [0], data="cost", backend="graphblas")) == _exact(
        nx.edge_boundary(G, [0], data="cost", backend="networkx")
    )
    with pytest.raises(NotImplementedError):
        list(nx.edge_boundary(G, [0], data="weight", backend="graphblas"))
    assert _exact(nx.edge_boundary(G, [0], data="cost", backend="graphblas")) == _exact(
        nx.edge_boundary(G, [0], data="cost", backend="networkx")
    )


def test_small_ints_beside_floats_are_served():
    G = _two_edges([3, 2.5])
    G.add_edge(0, 3, weight=2**53)
    got = sorted(nx.edge_boundary(G, [0], data="weight", backend="graphblas"))
    # Equal values; an int comes back as a float here (documented), so reprs are not compared.
    assert got == sorted(nx.edge_boundary(G, [0], data="weight", backend="networkx"))
    # Ints alone are held as ints, up to int64's bounds.
    G = _two_edges([2**63 - 1, -(2**63)])
    got = list(nx.edge_boundary(G, [0], data="weight", backend="graphblas"))
    assert _exact(got) == _exact(nx.edge_boundary(G, [0], data="weight", backend="networkx"))


def test_an_int_among_floats_comes_back_a_float():
    # The matrix holds one type; the value is NetworkX's.
    G = nx.Graph([(0, 1, {"weight": 2.5}), (0, 2, {"weight": 4})])
    got = sorted(nx.edge_boundary(G, [0], data="weight", backend="graphblas"))
    assert got == sorted(nx.edge_boundary(G, [0], data="weight", backend="networkx"))
    assert [type(w) for _, _, w in got] == [float, float]


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"keys": True},
        {"keys": True, "data": True},
        {"keys": True, "data": "weight"},
        {"data": "weight", "default": 0},
    ],
)
@pytest.mark.parametrize("cls", [nx.MultiGraph, nx.MultiDiGraph])
def test_multigraphs_are_left_to_networkx(cls, kwargs):
    M = cls([(0, 2), (0, 1), (0, 1, {"weight": 2.5})])
    with pytest.raises(NotImplementedError):
        list(nx.edge_boundary(M, [0], backend="graphblas", **kwargs))
    want = list(nx.edge_boundary(M, [0], backend="networkx", **kwargs))
    with graphblas_first():
        assert list(nx.edge_boundary(M, [0], **kwargs)) == want


@pytest.mark.parametrize("name", ["cut_size", "normalized_cut_size", "conductance"])
@pytest.mark.parametrize("directed", [False, True], ids=["undirected", "directed"])
def test_cut_names_with_overlapping_sets_add_networkx_edges(name, directed):
    """These add edge_boundary's edges, so overlapping sets count each edge as NetworkX does."""
    f = getattr(nx, name)
    for G in graphs(directed):
        for S, T in [([0, 1, 2], [1, 2, 3, 4]), ([0, 1, 2, 3], [0, 1, 2, 3, 5]), ([4, 6], [6, 7])]:
            for kwargs in [{}, {"weight": "weight"}]:
                want = f(G, S, T, backend="networkx", **kwargs)
                assert f(G, S, T, backend="graphblas", **kwargs) == pytest.approx(want, rel=1e-12)
