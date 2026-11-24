"""Integer weights large enough that a result could pass 2**63 raise OverflowError.

NetworkX adds integer weights as Python integers, which never overflow; this backend adds them as
64-bit integers, which wrap silently. Just below each bound the backend answers as NetworkX does;
at the bound it raises, through the dispatcher, under `backend_priority`, and called directly.
"""

from contextlib import contextmanager

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, dtypes

import graphblas_algorithms as ga
from graphblas_algorithms import DiGraph, Graph


def path(n, weights, create_using=nx.Graph):
    """A path whose edges weigh `weights` in turn."""
    G = nx.path_graph(n, create_using=create_using)
    for i, (u, v) in enumerate(G.edges):
        G[u][v]["weight"] = weights[i % len(weights)]
    return G


def convert(G):
    return (DiGraph if G.is_directed() else Graph).from_networkx(G, weight="weight")


def from_matrix(G, dtype):
    """A backend graph built from a Matrix of `dtype` holding `G`'s weights, iso if they are."""
    edges = list(G.edges(data="weight"))
    if not G.is_directed():
        edges += [(v, u, w) for u, v, w in edges if u != v]
    rows, cols, values = zip(*edges, strict=True)
    if len(set(values)) == 1:
        values = values[0]
    A = Matrix.from_coo(rows, cols, values, dtype=dtype, nrows=len(G), ncols=len(G))
    return (DiGraph if G.is_directed() else Graph)(A, weight="weight")


def plain(result, typed=True):
    """A result as dicts, lists and numbers, each number with its type when `typed`."""
    if isinstance(result, tuple):
        return tuple(plain(x, typed) for x in result)
    if isinstance(result, np.ndarray):
        return result.tolist()
    if hasattr(result, "items"):
        return {k: plain(v, typed) for k, v in dict(result).items()}
    if isinstance(result, list):
        return result
    return (result, type(result)) if typed else result


@contextmanager
def graphblas_first():
    """NetworkX tries this backend first, and would answer itself after NotImplementedError.

    Only around the call under test: NetworkX's own algorithms call others, which would come here.
    """
    config = nx.config
    saved = list(config.backend_priority.algos), config.fallback_to_nx
    config.backend_priority.algos = ["graphblas"]
    config.fallback_to_nx = True
    try:
        yield
    finally:
        config.backend_priority.algos, config.fallback_to_nx = saved


# Each name: how NetworkX is called, and the kernel a direct call reaches.
PATHS = {
    "single_source_bellman_ford_path_length": (
        lambda f, G, **kw: f(G, 0, **kw),
        lambda G: ga.single_source_bellman_ford_path_length(G, 0),
    ),
    "bellman_ford_path_length": (
        lambda f, G, **kw: f(G, 0, 3, **kw),
        lambda G: ga.bellman_ford_path_length(G, 0, 3),
    ),
    "bellman_ford_path": (
        lambda f, G, **kw: f(G, 0, 3, **kw),
        lambda G: ga.bellman_ford_path(G, 0, 3),
    ),
    "all_pairs_bellman_ford_path_length": (
        lambda f, G, **kw: dict(f(G, **kw)),
        ga.bellman_ford_path_lengths,
    ),
    "floyd_warshall": (
        lambda f, G, **kw: f(G, **kw),
        lambda G: ga.floyd_warshall(G, is_weighted=True),
    ),
    "floyd_warshall_predecessor_and_distance": (
        lambda f, G, **kw: f(G, **kw)[1],
        lambda G: ga.floyd_warshall_predecessor_and_distance(G, is_weighted=True),
    ),
}


def call(name, G, typed=True, **kw):
    return plain(PATHS[name][0](getattr(nx, name), G, **kw), typed)


# Four nodes: lengths are walks of up to 4 edges, so the bound is a heaviest weight of 2**60.
# Each call gets a new graph, so none is served from NetworkX's cache of conversions.
def below():
    return path(4, [2**60 - 1, 2**60 - 2])


AT = {
    "at the bound": lambda: path(4, [2**60, 2**60 - 1]),
    "negative at the bound": lambda: path(4, [2**60 - 1, -(2**60)], nx.DiGraph),
}


@pytest.mark.parametrize("name", sorted(PATHS))
def test_path_lengths_just_below_the_bound_are_networkx_s(name):
    want = call(name, below(), backend="networkx")
    assert call(name, below(), backend="graphblas") == want
    with graphblas_first():
        assert call(name, below()) == want
    PATHS[name][1](convert(below()))  # and a direct call does not raise


@pytest.mark.parametrize("name", sorted(PATHS))
@pytest.mark.parametrize("graph", sorted(AT))
def test_path_lengths_at_the_bound_raise(name, graph):
    with pytest.raises(OverflowError, match="could make a path length reach 2\\*\\*63"):
        call(name, AT[graph](), backend="graphblas")
    with graphblas_first(), pytest.raises(OverflowError):
        call(name, AT[graph]())  # NetworkX does not swallow it, nor answer instead
    with pytest.raises(OverflowError):
        PATHS[name][1](convert(AT[graph]()))


@pytest.mark.parametrize("name", sorted(PATHS))
@pytest.mark.parametrize("value", [2**61, 2**61 + 1])
def test_lengths_that_fit_but_whose_sums_would_wrap_raise(name, value):
    """Every length on these paths fits in 64 bits, but adding an edge or a second length does not.

    Bellman-Ford's `dist + w` wrapped into a negative cycle that is not there, and Floyd-Warshall's
    sum of two lengths did the same.
    """
    if name == "bellman_ford_path" and value == 2**61:
        # One weight: the path is found breadth first, adding nothing
        want = call(name, path(4, [2**61]), backend="networkx")
        assert call(name, path(4, [2**61]), backend="graphblas") == want
        return
    with pytest.raises(OverflowError):
        call(name, path(4, [2**61, value]), backend="graphblas")


@pytest.mark.parametrize(
    "weights", [[2**60 - 1, -(2**60 - 2)], [2**60, -(2**60 - 1)]], ids=["below", "at"]
)
def test_negative_edge_cycle_at_the_bound(weights):
    def G():
        return path(4, weights, nx.DiGraph)

    if weights[0] < 2**60:
        assert nx.negative_edge_cycle(G(), backend="networkx") is False
        assert nx.negative_edge_cycle(G(), backend="graphblas") is False
        with graphblas_first():
            assert nx.negative_edge_cycle(G()) is False
        assert ga.negative_edge_cycle(convert(G())) is False
        return
    with pytest.raises(OverflowError):
        nx.negative_edge_cycle(G(), backend="graphblas")
    with graphblas_first(), pytest.raises(OverflowError):
        nx.negative_edge_cycle(G())
    with pytest.raises(OverflowError):
        ga.negative_edge_cycle(convert(G()))


def test_ego_graph_with_a_distance_at_the_bound():
    """Its walk adds lengths as the bellman_ford names do."""
    radius = 2**61
    want = nx.ego_graph(below(), 0, radius, distance="weight", backend="networkx")
    got = nx.ego_graph(below(), 0, radius, distance="weight", backend="graphblas")
    assert sorted(got) == sorted(want) == [0, 1, 2]
    with pytest.raises(OverflowError):
        nx.ego_graph(AT["at the bound"](), 0, radius, distance="weight", backend="graphblas")


def test_negative_edge_cycle_answers_without_adding_when_no_weight_is_negative():
    """With no negative edge there is no cycle to find, and nothing is added."""
    G = path(4, [2**62], nx.DiGraph)
    assert nx.negative_edge_cycle(G, backend="graphblas") is False


@pytest.mark.parametrize("weights", [[2**61, 2**61 + 1], [2**62], [-3, 2**62]])
def test_floyd_warshall_numpy_adds_in_floats_as_networkx_does(weights):
    """NetworkX's array is floats, so nothing raises."""
    want = nx.floyd_warshall_numpy(path(4, weights, nx.DiGraph), backend="networkx")
    got = nx.floyd_warshall_numpy(path(4, weights, nx.DiGraph), backend="graphblas")
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("name", sorted(PATHS))
def test_float_weights_never_raise(name):
    """Every sum here is exact in floats. (A source's own length is NetworkX's integer 0.)"""
    weights = [2.0**62, 2.0**62 + 2**11]
    want = call(name, path(4, weights), typed=False, backend="networkx")
    assert call(name, path(4, weights), typed=False, backend="graphblas") == want


SMALL = {
    "int8": (dtypes.INT8, [100, 27]),
    "uint8": (dtypes.UINT8, [200, 55]),
    "int16": (dtypes.INT16, [30000, 2767]),
    "uint32": (dtypes.UINT32, [2**32 - 1, 1]),
    # Not small, but added with INT64 lengths it went through floats, which lose the + 1.
    "uint64": (dtypes.UINT64, [2**58 + 1, 3]),
    "uint64, one weight": (dtypes.UINT64, [2**58 + 1]),
}


@pytest.mark.parametrize("name", sorted(PATHS))
@pytest.mark.parametrize("dtype", sorted(SMALL))
def test_smaller_integer_types_add_in_64_bits(name, dtype):
    """A graph from a Matrix of a small type answers NetworkX's integers, not wrapped ones."""
    kind, weights = SMALL[dtype]
    G = path(4, weights)
    got = call(name, from_matrix(G, kind))
    assert got == call(name, G, backend="networkx")


def test_negative_edge_cycle_adds_small_types_in_64_bits():
    """A negative cycle, -100 around, whose walk passes -200: 56 in 8 bits, so it was missed."""
    G = nx.DiGraph([(0, 1, {"weight": -100}), (1, 2, {"weight": -100}), (2, 0, {"weight": 100})])
    assert nx.negative_edge_cycle(G) is True
    assert nx.negative_edge_cycle(from_matrix(G, dtypes.INT8)) is True


def test_uint64_weights_from_2_63_raise():
    G = path(3, [2**63, 1])
    with pytest.raises(OverflowError, match="could make a path length reach 2\\*\\*63"):
        call("single_source_bellman_ford_path_length", from_matrix(G, dtypes.UINT64))
