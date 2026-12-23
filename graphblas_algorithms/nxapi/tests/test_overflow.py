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
        return {k: plain(v, typed) for k, v in result.items()}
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
        lambda G: ga.distance_from(G, [0]),
    ),
    "bellman_ford_path_length": (
        lambda f, G, **kw: f(G, 0, 3, **kw),
        lambda G: ga.shortest_path_length(G, 0, 3),
    ),
    "bellman_ford_path": (
        lambda f, G, **kw: f(G, 0, 3, **kw),
        lambda G: ga.shortest_path(G, 0, 3),
    ),
    "all_pairs_bellman_ford_path_length": (
        lambda f, G, **kw: dict(f(G, **kw)),
        ga.distances,
    ),
    "floyd_warshall": (
        lambda f, G, **kw: f(G, **kw),
        ga.distances,
    ),
    "floyd_warshall_predecessor_and_distance": (
        lambda f, G, **kw: f(G, **kw)[1],
        ga.floyd_warshall_predecessor_and_distance,
    ),
}


ONE_PATH = {"bellman_ford_path", "bellman_ford_path_length"}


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
    if name in ONE_PATH and graph == "at the bound":
        # Without negative weights a short search adds Python's integers, which do not wrap
        want = call(name, AT[graph](), backend="networkx")
        assert call(name, AT[graph](), backend="graphblas") == want
        return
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
    # As above, but the length of a path of equal weights is a product in 64 bits
    if name == "bellman_ford_path" or (name in ONE_PATH and value != 2**61):
        want = call(name, path(4, [2**61, value]), backend="networkx")
        assert call(name, path(4, [2**61, value]), backend="graphblas") == want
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


@pytest.mark.parametrize("cutoff", [None, 2**62 - 1, 2**63])
def test_the_lengths_of_a_path_of_equal_weights(cutoff):
    """They are multiples of one Python integer."""
    G = path(4, [2**62])
    want = nx.dijkstra_predecessor_and_distance(G, 0, cutoff)
    assert nx.dijkstra_predecessor_and_distance(G, 0, cutoff, backend="graphblas") == want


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


# Sums of weights: cut_size and volume. Their bound is on the absolute values of every weight the
# matrix holds, an undirected edge twice.
def star(weights, create_using=nx.DiGraph):
    """Node 0 joined to 1, 2, ... by edges of `weights`."""
    G = nx.empty_graph(len(weights) + 1, create_using=create_using)
    G.add_weighted_edges_from((0, i, w) for i, w in enumerate(weights, 1))
    return G


SUMS = {
    "cut_size": (
        lambda f, G, **kw: f(G, [0], [1, 2], weight="weight", **kw),
        lambda G: ga.cut_size(G, G.set_to_vector({0}), G.set_to_vector({1, 2}), weighted=True),
    ),
    "volume": (
        lambda f, G, **kw: f(G, [0], weight="weight", **kw),
        lambda G: ga.volume(G, G.list_to_vector([0], values=1), weighted=True),
    ),
}
BELOW_SUMS = {
    "directed": lambda: star([2**62, 2**62 - 1]),
    "undirected": lambda: star([2**61, 2**61 - 1], nx.Graph),
}
AT_SUMS = {
    "directed": lambda: star([2**62, 2**62]),
    "undirected": lambda: star([2**61, 2**61], nx.Graph),
    "negative": lambda: star([2**62, -(2**62)]),
}


def sum_of(name, G, **kw):
    return plain(SUMS[name][0](getattr(nx, name), G, **kw))


@pytest.mark.parametrize("name", sorted(SUMS))
@pytest.mark.parametrize("graph", sorted(BELOW_SUMS))
def test_sums_just_below_the_bound_are_networkx_s(name, graph):
    """The absolute values add up to 2**63 - 1 or - 2, which INT64 holds."""
    want = sum_of(name, BELOW_SUMS[graph](), backend="networkx")
    assert sum_of(name, BELOW_SUMS[graph](), backend="graphblas") == want
    with graphblas_first():
        assert sum_of(name, BELOW_SUMS[graph]()) == want
    SUMS[name][1](convert(BELOW_SUMS[graph]()))


@pytest.mark.parametrize("name", sorted(SUMS))
@pytest.mark.parametrize("graph", sorted(AT_SUMS))
def test_sums_at_the_bound_raise(name, graph):
    """Every absolute value counts, so a negative weight cannot cancel a positive one."""
    with pytest.raises(OverflowError, match=r"reach 2\*\*63, .*Convert the weights to float\.$"):
        sum_of(name, AT_SUMS[graph](), backend="graphblas")
    with graphblas_first():  # left to NetworkX, as so few nodes are given
        assert sum_of(name, AT_SUMS[graph]()) == sum_of(name, AT_SUMS[graph](), backend="networkx")
    with pytest.raises(OverflowError):
        SUMS[name][1](convert(AT_SUMS[graph]()))


@pytest.mark.parametrize("times", [2, 3])
def test_volume_counts_a_repeated_node_in_its_bound(times):
    """NetworkX adds a node's degree once for each time the set names it."""
    G = star([2**62 - 1])
    if times == 2:
        want = nx.volume(star([2**62 - 1]), [0] * times, weight="weight", backend="networkx")
        assert nx.volume(G, [0] * times, weight="weight", backend="graphblas") == want
    else:
        with pytest.raises(OverflowError, match="counted up to 3 times"):
            nx.volume(G, [0] * times, weight="weight", backend="graphblas")


@pytest.mark.parametrize(
    "name", ["normalized_cut_size", "conductance", "edge_expansion", "mixing_expansion"]
)
@pytest.mark.parametrize("graph", ["directed", "undirected"])
def test_float_cut_measures_never_raise(name, graph):
    """Their answers are floats, so they add in floats."""

    def G():
        if graph == "undirected":
            return AT_SUMS[graph]()
        # Out of each set too, so that no volume is 0.
        return nx.DiGraph(
            [(0, 1, {"weight": 2**62}), (1, 2, {"weight": 2**62}), (2, 0, {"weight": 5})]
        )

    want = getattr(nx, name)(G(), [0], [1, 2], weight="weight", backend="networkx")
    got = getattr(nx, name)(G(), [0], [1, 2], weight="weight", backend="graphblas")
    assert got == pytest.approx(want, rel=1e-15)


@pytest.mark.parametrize("name", sorted(SUMS))
@pytest.mark.parametrize("dtype", ["int8", "uint8", "uint64"])
def test_sums_of_smaller_integer_types_are_added_in_64_bits(name, dtype):
    kind, weights = {
        "int8": (dtypes.INT8, [100, 100]),
        "uint8": (dtypes.UINT8, [200, 100]),
        "uint64": (dtypes.UINT64, [2**61, 2**61 - 1]),
    }[dtype]
    for create_using in (nx.DiGraph, nx.Graph):
        G = star(weights, create_using)
        assert sum_of(name, from_matrix(G, kind)) == sum_of(name, G, backend="networkx")


@pytest.mark.parametrize("name", sorted(SUMS))
def test_uint64_weights_from_2_63_raise_in_sums(name):
    with pytest.raises(OverflowError):
        sum_of(name, from_matrix(star([2**63, 1]), dtypes.UINT64))


@pytest.mark.parametrize("name", sorted(SUMS))
def test_sums_of_fp32_are_added_in_fp64(name):
    """In FP32 the sum of these stops at 2**24."""
    G = star([2.0**24, 1.0, 1.0])
    f = SUMS[name][0]
    want = f(getattr(nx, name), G, backend="networkx")
    assert f(getattr(nx, name), from_matrix(G, dtypes.FP32)) == want


def test_an_integer_laplacian_holds_its_sums_or_raises():
    weights = [2**61, 2**61, 2**61, 2**60 + 1]  # in all, 7/8 of 2**63
    L = ga.laplacian_matrix(convert(star(weights)))
    assert L.dtype == dtypes.INT64
    assert L.to_dense(0)[0].tolist() == [sum(weights), *(-w for w in weights)]
    below = from_matrix(star([2**62, 1]), dtypes.UINT64)
    assert ga.laplacian_matrix(below).to_dense(0)[0].tolist() == [2**62 + 1, -(2**62), -1]
    for G in (
        convert(star([2**62, 2**62])),
        convert(star([2**62, -(2**62)])),
        convert(star([2**61] * 5, nx.Graph)),
        from_matrix(star([2**63]), dtypes.UINT64),
    ):
        with pytest.raises(OverflowError, match="Convert the weights to float"):
            ga.laplacian_matrix(G)
    # A row holds the edge as often as `nodes` has its other end
    G = ga.Graph.from_coo([0], [1], [2**61])
    assert ga.laplacian_matrix(G, [0, 1, 1, 1])[0, 0].get() == 3 * 2**61
    with pytest.raises(OverflowError, match="in one row"):
        ga.laplacian_matrix(G, [0, 1, 1, 1, 1])


@pytest.mark.parametrize(
    "name",
    [
        "bethe_hessian_matrix",
        "bethe_hessian_spectrum",
        "laplacian_spectrum",
        "modularity_matrix",
        "modularity_spectrum",
        "normalized_laplacian_matrix",
        "normalized_laplacian_spectrum",
    ],
)
def test_matrices_of_floats_never_raise(name):
    """The degree of the hub is 5 * 2**61, more than INT64 holds."""
    f = getattr(ga, name)
    got, want = (f(convert(star([w] * 5, nx.Graph))) for w in (2**61, 2.0**61))
    if name.endswith("matrix"):
        got, want = got.to_dense(0), want.to_dense(0)
    else:
        got, want = np.sort(got), np.sort(want)
    assert np.abs(want).max() > 0
    np.testing.assert_allclose(got, want, atol=1e-9 * np.abs(want).max())


@pytest.mark.parametrize("dtype", ["INT8", "UINT16", "FP32"])
def test_spectra_are_found_in_fp64(dtype):
    G = nx.star_graph(5)
    nx.set_edge_attributes(G, 3, "weight")
    got = ga.adjacency_spectrum(from_matrix(G, dtypes.lookup_dtype(dtype)))
    assert got.dtype == np.complex128
    np.testing.assert_allclose(np.sort(got)[[0, -1]], [-3 * 5**0.5, 3 * 5**0.5], rtol=1e-14)


# The eccentricity names: lengths as the bellman_ford names find them, and the bounds add two.
ECCENTRICITY = ["center", "diameter", "eccentricity", "periphery", "radius"]


def eccentricity_call(name, G, **kw):
    return plain(getattr(nx, name)(G, weight="weight", **kw))


@pytest.mark.parametrize("name", ECCENTRICITY)
def test_eccentricities_just_below_the_bound_are_networkx_s(name):
    want = eccentricity_call(name, below(), backend="networkx")
    assert eccentricity_call(name, below(), backend="graphblas") == want
    with graphblas_first():
        assert eccentricity_call(name, below()) == want


@pytest.mark.parametrize("name", ECCENTRICITY)
@pytest.mark.parametrize("value", [2**60, 2**61, 2**61 + 1])
def test_eccentricities_at_the_bound_raise(name, value):
    """At 2**61 every length fits, but the bounds add two of them: `periphery` answered [0]."""
    with pytest.raises(OverflowError, match="could make a path length reach 2\\*\\*63"):
        eccentricity_call(name, path(4, [2**61, value]), backend="graphblas")
    with graphblas_first(), pytest.raises(OverflowError):
        eccentricity_call(name, path(4, [2**61, value]))


def test_eccentricity_called_directly_raises():
    with pytest.raises(OverflowError):
        ga.eccentricity(convert(AT["at the bound"]()))
    with pytest.raises(OverflowError):
        ga.periphery(convert(AT["at the bound"]()))


@pytest.mark.parametrize("name", ECCENTRICITY)
@pytest.mark.parametrize("dtype", ["int8", "uint32"])
def test_eccentricities_of_smaller_integer_types_are_added_in_64_bits(name, dtype):
    kind, weights = SMALL[dtype]
    G = path(4, weights)
    assert eccentricity_call(name, from_matrix(G, kind)) == eccentricity_call(
        name, G, backend="networkx"
    )


def test_a_heavy_self_loop_counts_in_a_sum_and_not_in_a_length():
    G = DiGraph.from_coo([0, 1, 0, 1], [0, 1, 1, 2], [2**62, 2**62, 1, 1])
    assert ga.distance_from(G, [0]).to_dense().tolist() == [0, 1, 2]
    with pytest.raises(OverflowError, match="a sum of them reach 2\\*\\*63"):
        ga.contract(G, G.dict_to_vector(dict.fromkeys(G, 0)))
