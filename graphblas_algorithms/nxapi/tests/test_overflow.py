"""Integer weights large enough that a result could pass 2**63 are left to NetworkX.

NetworkX adds integer weights as Python integers, which never overflow; this backend adds them as
64-bit integers, which wrap silently. Just below each bound the backend answers as NetworkX does.
At the bound its kernels raise IntegerOverflowError: under `backend_priority` NetworkX answers
instead, with `backend="graphblas"` NetworkX raises from it, and a direct call raises it.
"""

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, dtypes

import graphblas_algorithms as ga
from graphblas_algorithms import DiGraph, Graph

from ._overflow import declined, graphblas_first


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
def test_path_lengths_at_the_bound_are_left_to_networkx(name, graph):
    want = call(name, AT[graph](), backend="networkx")
    for fallback_to_nx in (False, True):  # a NetworkX graph needs no fallback
        with graphblas_first(fallback_to_nx=fallback_to_nx):
            assert call(name, AT[graph]()) == want
    with declined("could make a path length reach 2\\*\\*63"):
        call(name, AT[graph](), backend="graphblas")
    with pytest.raises(OverflowError, match="could make a path length reach 2\\*\\*63"):
        PATHS[name][1](convert(AT[graph]()))


@pytest.mark.parametrize("name", sorted(PATHS))
def test_a_backend_graph_at_the_bound_is_left_to_networkx_with_fallback(name):
    """NetworkX converts this backend's graph back only with `fallback_to_nx` on.

    Without it NetworkX has no other backend to try, and raises its own NotImplementedError.
    """
    want = call(name, AT["at the bound"](), backend="networkx")
    with graphblas_first(fallback_to_nx=True):
        assert call(name, convert(AT["at the bound"]())) == want
    with graphblas_first(), pytest.raises(NotImplementedError, match="not implemented by"):
        call(name, convert(AT["at the bound"]()))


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
    with declined():
        call(name, path(4, [2**61, value]), backend="graphblas")
    want = call(name, path(4, [2**61, value]), backend="networkx")
    with graphblas_first():
        assert call(name, path(4, [2**61, value])) == want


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
    with declined():
        nx.negative_edge_cycle(G(), backend="graphblas")
    with graphblas_first():
        assert nx.negative_edge_cycle(G()) is nx.negative_edge_cycle(G(), backend="networkx")
    with pytest.raises(OverflowError):
        ga.negative_edge_cycle(convert(G()))


def test_ego_graph_with_a_distance_at_the_bound():
    """Its walk adds lengths as the bellman_ford names do."""
    radius = 2**61
    want = nx.ego_graph(below(), 0, radius, distance="weight", backend="networkx")
    got = nx.ego_graph(below(), 0, radius, distance="weight", backend="graphblas")
    assert sorted(got) == sorted(want) == [0, 1, 2]
    with declined():
        nx.ego_graph(AT["at the bound"](), 0, radius, distance="weight", backend="graphblas")
    want = nx.ego_graph(AT["at the bound"](), 0, radius, distance="weight", backend="networkx")
    with graphblas_first("generators"):
        got = nx.ego_graph(AT["at the bound"](), 0, radius, distance="weight")
    assert type(got) is nx.Graph
    assert sorted(got.edges(data=True)) == sorted(want.edges(data=True))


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
        ga.single_source_bellman_ford_path_length(from_matrix(G, dtypes.UINT64), 0)
    # Converted back, they are NetworkX's Python integers.
    with graphblas_first(fallback_to_nx=True):
        got = call("single_source_bellman_ford_path_length", from_matrix(G, dtypes.UINT64))
    assert got == call("single_source_bellman_ford_path_length", G, backend="networkx")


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
        lambda G: ga.cut_size(G, G.set_to_vector({0}), G.set_to_vector({1, 2}), is_weighted=True),
    ),
    "volume": (
        lambda f, G, **kw: f(G, [0], weight="weight", **kw),
        lambda G: ga.volume(G, G.set_to_vector({0}, dtype=int), weighted=True),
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
def test_sums_at_the_bound_are_left_to_networkx(name, graph):
    """Every absolute value counts, so a negative weight cannot cancel a positive one."""
    want = sum_of(name, AT_SUMS[graph](), backend="networkx")
    with graphblas_first():
        assert sum_of(name, AT_SUMS[graph]()) == want
    with graphblas_first(fallback_to_nx=True):
        assert sum_of(name, convert(AT_SUMS[graph]())) == want
    with declined("could make a sum of them reach 2\\*\\*63"):
        sum_of(name, AT_SUMS[graph](), backend="graphblas")
    with pytest.raises(OverflowError, match="could make a sum of them reach 2\\*\\*63"):
        SUMS[name][1](convert(AT_SUMS[graph]()))


@pytest.mark.parametrize("times", [2, 3])
def test_volume_counts_a_repeated_node_in_its_bound(times):
    """NetworkX adds a node's degree once for each time the set names it."""
    G = star([2**62 - 1])
    if times == 2:
        want = nx.volume(star([2**62 - 1]), [0] * times, weight="weight", backend="networkx")
        assert nx.volume(G, [0] * times, weight="weight", backend="graphblas") == want
    else:
        with declined("counted up to 3 times"):
            nx.volume(G, [0] * times, weight="weight", backend="graphblas")
        want = nx.volume(star([2**62 - 1]), [0] * times, weight="weight", backend="networkx")
        with graphblas_first():
            assert nx.volume(star([2**62 - 1]), [0] * times, weight="weight") == want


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
        SUMS[name][1](from_matrix(star([2**63, 1]), dtypes.UINT64))


# The eccentricity names: lengths as the bellman_ford names find them, and `usebounds` adds two.
ECCENTRICITY = {
    "eccentricity": lambda f, G, **kw: f(G, weight="weight", **kw),
    "diameter": lambda f, G, **kw: f(G, weight="weight", **kw),
    "radius": lambda f, G, **kw: f(G, weight="weight", **kw),
    "center": lambda f, G, **kw: f(G, weight="weight", **kw),
    "periphery": lambda f, G, **kw: f(G, weight="weight", **kw),
    "diameter, bounded": lambda f, G, **kw: f(G, weight="weight", usebounds=True, **kw),
    "radius, bounded": lambda f, G, **kw: f(G, weight="weight", usebounds=True, **kw),
    "center, bounded": lambda f, G, **kw: f(G, weight="weight", usebounds=True, **kw),
    "periphery, bounded": lambda f, G, **kw: f(G, weight="weight", usebounds=True, **kw),
}


def eccentricity_call(name, G, **kw):
    return plain(ECCENTRICITY[name](getattr(nx, name.split(",")[0]), G, **kw))


@pytest.mark.parametrize("name", sorted(ECCENTRICITY))
def test_eccentricities_just_below_the_bound_are_networkx_s(name):
    want = eccentricity_call(name, below(), backend="networkx")
    assert eccentricity_call(name, below(), backend="graphblas") == want
    with graphblas_first():
        assert eccentricity_call(name, below()) == want


@pytest.mark.parametrize("name", sorted(ECCENTRICITY))
@pytest.mark.parametrize("value", [2**60, 2**61, 2**61 + 1])
def test_eccentricities_at_the_bound_are_left_to_networkx(name, value):
    """At 2**61 every length fits, but the bounds add two of them: `periphery` answered [0]."""
    with declined("could make a path length reach 2\\*\\*63"):
        eccentricity_call(name, path(4, [2**61, value]), backend="graphblas")
    want = eccentricity_call(name, path(4, [2**61, value]), backend="networkx")
    with graphblas_first():
        assert eccentricity_call(name, path(4, [2**61, value])) == want


def test_eccentricity_called_directly_raises():
    with pytest.raises(OverflowError):
        ga.eccentricity(convert(AT["at the bound"]()))
    with pytest.raises(OverflowError):
        ga.periphery(convert(AT["at the bound"]()), usebounds=True)


@pytest.mark.parametrize("name", sorted(ECCENTRICITY))
@pytest.mark.parametrize("dtype", ["int8", "uint32"])
def test_eccentricities_of_smaller_integer_types_are_added_in_64_bits(name, dtype):
    kind, weights = SMALL[dtype]
    G = path(4, weights)
    assert eccentricity_call(name, from_matrix(G, kind)) == eccentricity_call(
        name, G, backend="networkx"
    )


# Node arguments as one-shot iterators. NetworkX answers with the arguments it was given, so a
# wrapper that read an iterator before its kernel raised would leave NetworkX one already spent,
# and NetworkX would answer, wrongly and without an error, as if given no nodes.
ITERATED = {
    "cut_size": (
        lambda: path(4, [2**61, 2**61 + 7]),
        lambda f, G, nodes, **kw: f(G, nodes([0, 1]), nodes([2, 3]), weight="weight", **kw),
    ),
    "volume": (
        lambda: path(4, [2**61, 2**61 + 7]),
        lambda f, G, nodes, **kw: f(G, nodes([1, 2, 1, 2]), weight="weight", **kw),
    ),
    "average_degree_connectivity": (
        lambda: path(5, [2**62]),
        lambda f, G, nodes, **kw: f(G, nodes=nodes([1, 2]), weight="weight", **kw),
    ),
    "average_neighbor_degree": (
        lambda: path(5, [2**62]),
        lambda f, G, nodes, **kw: f(G, nodes=nodes([1, 2]), weight="weight", **kw),
    ),
    "degree_mixing_matrix": (
        lambda: path(5, [2**62]),
        lambda f, G, nodes, **kw: f(
            G, nodes=nodes([1, 2]), weight="weight", mapping={2**62: 0, 2**63: 1}, **kw
        ).tolist(),
    ),
    "degree_pearson_correlation_coefficient": (
        lambda: path(5, [2**62, 2**62 + 1]),
        lambda f, G, nodes, **kw: f(G, nodes=nodes([0, 1, 2, 3]), weight="weight", **kw),
    ),
    "degree_assortativity_coefficient": (
        lambda: path(5, [2**62, 2**62 + 1]),
        lambda f, G, nodes, **kw: f(G, nodes=nodes([0, 1, 2, 3]), weight="weight", **kw),
    ),
    "eccentricity": (
        lambda: path(4, [2**61, 2**61 + 1]),
        lambda f, G, nodes, **kw: f(G, v=nodes([0, 1]), weight="weight", **kw),
    ),
}
ONE_SHOT = {"iterator": iter, "generator": lambda nodes: (node for node in nodes)}


@pytest.mark.parametrize("name", sorted(ITERATED))
@pytest.mark.parametrize("kind", sorted(ONE_SHOT))
def test_a_one_shot_iterator_of_nodes_at_the_bound_gets_networkx_s_answer(name, kind):
    build, call = ITERATED[name]
    func = getattr(nx, name)
    with declined():  # given a list, the kernel finds the bound
        call(func, build(), list, backend="graphblas")
    want = call(func, build(), ONE_SHOT[kind], backend="networkx")
    for fallback_to_nx in (False, True):
        with graphblas_first(fallback_to_nx=fallback_to_nx):
            got = call(func, build(), ONE_SHOT[kind])
        assert repr(got) == repr(want)  # repr: NetworkX's own answer may be nan


@pytest.mark.parametrize(
    ("name", "parameters"),
    [
        ("cut_size", ["S", "T"]),
        ("volume", ["S"]),
        ("average_degree_connectivity", ["nodes"]),
        ("degree_pearson_correlation_coefficient", ["nodes"]),
        ("eccentricity", ["v"]),
    ],
)
def test_only_a_weighted_call_with_an_iterator_of_nodes_is_declined(name, parameters):
    """Unweighted sums count edges or nodes, which cannot reach 2**63."""
    from graphblas_algorithms.interface import Dispatcher

    G = path(4, [1, 2])
    for parameter in parameters:
        nodes = {p: [0, 1] for p in parameters} | {parameter: iter([0, 1])}
        reason = Dispatcher.can_run(name, (G,), {**nodes, "weight": "weight"})
        assert f"reads an iterator `{parameter}`" in reason
        assert Dispatcher.can_run(name, (G,), {**nodes, "weight": None}) is True
    lists = {p: [0, 1] for p in parameters}
    assert Dispatcher.can_run(name, (G,), {**lists, "weight": "weight"}) is True
