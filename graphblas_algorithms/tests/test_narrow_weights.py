"""Weights of np.float32, np.float16 or np.complex64, which NetworkX adds in their own type.

NumPy (NEP 50, NumPy 2) adds such a value and a Python number, or one of its own type, in that
narrow type, so NetworkX's sums change type along a path wherever its weights do. A GraphBLAS
matrix holds every value in the one dtype numpy infers for them all. A narrow type beside other
numbers is left to NetworkX, for every name. Weights that are all np.float32 are served where
the answer is NetworkX's exactly, and left to NetworkX elsewhere. Each case is checked three
ways: NetworkX itself, graphblas called by name, and NetworkX with graphblas first in its
priority (`backend_priority`, with `fallback_to_nx` off).
"""

from collections.abc import Iterator

import networkx as nx
import numpy as np
import pytest
from networkx.utils.backends import _registered_algorithms

from graphblas_algorithms import interface
from graphblas_algorithms.interface import Dispatcher

f32 = np.float32

# How each name is called; G first, then `backend=` when given.
CALLS = {
    "bellman_ford_path": lambda f, G, **kw: f(G, 0, 7, weight="weight", **kw),
    "negative_edge_cycle": lambda f, G, **kw: f(G, weight="weight", **kw),
    "center": lambda f, G, **kw: f(G, weight="weight", **kw),
    "periphery": lambda f, G, **kw: f(G, weight="weight", **kw),
    "floyd_warshall_numpy": lambda f, G, **kw: f(G, weight="weight", **kw),
    "adjacency_matrix": lambda f, G, **kw: f(G, weight="weight", **kw),
    # Left to NetworkX for weights all np.float32. The lengths first: NetworkX's are np.float32.
    "single_source_bellman_ford_path_length": lambda f, G, **kw: f(G, 0, weight="weight", **kw),
    "bellman_ford_path_length": lambda f, G, **kw: f(G, 0, 7, weight="weight", **kw),
    "all_pairs_bellman_ford_path_length": lambda f, G, **kw: f(G, weight="weight", **kw),
    "eccentricity": lambda f, G, **kw: f(G, weight="weight", **kw),
    "diameter": lambda f, G, **kw: f(G, weight="weight", **kw),
    "radius": lambda f, G, **kw: f(G, weight="weight", **kw),
    "floyd_warshall": lambda f, G, **kw: f(G, weight="weight", **kw),
    "floyd_warshall_predecessor_and_distance": lambda f, G, **kw: f(G, weight="weight", **kw),
    "closeness_centrality": lambda f, G, **kw: f(G, distance="weight", **kw),
    "harmonic_centrality": lambda f, G, **kw: f(G, distance="weight", **kw),
    "wiener_index": lambda f, G, **kw: f(G, weight="weight", **kw),
    "average_shortest_path_length": lambda f, G, **kw: f(G, weight="weight", **kw),
    "cut_size": lambda f, G, **kw: f(G, set(range(10)), weight="weight", **kw),
    "volume": lambda f, G, **kw: f(G, set(range(10)), weight="weight", **kw),
    "mutual_weight": lambda f, G, **kw: f(G, 0, 1, weight="weight", **kw),
    "laplacian_matrix": lambda f, G, **kw: f(G, weight="weight", **kw),
    "pagerank": lambda f, G, **kw: f(G, weight="weight", **kw),
    "clustering": lambda f, G, **kw: f(G, weight="weight", **kw),
    "ego_graph": lambda f, G, **kw: f(G, 0, radius=1.3, distance="weight", **kw),
}
EXACT = sorted(interface._FLOAT32_EXACT)
LEFT = sorted(CALLS.keys() - interface._FLOAT32_EXACT)


def plain(value):
    """A result as dicts, lists and Python numbers, to compare exactly.

    A narrow NumPy scalar keeps its type beside its value as a Python number: NumPy compares
    np.float32 with a Python float in float32, and a caller adds it in float32.
    """
    value = Dispatcher.convert_to_nx(value)
    if isinstance(value, Iterator):
        value = list(value)
    if isinstance(value, nx.Graph):
        edges = [
            ((u, v) if value.is_directed() else tuple(sorted((u, v))), plain(d))
            for u, v, d in value.edges(data=True)
        ]
        return sorted(value.nodes), sorted(edges, key=repr)
    if hasattr(value, "toarray"):
        value = value.toarray()
    if isinstance(value, np.ndarray):
        return str(value.dtype), value.tolist()
    if isinstance(value, dict):
        return {key: plain(val) for key, val in value.items()}
    if isinstance(value, list | tuple):
        return [plain(item) for item in value]
    if isinstance(value, np.float16 | np.float32 | np.complex64):
        return f"np.{type(value).__name__}", value.item()
    if isinstance(value, np.generic):
        return value.item()
    return value


def outcome(name, G, mode, backend_priority=None):
    """("value", result) or ("raised", exception type), on a copy of `G`.

    ("declined", None) where graphblas, called by name, raises NotImplementedError.
    """
    G = G.copy()
    func = _registered_algorithms[name]
    try:
        if mode == "automatic":
            with backend_priority("generators" if name == "ego_graph" else "algos"):
                return "value", plain(CALLS[name](func, G))
        return "value", plain(CALLS[name](func, G, backend=mode))
    except NotImplementedError:
        if mode == "graphblas":
            return "declined", None
        raise
    except Exception as exc:
        return "raised", type(exc).__name__


def weighted(value, *, directed=False, seed=0, n=30):
    """A connected random graph; `value(k, rng)` weighs its k-th edge, or None for no weight."""
    rng = np.random.default_rng(seed)
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(range(n))
    pairs = [(i, (i + 1) % n) for i in range(n)]
    pairs += [(int(u), int(v)) for u, v in rng.integers(0, n, (3 * n, 2)) if u != v]
    if directed:
        pairs += [(v, u) for u, v in pairs[::4]]  # some both ways, as mutual_weight reads
    for k, (u, v) in enumerate(dict.fromkeys(pairs)):
        w = value(k, rng)
        G.add_edge(u, v) if w is None else G.add_edge(u, v, weight=w)
    return G


def tenth(rng):
    return float(rng.choice([0.1, 0.2, 0.3, 0.7, 1.1, 2.6]))


def all_f32(k, rng):
    return f32(tenth(rng))


MIXES = {
    "np.float32 beside floats": lambda k, rng: f32(tenth(rng)) if k % 2 else tenth(rng),
    "one np.float32 among floats": lambda k, rng: f32(tenth(rng)) if k == 3 else tenth(rng),
    "np.float32 beside np.float64": lambda k, rng: (
        f32(tenth(rng)) if k % 2 else np.float64(tenth(rng))
    ),
    "np.float32 beside ints": lambda k, rng: f32(tenth(rng)) if k % 2 else int(rng.integers(1, 4)),
    "np.float32 beside bools": lambda k, rng: f32(tenth(rng)) if k % 3 else True,
    "np.float32 beside no weight": lambda k, rng: f32(tenth(rng)) if k % 2 else None,
    "np.float16 beside floats": lambda k, rng: np.float16(tenth(rng)) if k % 2 else tenth(rng),
    "np.float16 beside np.float32": lambda k, rng: (
        np.float16(tenth(rng)) if k % 2 else f32(tenth(rng))
    ),
    "np.float16 only": lambda k, rng: np.float16(tenth(rng)),
}


def known(name):
    if name not in _registered_algorithms:
        pytest.skip(f"{name} is not dispatched by this NetworkX")


@pytest.mark.skipif(not interface._float32_sums_stay_float32(), reason="needs NEP 50 (NumPy 2)")
def test_networkx_adds_float32_weights_in_float32():
    """The premise: NetworkX's lengths differ for the same values as Python floats."""
    G = nx.Graph([(0, 1, {"weight": f32(0.1)}), (1, 2, {"weight": f32(0.2)})])
    H = nx.Graph([(0, 1, {"weight": float(f32(0.1))}), (1, 2, {"weight": float(f32(0.2))})])
    lengths = nx.single_source_bellman_ford_path_length(G, 0)
    assert type(lengths[2]) is f32
    # Compared as Python floats: NumPy compares np.float32 with a Python float in float32.
    assert float(lengths[2]) == float(f32(0.1) + f32(0.2)) != float(f32(0.1)) + float(f32(0.2))
    assert float(lengths[2]) != nx.single_source_bellman_ford_path_length(H, 0)[2]


@pytest.mark.skipif(not interface._float32_sums_stay_float32(), reason="needs NEP 50 (NumPy 2)")
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("name", EXACT)
def test_float32_weights_are_added_as_networkx_adds_them(name, directed, seed, backend_priority):
    known(name)
    G = weighted(all_f32, directed=directed, seed=seed)
    expected = outcome(name, G, "networkx")
    assert outcome(name, G, "graphblas") == expected  # served, with NetworkX's answer
    assert outcome(name, G, "automatic", backend_priority) == expected


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("name", LEFT)
def test_float32_weights_are_left_to_networkx_where_it_adds_otherwise(
    name, directed, backend_priority
):
    known(name)
    G = weighted(all_f32, directed=directed)
    assert outcome(name, G, "graphblas") == ("declined", None)
    assert outcome(name, G, "automatic", backend_priority) == outcome(name, G, "networkx")


@pytest.mark.parametrize("mix", sorted(MIXES))
@pytest.mark.parametrize("name", sorted(CALLS))
def test_a_narrow_type_beside_other_numbers_is_left_to_networkx(name, mix, backend_priority):
    known(name)
    G = weighted(MIXES[mix], directed=name == "mutual_weight")
    assert outcome(name, G, "graphblas") == ("declined", None)
    assert outcome(name, G, "automatic", backend_priority) == outcome(name, G, "networkx")


@pytest.mark.parametrize("name", LEFT)
def test_a_cached_float32_conversion_is_not_read_where_it_adds_otherwise(name, backend_priority):
    """A conversion made for a name served on these weights is cached for the next name."""
    known(name)
    G = weighted(all_f32, directed=name == "mutual_weight")
    nx.bellman_ford_path(G, 0, 7, backend="graphblas")
    nx.floyd_warshall_numpy(G, backend="graphblas")  # its conversion, too, may serve the next
    assert G.__networkx_cache__["backends"]["graphblas"]
    assert outcome(name, G, "graphblas") == ("declined", None)
    expected = outcome(name, G, "networkx")
    with backend_priority("generators" if name == "ego_graph" else "algos"):
        got = "value", plain(CALLS[name](_registered_algorithms[name], G))
    assert got == expected


@pytest.mark.skipif(not interface._float32_sums_stay_float32(), reason="needs NEP 50 (NumPy 2)")
@pytest.mark.parametrize(
    "method", ["dijkstra", "bellman-ford", "floyd-warshall", "floyd-warshall-numpy"]
)
def test_networkx_s_own_sums_of_float32_lengths_stay_its_own(method, backend_priority):
    """average_shortest_path_length, left to NetworkX, adds what the lengths' names give it.

    Lengths served as Python floats would make that sum float64 under the priority.
    """
    G = weighted(all_f32)
    expected = nx.average_shortest_path_length(G.copy(), weight="weight", method=method)
    assert type(expected) is (float if method == "floyd-warshall-numpy" else f32)
    for name in ["single_source_bellman_ford_path_length", "floyd_warshall"]:
        assert outcome(name, G, "graphblas") == ("declined", None)
    with backend_priority("algos"):
        got = nx.average_shortest_path_length(G.copy(), weight="weight", method=method)
    assert type(got) is type(expected)
    assert got == expected


@pytest.mark.parametrize("radius", [0.2, 0.3, 0.30000001192092896])
def test_ego_graph_compares_float32_lengths_with_its_radius_in_networkx(
    radius, graphblas_generators
):
    """NetworkX compares np.float32(0.1) * 3, summed, with 0.3 in float32, where they are equal."""
    G = nx.path_graph(6)
    nx.set_edge_attributes(G, f32(0.1), "weight")
    expected = sorted(nx.ego_graph(G, 0, radius=radius, distance="weight", backend="networkx"))
    assert sorted(nx.ego_graph(G, 0, radius=radius, distance="weight")) == expected
    with pytest.raises(NotImplementedError):
        nx.ego_graph(G, 0, radius=radius, distance="weight", backend="graphblas")


@pytest.mark.parametrize("name", ["reverse", "edge_boundary", "ego_graph"])
def test_a_rebuild_of_float32_weights_is_left_to_networkx(name, backend_priority):
    """It would carry them as Python floats, which NetworkX's own code then adds in float64."""
    calls = {
        "reverse": nx.reverse,
        "edge_boundary": lambda G, **kw: list(nx.edge_boundary(G, range(10), data="weight", **kw)),
        "ego_graph": lambda G, **kw: nx.ego_graph(G, 0, radius=2, **kw),
    }
    G = weighted(all_f32, directed=True)
    expected = calls[name](G.copy(), backend="networkx")
    with pytest.raises(NotImplementedError):
        calls[name](G.copy(), backend="graphblas")
    with backend_priority("generators" if name != "edge_boundary" else "algos"):
        got = calls[name](G.copy())
    assert plain(got) == plain(expected)
    if name == "edge_boundary":
        weights = [w for *_, w in got]
    else:
        weights = [d["weight"] for *_, d in got.edges(data=True)]
    assert weights
    assert all(type(w) is f32 for w in weights)


def test_without_nep_50_float32_weights_are_left_to_networkx(monkeypatch, backend_priority):
    """With NumPy's older rule NetworkX's sums are float64 from the first weight on."""
    G = weighted(all_f32)
    assert outcome("bellman_ford_path", G, "graphblas")[0] == "value"
    monkeypatch.setattr(interface, "_float32_sums_stay_float32", lambda: False)
    for name in EXACT:
        assert outcome(name, G, "graphblas") == ("declined", None)
        assert outcome(name, G, "automatic", backend_priority) == outcome(name, G, "networkx")


@pytest.mark.parametrize("mix", sorted(MIXES))
def test_the_conversion_refuses_a_mix_for_every_name(mix):
    G = weighted(MIXES[mix])
    for kwargs in [
        {"edge_attrs": {"weight": 1}, "name": "pagerank"},
        {"preserve_edge_attrs": True, "name": "reverse"},
    ]:
        if mix == "np.float32 beside no weight" and "preserve_edge_attrs" in kwargs:
            continue  # refused for the edges without data, as before
        with pytest.raises(NotImplementedError, match=r"np\.float16|np\.float32|float16"):
            Dispatcher.convert_from_nx(G, **kwargs)


@pytest.mark.parametrize(
    ("kwargs", "call"),
    [
        ({"edge_attrs": {"weight": 1}, "name": "center"}, None),
        (
            {"edge_attrs": {"weight": 1}, "name": "closeness_centrality"},
            lambda H: Dispatcher.closeness_centrality(H, distance="weight"),
        ),
        ({"preserve_edge_attrs": True, "name": "reverse"}, Dispatcher.reverse),
    ],
)
def test_the_conversion_keeps_float32_and_marks_it(kwargs, call):
    """Kept, so NetworkX's cache holds a good conversion; a name that adds otherwise declines."""
    G = weighted(all_f32, directed=True)
    H = Dispatcher.convert_from_nx(G, **kwargs)
    assert H._A.dtype == "FP32"
    assert H._narrow_weights is f32
    if call is not None:
        with pytest.raises(NotImplementedError, match=r"all np\.float32"):
            call(H)


@pytest.mark.skipif(not interface._float32_sums_stay_float32(), reason="needs NEP 50 (NumPy 2)")
@pytest.mark.parametrize(
    "first", ["single_source_bellman_ford_path_length", "closeness_centrality"]
)
def test_a_name_left_to_networkx_leaves_the_cache_to_the_names_served(first):
    """NetworkX marks a conversion that raises as failed, for every later name on the graph."""
    G = weighted(all_f32)
    with pytest.raises(NotImplementedError):
        CALLS[first](_registered_algorithms[first], G, backend="graphblas")
    expected = nx.center(G.copy(), weight="weight", backend="networkx")
    assert nx.center(G, weight="weight", backend="graphblas") == expected


def test_complex64_weights_are_left_to_networkx():
    G = weighted(lambda k, rng: np.complex64(tenth(rng) + 1j))
    H = Dispatcher.convert_from_nx(G, edge_attrs={"weight": 1}, name="adjacency_matrix")
    assert H._narrow_weights is np.complex64
    with pytest.raises(NotImplementedError, match="complex64"):
        Dispatcher.adjacency_matrix(H, weight="weight")
    with pytest.raises(NotImplementedError):
        nx.adjacency_matrix(G, weight="weight", backend="graphblas")
    G = weighted(lambda k, rng: np.complex64(1j) if k % 2 else complex(tenth(rng), 1))
    with pytest.raises(NotImplementedError, match=r"np\.complex64"):
        Dispatcher.convert_from_nx(G, edge_attrs={"weight": 1}, name="adjacency_matrix")


@pytest.mark.parametrize(
    "value",
    [
        lambda k, rng: rng.uniform(0.1, 3),
        lambda k, rng: float(k % 5 + 1),
        lambda k, rng: 0.1 * (k % 7),
    ],
)
def test_other_floats_are_not_narrow(value):
    """Floats none of which round-trip through float32 are not read; whole ones are, and pass."""
    G = weighted(value)
    H = Dispatcher.convert_from_nx(G, edge_attrs={"weight": 1}, name="closeness_centrality")
    assert interface._narrow_weights(G, "weight", H) is None
    assert getattr(H, "_narrow_weights", None) is None


def test_a_graph_of_this_backends_is_read_as_its_matrix_holds_it():
    """A graph built here from float32 values is this backend's own, read as it is held.

    One converted for a NetworkX call keeps that call's rule.
    """
    import graphblas_algorithms as ga

    G = weighted(all_f32)
    built = ga.Graph.from_networkx(G, weight="weight")
    nx.closeness_centrality(built, distance="weight", backend="graphblas")
    converted = Dispatcher.convert_from_nx(G, edge_attrs={"weight": 1}, name="center")
    with pytest.raises(NotImplementedError):
        nx.closeness_centrality(converted, distance="weight", backend="graphblas")


def test_every_name_that_reads_weights_has_a_note_on_narrow_ones():
    from _nx_graphblas import core

    from ._dispatched import dispatcher_functions

    assert set(core.FLOAT32_SERVED) == interface._FLOAT32_EXACT
    noted = core.FLOAT32_SERVED + core.NARROW_LENGTHS_LEFT + core.NARROW_LEFT
    assert len(set(noted)) == len(noted)
    assert core.get_functions().keys() >= interface._FLOAT32_EXACT
    # These leave any weight to NetworkX (their notes say so).
    unweighted = {
        "betweenness_centrality",
        "betweenness_centrality_subset",
        "edge_betweenness_centrality",
        "edge_betweenness_centrality_subset",
        "group_closeness_centrality",
    }
    for name in dispatcher_functions().keys() - unweighted:
        declared = interface._declared(name)
        if declared.attribute_parameters or declared.preserves_edge_attrs:
            assert name in noted, name


class _CountedReads(dict):
    """Edge data that counts the looks for a key: NetworkX's edge views ask `in`, then index."""

    reads = 0

    def get(self, key, default=None):
        type(self).reads += 1
        return super().get(key, default)

    def __contains__(self, key):
        type(self).reads += 1
        return super().__contains__(key)


@pytest.mark.parametrize("directed", [False, True])
def test_the_weights_types_come_from_the_conversion_s_own_walk(directed):
    """Plain float weights cost no second walk of the edges, even where they fit a float32."""

    class Counted(nx.DiGraph if directed else nx.Graph):
        edge_attr_dict_factory = _CountedReads

    G = Counted()
    G.add_weighted_edges_from((i, (i * 7 + 1) % 50, 0.5 + i % 3) for i in range(50))
    _CountedReads.reads = 0
    H = Dispatcher.convert_from_nx(G, edge_attrs={"weight": 1}, name="pagerank")
    # One walk, plus a look or so elsewhere; a second walk would read every edge again.
    assert G.number_of_edges() <= _CountedReads.reads < 2 * G.number_of_edges()
    assert not hasattr(H, "_weight_types")
    assert getattr(H, "_narrow_weights", None) is None


@pytest.mark.parametrize(
    "values",
    [
        [1.0, 0.5],
        [1, 2],
        [True, False],
        [1, 2.5],
        [np.int64(3), 2],
        [np.float32(0.5), np.float32(1.5)],
        [np.float32(0.5), 1.5],
        [1 + 2j, 3.0],
        [np.complex64(1 + 2j), np.complex64(1)],
        [None, 2.5],
        [-1.5, 2**53],
    ],
)
@pytest.mark.parametrize("directed", [False, True])
def test_the_conversion_s_matrix_is_networkx_s_scipy_array(values, directed):
    """`from_networkx` builds what `gb.io.from_networkx` builds, self-loops included."""
    import graphblas as gb

    from graphblas_algorithms.classes._utils import _weighted_matrix

    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(range(6))
    for k, (u, v) in enumerate([(0, 1), (1, 2), (2, 2), (3, 1), (4, 4), (5, 0)]):
        value = values[k % len(values)]
        G.add_edge(u, v) if value is None else G.add_edge(u, v, weight=value)
    index = {node: i for i, node in enumerate(G)}
    expected = gb.io.from_networkx(G, nodelist=index, weight="weight")
    got, types = _weighted_matrix(G, index, "weight", None)
    assert got.isequal(expected, check_dtype=True)
    assert types == {int if v is None else type(v) for v in values}
