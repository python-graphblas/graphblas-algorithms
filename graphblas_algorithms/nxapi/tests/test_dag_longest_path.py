"""dag_longest_path and the weighted dag_longest_path_length against NetworkX.

Where several paths are longest, NetworkX's pick follows its order of nodes and predecessors,
and this backend's need not: a path is checked to be a path of the graph whose weights add up,
as NetworkX adds them, to NetworkX's length. Given `topo_order`, the path must be NetworkX's.
"""

import itertools
import zlib
from fractions import Fraction

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi
from graphblas_algorithms.algorithms import dag as dag_kernel
from graphblas_algorithms.interface import Dispatcher

# The graphs are shared, so a call may meet a conversion an earlier one cached.
pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

NAMES = ["dag_longest_path", "dag_longest_path_length"]


def _outcome(call):
    try:
        return "answer", call()
    except Exception as exc:
        return type(exc), str(exc)


def _three_ways(name, G, **kwargs):
    """NetworkX's outcome, graphblas's by name, and NetworkX's with graphblas first."""
    func = getattr(nx, name)
    want = _outcome(lambda: func(G, backend="networkx", **kwargs))
    got = _outcome(lambda: func(G, backend="graphblas", **kwargs))
    config = nx.config.backend_priority
    before, fallback = list(config.algos), nx.config.fallback_to_nx
    config.algos, nx.config.fallback_to_nx = ["graphblas"], False
    try:
        first = _outcome(lambda: func(G, **kwargs))
    finally:
        config.algos, nx.config.fallback_to_nx = before, fallback
    return want, got, first


def _fold(G, path, weight="weight", default_weight=1):
    total = 0
    for u, v in itertools.pairwise(path):
        total += default_weight if weight is None else G[u][v].get(weight, default_weight)
    return total


def _assert_a_longest_path(G, got, want, weight="weight", default_weight=1):
    assert len(set(got)) == len(got)
    assert all(G.has_edge(u, v) for u, v in itertools.pairwise(got))
    assert bool(got) == bool(want)
    length, expected = _fold(G, got, weight, default_weight), _fold(G, want, weight, default_weight)
    if isinstance(expected, float) or isinstance(length, float):
        assert length == pytest.approx(expected, rel=1e-12)
    else:
        assert length == expected


def _pick(rng, values):
    return values[int(rng.integers(len(values)))]  # a Python value, as a graph's user writes


def _weight(rng, kind):
    """An edge's data for `kind`: its weight, or none (`kind` "missing" half the time)."""
    if kind == "int":
        return {"weight": int(rng.integers(-5, 21))}
    if kind == "tied int":
        return {"weight": _pick(rng, [1, 2])}
    if kind == "float":
        return {"weight": float(rng.uniform(-2, 5))}
    if kind == "tied float":
        return {"weight": _pick(rng, [0.1, 0.2, 0.3])}
    if kind == "negative":
        if rng.random() < 0.8:
            return {"weight": int(rng.integers(-9, 0))}
        return {"weight": float(rng.uniform(-3, 1))}
    if kind == "missing" and rng.random() < 0.5:
        return {"weight": _pick(rng, [2, 3, 0.5])}
    if kind == "zero":
        return {"weight": _pick(rng, [0, 0.0, -0.0])}
    if kind == "mixed":
        return {"weight": _pick(rng, [1, 2, 1.0, 2.0])}
    return {}


def _dag(rng, n, p, kind, labels=False, isolated=0):
    """A random DAG on `n` nodes, added and ranked in two random orders, and `isolated` more."""
    rank = rng.permutation(n).tolist()
    G = nx.DiGraph()
    G.add_nodes_from(rng.permutation(n).tolist())
    G.add_nodes_from(range(n, n + isolated))
    for a in range(n):
        for b in range(a + 1, n):
            if rng.random() < p:
                G.add_edge(rank[a], rank[b], **_weight(rng, kind))
    if labels:
        G = nx.relabel_nodes(G, {v: f"v{v}" for v in G})
    return G


KINDS = ["int", "tied int", "float", "tied float", "negative", "missing", "zero", "mixed", "none"]


def _graphs():
    rng = np.random.default_rng(69)
    graphs = {}
    for i in range(264):
        kind = KINDS[i % len(KINDS)]
        n = _pick(rng, [2, 3, 5, 8, 13, 21, 40, 90])
        p = _pick(rng, [0.05, 0.15, 0.35, 0.8])
        graphs[f"random {i} {kind}"] = _dag(rng, n, p, kind, labels=i % 5 == 0, isolated=i % 3)
    for i, kind in enumerate(KINDS * 3):
        G = nx.DiGraph()
        width, depth = _pick(rng, [1, 2, 5]), _pick(rng, [10, 60])
        for k in range(depth - 1):
            for j in range(width):
                for _ in range(2):
                    G.add_edge((k, j), (k + 1, int(rng.integers(width))), **_weight(rng, kind))
        graphs[f"layered {i} {kind}"] = G
    for n in [1, 2, 10, 600]:
        graphs[f"path {n}"] = nx.path_graph(n, create_using=nx.DiGraph)
    graphs["empty"] = nx.DiGraph()
    graphs["isolated nodes"] = nx.empty_graph(4, create_using=nx.DiGraph)
    graphs["string node"] = nx.DiGraph()
    graphs["string node"].add_node("a")
    for i in range(10):
        graphs[f"tree {i}"] = nx.bfs_tree(nx.random_labeled_tree(30, seed=i), 0)
    return graphs


GRAPHS = _graphs()


def test_there_are_enough_graphs():
    assert len(GRAPHS) >= 300


def _kwargs(key):
    if key.endswith("none"):
        return [{"weight": None}, {"weight": None, "default_weight": 3}]
    if key.endswith("missing"):
        return [{}, {"default_weight": 1.0}, {"weight": "absent"}]
    return [{}]


CASES = [(key, i) for key in GRAPHS for i in range(len(_kwargs(key)))]


@pytest.mark.parametrize(("key", "i"), CASES)
def test_a_longest_path(key, i):
    G, kwargs = GRAPHS[key], _kwargs(key)[i]
    want = nx.dag_longest_path(G, backend="networkx", **kwargs)
    got = nx.dag_longest_path(G, backend="graphblas", **kwargs)
    _assert_a_longest_path(
        G, got, want, kwargs.get("weight", "weight"), kwargs.get("default_weight", 1)
    )


def _mixed(G, kwargs):
    """Whether the weights NetworkX adds are ints on some edges and floats on others."""
    weight, default = kwargs.get("weight", "weight"), kwargs.get("default_weight", 1)
    if weight is None:
        return False
    return len({isinstance(d.get(weight, default), float) for *_, d in G.edges(data=True)}) == 2


@pytest.mark.parametrize(("key", "i"), CASES)
def test_the_length_as_networkx(key, i):
    G, kwargs = GRAPHS[key], _kwargs(key)[i]
    want = nx.dag_longest_path_length(G, backend="networkx", **kwargs)
    got = nx.dag_longest_path_length(G, backend="graphblas", **kwargs)
    if isinstance(want, float) and isinstance(got, float):
        assert got == pytest.approx(want, rel=1e-12)
    elif _mixed(G, kwargs):
        # NetworkX's int or float follows its path, which may cross a float (a float default
        # counts) where an equal path here does not, or the reverse: the same number, of the
        # type of the path found here.
        assert got == want
        path = nx.dag_longest_path(G, backend="graphblas", **kwargs)
        weight, default = kwargs.get("weight", "weight"), kwargs.get("default_weight", 1)
        assert type(got) is type(_fold(G, path, weight, default))
    else:
        assert (type(got), got) == (type(want), want)


def test_the_length_s_type_follows_the_path():
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 1), (1, 3, 1), (0, 2, 1.0), (2, 3, 1)])
    for name in NAMES:
        want, got, first = _three_ways(name, G)
        assert want[0] == got[0] == first[0] == "answer"
    path = nx.dag_longest_path(G, backend="graphblas")
    length = nx.dag_longest_path_length(G, backend="graphblas")
    assert (type(length), length) == (type(_fold(G, path)), 2)
    assert nx.dag_longest_path_length(G, backend="networkx") == 2
    # One longest path, of ints, in a graph of floats too: NetworkX's int.
    G.add_edge(0, 3, weight=0.5)
    G[0][2]["weight"] = 0.5
    for name in NAMES:
        want, got, first = _three_ways(name, G)
        assert (type(got[1]), got[1]) == (type(want[1]), want[1])
        assert first == want


def _orders(G, rng):
    yield list(nx.topological_sort(G, backend="networkx"))
    generations = [list(g) for g in nx.topological_generations(G, backend="networkx")]
    for g in generations:
        rng.shuffle(g)
    yield [v for g in generations for v in g]
    yield tuple(reversed(list(nx.topological_sort(G.reverse(), backend="networkx"))))


@pytest.mark.parametrize("key", [key for key in GRAPHS if len(GRAPHS[key])])
def test_a_topological_order_gives_networkx_s_path(key):
    G = GRAPHS[key]
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    for kwargs in _kwargs(key):
        for order in _orders(G, rng):
            want = nx.dag_longest_path(G, topo_order=order, backend="networkx", **kwargs)
            got = nx.dag_longest_path(G, topo_order=order, backend="graphblas", **kwargs)
            assert got == want


def test_networkx_s_example_of_a_topological_order():
    G = nx.DiGraph([(0, 1), (0, 2)])
    assert nx.dag_longest_path(G, topo_order=[0, 1, 2], backend="graphblas") == [0, 1]
    assert nx.dag_longest_path(G, topo_order=[0, 2, 1], backend="graphblas") == [0, 2]


def test_networkx_s_weighted_example():
    G = nx.DiGraph([(0, 1, {"cost": 1}), (1, 2, {"cost": 1}), (0, 2, {"cost": 42})])
    assert nx.dag_longest_path(G, backend="graphblas") == [0, 1, 2]
    assert nx.dag_longest_path(G, weight="cost", backend="graphblas") == [0, 2]
    assert nx.dag_longest_path_length(G, weight="cost", backend="graphblas") == 42


def _cycle():
    return nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3)])


def _with_weights(*weights):
    G = nx.DiGraph()
    G.add_weighted_edges_from((i, i + 1, w) for i, w in enumerate(weights))
    return G


# Each graph and arguments, and whether graphblas answers (True) or leaves it to NetworkX.
ERRORS_AND_DECLINES = {
    "a cycle": (_cycle, {}, True),
    "a self-loop": (lambda: nx.DiGraph([(0, 1), (1, 1)]), {}, True),
    "a cycle and NaN": (lambda: nx.DiGraph([(0, 1, {"weight": float("nan")}), (1, 0)]), {}, True),
    "NaN": (lambda: _with_weights(float("nan"), 1.0), {}, False),
    "NaN later": (lambda: _with_weights(1.0, float("nan"), 5.0), {}, False),
    "inf": (lambda: _with_weights(float("inf"), 1.0), {}, False),
    "-inf": (lambda: _with_weights(1.0, float("-inf")), {}, False),
    "a float of 2**53": (lambda: _with_weights(2.0**53, 1.0), {}, False),
    "an int past int64": (lambda: _with_weights(2**64, 1), {}, False),
    "complex": (lambda: _with_weights(1j, 1), {}, False),
    "weight None, a NaN default": (_cycle, {"weight": None, "default_weight": float("nan")}, False),
    "weight None, a Fraction default": (
        lambda: _with_weights(1, 2),
        {"weight": None, "default_weight": Fraction(1, 3)},
        False,
    ),
    "a default of 3": (
        lambda: nx.DiGraph([(0, 1, {"weight": 2}), (1, 2)]),
        {"default_weight": 3},
        False,
    ),
    "a multigraph": (lambda: nx.MultiDiGraph([(0, 1), (0, 1), (1, 2)]), {}, False),
    "bool weights": (lambda: _with_weights(True, True, False), {}, True),
    "weight None, a negative default": (
        lambda: _with_weights(1, 2),
        {"weight": None, "default_weight": -1},
        True,
    ),
    "weight None, a zero default": (
        lambda: _with_weights(1, 2),
        {"weight": None, "default_weight": 0},
        True,
    ),
    "weight None, a float default": (
        lambda: _with_weights(1, 2),
        {"weight": None, "default_weight": 2.5},
        True,
    ),
}


@pytest.mark.parametrize("case", sorted(ERRORS_AND_DECLINES))
@pytest.mark.parametrize("name", NAMES)
def test_errors_and_declines_as_networkx(name, case):
    make, kwargs, served = ERRORS_AND_DECLINES[case]
    want, got, first = _three_ways(name, make(), **kwargs)
    assert first == want
    if served:
        assert got == want
    else:
        assert got[0] is NotImplementedError


@pytest.mark.parametrize("name", NAMES)
def test_an_undirected_graph_raises(name):
    want, got, first = _three_ways(name, nx.Graph([(0, 1)]))
    assert want[0] is nx.NetworkXNotImplemented
    assert got == first == want
    with pytest.raises(nx.NetworkXNotImplemented):
        getattr(nxapi, name)(ga.Graph.from_networkx(nx.Graph([(0, 1)])))


@pytest.mark.parametrize("name", NAMES)
def test_an_int_sum_that_could_pass_int64_raises_overflow_error(name):
    G = _with_weights(2**61, 2**61, 2**61)
    with pytest.raises(OverflowError, match="2\\*\\*63"):
        getattr(nx, name)(G, backend="graphblas")
    G = _with_weights(1, 2)
    with pytest.raises(OverflowError, match="2\\*\\*63"):
        getattr(nx, name)(G, weight=None, default_weight=2**61, backend="graphblas")
    # A cycle is told first, as NetworkX's topological sort tells it whatever the weights.
    G = _with_weights(2**61, 2**61, 2**61)
    G.add_edge(3, 0, weight=1)
    with pytest.raises(nx.NetworkXUnfeasible):
        getattr(nx, name)(G, backend="graphblas")


TOPO_ORDERS = {
    "not topological": [3, 2, 1, 0],
    "a closed subset": [0, 1],
    "an open subset": [1, 3],
    "an absent node": [0, 1, 2, 3, 9],
    "a node twice": [0, 1, 1, 2, 3],
    "a node twice, for a source": [1, 1, 2, 3],  # every edge forward, but 0 is never read
    "empty": [],
    "an unhashable node": [0, [1], 2, 3],
    "a set": {0, 1, 2, 3},
}


@pytest.mark.parametrize("case", sorted(TOPO_ORDERS))
def test_a_topo_order_as_networkx(case):
    G = nx.DiGraph([(0, 1), (0, 2), (1, 3), (2, 3)])
    order = TOPO_ORDERS[case]
    want, _got, first = _three_ways("dag_longest_path", G, topo_order=order)
    assert first == want


def test_a_topo_order_on_a_cycle_is_networkx_s():
    want, got, first = _three_ways("dag_longest_path", _cycle(), topo_order=[0, 1, 2, 3])
    assert want[0] is KeyError
    assert got[0] is NotImplementedError
    assert first == want


def test_a_one_pass_topo_order_is_left_to_networkx():
    G = nx.DiGraph([(0, 1), (0, 2), (1, 3), (2, 3)])
    reason = Dispatcher.can_run("dag_longest_path", (G,), {"topo_order": iter([0, 2, 1, 3])})
    assert "iterator" in reason
    want = nx.dag_longest_path(G, topo_order=iter([0, 2, 1, 3]), backend="networkx")
    config = nx.config.backend_priority
    before = list(config.algos)
    config.algos = ["graphblas"]
    try:
        assert nx.dag_longest_path(G, topo_order=(v for v in [0, 2, 1, 3])) == want
    finally:
        config.algos = before
    assert "iterable" in Dispatcher.can_run("dag_longest_path", (G,), {"topo_order": 5})


def test_a_topo_order_on_a_graph_built_here_is_left_to_networkx():
    H = ga.DiGraph.from_networkx(nx.DiGraph([(0, 1), (0, 2)]))
    with pytest.raises(NotImplementedError, match="order of predecessors"):
        nxapi.dag_longest_path(H, topo_order=[0, 1, 2])
    assert nxapi.dag_longest_path(H) in ([0, 1], [0, 2])


def test_an_empty_graph_reads_no_topo_order():
    assert nx.dag_longest_path(nx.DiGraph(), topo_order=[5], backend="graphblas") == []
    assert nx.dag_longest_path_length(nx.DiGraph(), backend="graphblas") == 0


@pytest.mark.parametrize("weight", ["weight", None, "absent"])
def test_a_graph_built_here(weight):
    G = _dag(np.random.default_rng(3), 40, 0.2, "float")
    H = ga.DiGraph.from_networkx(G, weight="weight")
    got = nxapi.dag_longest_path(H, weight=weight)
    want = nx.dag_longest_path(G, weight=weight, backend="networkx")
    _assert_a_longest_path(G, got, want, weight)
    length = nxapi.dag_longest_path_length(H, weight=weight)
    assert length == pytest.approx(nx.dag_longest_path_length(G, weight=weight), rel=1e-12)


@pytest.mark.parametrize("few", [0, 3, 10**9])
@pytest.mark.parametrize("seed", range(8))
def test_python_and_numpy_generations_agree(monkeypatch, few, seed):
    """Small generations run in Python and large ones in NumPy; any split gives the same."""
    monkeypatch.setattr(dag_kernel, "_FEW_EDGES", few)
    rng = np.random.default_rng(seed)
    G = _dag(rng, 120, _pick(rng, [0.03, 0.1, 0.3]), _pick(rng, ["int", "float", "tied int"]))
    want = nx.dag_longest_path(G, backend="networkx")
    _assert_a_longest_path(G, nx.dag_longest_path(G, backend="graphblas"), want)
    length = nx.dag_longest_path_length(G, backend="graphblas")
    assert length == pytest.approx(nx.dag_longest_path_length(G, backend="networkx"), rel=1e-12)


def test_a_wide_generation_after_narrow_ones_goes_back_to_numpy(monkeypatch):
    monkeypatch.setattr(dag_kernel, "_FEW_EDGES", 4)
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 2), (1, 2, 3)])
    G.add_weighted_edges_from((2, 10 + i, i) for i in range(30))
    G.add_weighted_edges_from((10 + i, 100, 30 - i) for i in range(30))
    G.add_weighted_edges_from([(100, 101, -1), (101, 102, 4)])
    # The 30 paths through the wide generation tie, each 30 long.
    _assert_a_longest_path(
        G, nx.dag_longest_path(G, backend="graphblas"), [0, 1, 2, 10, 100, 101, 102]
    )
    assert nx.dag_longest_path_length(G, backend="graphblas") == 38


def test_the_lengths_are_networkx_s_to_the_bit():
    """Each length is one sum NetworkX also makes, so the float is the same float."""
    rng = np.random.default_rng(5)
    for _ in range(20):
        G = _dag(rng, 60, 0.2, "float")
        want = nx.dag_longest_path_length(G, backend="networkx")
        assert nx.dag_longest_path_length(G, backend="graphblas").hex() == want.hex()
