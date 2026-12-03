"""is_aperiodic, flow_hierarchy and kosaraju_strongly_connected_components against NetworkX.

is_aperiodic's answer and errors must be NetworkX's exactly. So must flow_hierarchy's with
integer weights or none (both sides divide the same integers); with float weights of one sign
it agrees within ``4 * m * 2**-53`` for `m` edges, the rounding of its sums. The components
from kosaraju_strongly_connected_components must be NetworkX's as a partition, in any order.
Each call is made by name with ``backend="graphblas"`` and with this backend first in
NetworkX's priority, where a decline must reach NetworkX's own answer.
"""

import math
from contextlib import contextmanager

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga

pytestmark = pytest.mark.filterwarnings(
    "ignore:Note. conversions to backend graphs",
    "ignore:invalid value encountered",
    "ignore:overflow encountered",
)


@contextmanager
def graphblas_first():
    """Put this backend first for algorithms; a decline goes to NetworkX."""
    config = nx.config
    saved = list(config.backend_priority.algos), config.fallback_to_nx
    config.backend_priority.algos = ["graphblas"]
    config.fallback_to_nx = False
    try:
        yield
    finally:
        config.backend_priority.algos, config.fallback_to_nx = saved


def call(name, G, backend=None, **kwargs):
    """The answer of one call: ("value", result) or ("error", type, message)."""
    if backend is not None:
        kwargs["backend"] = backend
    try:
        result = getattr(nx, name)(G, **kwargs)
        if name == "kosaraju_strongly_connected_components":
            assert type(result).__name__ == "generator"
            result = list(result)
            assert all(type(c) is set for c in result)
            result = sorted(map(sorted, result), key=repr)
    except Exception as e:
        return ("error", type(e), str(e))
    else:
        return ("value", result)


def approx(x):
    return pytest.approx(x, rel=1e-12)


def assert_same(got, expected, tolerance=0.0):
    if expected[0] == "value" and got[0] == "value":
        a, b = got[1], expected[1]
        if isinstance(b, float):
            assert isinstance(a, float)
            if math.isnan(b):
                assert math.isnan(a)
            elif tolerance:
                assert a == pytest.approx(b, rel=0, abs=tolerance)
            else:
                # Not `==`: NetworkX's own answer on the priority path, after a decline, has
                # differed from its direct one in the last bit (NetworkX 3.6.1, Python 3.11).
                assert a == approx(b)
        else:
            assert type(a) is type(b)
            assert a == b
    else:
        assert got == expected


def check(name, G, tolerance=0.0, **kwargs):
    """Served by this backend, with NetworkX's answer or error, both ways."""
    expected = call(name, G, "networkx", **kwargs)
    got = call(name, G, "graphblas", **kwargs)
    if got[0] == "error":
        assert got[1] is not NotImplementedError, got
    assert_same(got, expected, tolerance)
    G.__networkx_cache__.clear()
    with graphblas_first():
        assert_same(call(name, G, **kwargs), expected, tolerance)
    return expected


def left_to_networkx(name, G, reason, **kwargs):
    """Declined: the backend says why, and NetworkX's answer (or error) comes back."""
    from graphblas_algorithms.interface import Dispatcher

    expected = call(name, G, "networkx", **kwargs)
    declined = Dispatcher.can_run(name, (G,), kwargs)
    if declined is True:  # declined once converted
        with pytest.raises(NotImplementedError) as info:
            getattr(nx, name)(G, backend="graphblas", **kwargs)
        declined = str(info.value.__cause__ or info.value)
    assert reason in declined
    G.__networkx_cache__.clear()
    with graphblas_first():
        assert_same(call(name, G, **kwargs), expected)
    return expected


def float_tolerance(G):
    return 4 * max(G.number_of_edges(), 1) * 2**-53


def random_digraph(seed):
    """A random digraph, its labels and the kind of its weights.

    Shapes by seed: a random digraph (rarely strongly connected); a cycle through every node
    with chords (strongly connected, usually aperiodic); a cycle through `k` classes of nodes
    with chords only from one class to the next (strongly connected with period a multiple of
    `k`), sometimes with one chord more; a few cycles joined by one-way edges. Some graphs have
    self-loops, and the random and joined shapes may have isolated nodes. Labels by seed:
    shuffled ints, strings or tuples. Weights by seed: none, ints from 0, ints of both signs,
    positive floats, floats of both signs (declined), bools.
    """
    rng = np.random.default_rng(seed)
    shape = seed % 4
    k = int(rng.integers(2, 5))
    n = k * int(rng.integers(1, 11)) if shape == 2 else int(rng.integers(1, 41))
    order = rng.permutation(n).tolist()
    G = nx.DiGraph()
    G.add_nodes_from(order)
    if shape == 0:
        p = float(rng.choice([0.02, 0.05, 0.1, 0.2]))
        G.add_edges_from((u, v) for u in range(n) for v in range(n) if u != v and rng.random() < p)
    elif shape == 1:
        if n > 1:
            nx.add_cycle(G, order)
        for _ in range(int(rng.integers(0, n + 1))):
            G.add_edge(*map(int, rng.integers(n, size=2)))
    elif shape == 2:
        if n > 1:
            nx.add_cycle(G, order)
        place = {v: i for i, v in enumerate(order)}
        for _ in range(int(rng.integers(0, 2 * n + 1))):
            u, v = map(int, rng.integers(n, size=2))
            if (place[v] - place[u] - 1) % k == 0:
                G.add_edge(u, v)
        if rng.random() < 0.3:
            G.add_edge(*map(int, rng.integers(n, size=2)))  # may break the period, or change it
    else:
        start = 0
        while start < n:
            size = int(rng.integers(1, 6))
            if size > 1:
                nx.add_cycle(G, order[start : start + size])
            if start and rng.random() < 0.8:
                G.add_edge(order[int(rng.integers(start))], order[start])
            start += size
    if rng.random() < 0.3:
        for v in range(n):
            if rng.random() < 0.1:
                G.add_edge(v, v)
    weights = seed // 12 % 6
    for u, v in G.edges:
        if weights == 1:
            G.edges[u, v]["weight"] = int(rng.integers(0, 5))
        elif weights == 2:
            G.edges[u, v]["weight"] = int(rng.integers(-3, 6))
        elif weights == 3:
            G.edges[u, v]["weight"] = float(rng.uniform(0.1, 3.0))
        elif weights == 4:
            G.edges[u, v]["weight"] = float(rng.normal(1.0, 2.0))
        elif weights == 5:
            G.edges[u, v]["weight"] = rng.random() < 0.7
    labels = seed // 4 % 3
    if labels == 1:
        G = nx.relabel_nodes(G, {v: f"n{v}" for v in G})
    elif labels == 2:
        G = nx.relabel_nodes(G, {v: (v % 3, f"x{v}") for v in G})
    return G, weights


@pytest.mark.parametrize("seed", range(330))
def test_random_digraphs(seed):
    G, weights = random_digraph(seed)
    check("is_aperiodic", G)
    check("flow_hierarchy", G)
    check("kosaraju_strongly_connected_components", G)
    values = [w for _u, _v, w in G.edges(data="weight", default=1)]
    if weights == 4 and min(values) < 0 < max(values):
        left_to_networkx("flow_hierarchy", G, "float weights of both signs", weight="weight")
    elif sum(values) == 0 and values:
        left_to_networkx("flow_hierarchy", G, "the weights sum to 0", weight="weight")
    else:
        tolerance = float_tolerance(G) if weights in (3, 4) else 0.0
        check("flow_hierarchy", G, tolerance, weight="weight")
    if len(G):
        source = next(iter(G))
        left_to_networkx(
            "kosaraju_strongly_connected_components", G, "differs between NetworkX", source=source
        )


@pytest.mark.parametrize(
    ("edges", "expected"),
    [
        ([(1, 2), (2, 1)], False),
        ([(1, 2), (2, 3), (3, 1), (1, 4), (4, 1)], True),
        ([(1, 2), (2, 3), (3, 1), (2, 1), (1, 4), (4, 2)], True),
        ([(0, 0)], True),
        ([(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 5), (5, 0)], True),
        ([(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 0)], False),
    ],
)
def test_aperiodic_examples(edges, expected):
    assert check("is_aperiodic", nx.DiGraph(edges)) == ("value", expected)


def test_aperiodic_one_node():
    G = nx.empty_graph(1, create_using=nx.DiGraph)
    assert check("is_aperiodic", G) == ("value", False)
    G.add_edge(0, 0)
    assert check("is_aperiodic", G) == ("value", True)


def test_aperiodic_errors():
    assert check("is_aperiodic", nx.DiGraph()) == (
        "error",
        nx.NetworkXPointlessConcept,
        "Graph has no nodes.",
    )
    not_strongly = ("error", nx.NetworkXError, "Graph is not strongly connected.")
    assert check("is_aperiodic", nx.DiGraph([(0, 1), (1, 0), (1, 2)])) == not_strongly
    assert check("is_aperiodic", nx.empty_graph(2, create_using=nx.DiGraph)) == not_strongly
    G = nx.DiGraph([(0, 1), (1, 0)])
    G.add_node(2)
    assert check("is_aperiodic", G) == not_strongly
    # NetworkX 3.7 and later refuse these before dispatching; 3.6.1 hands them to the backend.
    assert check("is_aperiodic", nx.path_graph(3))[1] in (
        nx.NetworkXNotImplemented,
        nx.NetworkXError,
    )
    assert check("is_aperiodic", nx.Graph())[0] == "error"
    from graphblas_algorithms import nxapi

    with pytest.raises(nx.NetworkXError, match="is_aperiodic not defined for undirected graphs"):
        nxapi.is_aperiodic(ga.Graph.from_networkx(nx.cycle_graph(3)))


@pytest.mark.parametrize("n", [500, 3000])
def test_aperiodic_long_cycles(n):
    # Thousands of thin levels: the walk goes to the queue in Python, and the answer is the same.
    G = nx.cycle_graph(n, create_using=nx.DiGraph)
    assert check("is_aperiodic", G) == ("value", False)
    G.add_edge(n // 2, 0)  # a cycle of n // 2 + 1 beside one of n
    expected = math.gcd(n, n // 2 + 1) == 1
    assert check("is_aperiodic", G) == ("value", expected)
    G.add_edge(1, 1)
    assert check("is_aperiodic", G) == ("value", True)


def test_long_thin_walks_go_to_the_queue(monkeypatch):
    from graphblas_algorithms.algorithms import dag

    calls = []
    sequential = dag._sequential_levels

    def counted(A):
        calls.append(A.nrows)
        return sequential(A)

    monkeypatch.setattr(dag, "_sequential_levels", counted)
    H = ga.DiGraph.from_networkx(nx.cycle_graph(3000, create_using=nx.DiGraph))
    assert dag._levels(H).tolist() == list(range(3000))
    assert calls == [3000]
    calls.clear()
    G = nx.gnp_random_graph(2000, 0.005, seed=3, directed=True)
    nx.add_cycle(G, range(2000))
    H = ga.DiGraph.from_networkx(G)
    assert dict(enumerate(dag._levels(H).tolist())) == nx.single_source_shortest_path_length(G, 0)
    assert calls == []


def test_levels_by_queue_match_the_walk():
    from graphblas_algorithms.algorithms._bfs import _adjacency
    from graphblas_algorithms.algorithms.dag import _levels, _sequential_levels

    for seed in range(40):
        G = nx.gnp_random_graph(60, 0.08, seed=seed, directed=True)
        nx.add_cycle(G, range(60))
        H = ga.DiGraph.from_networkx(G)
        expected = nx.single_source_shortest_path_length(G, 0)
        levels = _levels(H)
        assert dict(enumerate(levels.tolist())) == expected
        assert (_sequential_levels(_adjacency(H)) == levels).all()


@pytest.mark.parametrize(
    "G",
    [
        nx.gnp_random_graph(800, 0.01, seed=1, directed=True),
        nx.DiGraph(nx.complete_bipartite_graph(30, 40)),
        nx.grid_2d_graph(20, 20, periodic=True, create_using=nx.DiGraph),
        nx.DiGraph(nx.grid_2d_graph(15, 15, periodic=True)),
        nx.scale_free_graph(1000, seed=2),
    ],
    ids=["gnp", "bipartite", "torus_one_way", "torus_both_ways", "scale_free"],
)
def test_larger_graphs(G):
    if G.is_multigraph():
        G = nx.DiGraph(G)
    check("is_aperiodic", G)
    check("flow_hierarchy", G)
    check("kosaraju_strongly_connected_components", G)
    if nx.is_strongly_connected(G):
        sub = G
    else:
        sub = G.subgraph(max(nx.strongly_connected_components(G), key=len)).copy()
    check("is_aperiodic", sub)


def test_flow_hierarchy_errors():
    empty = ("error", nx.NetworkXError, "flow_hierarchy not applicable to empty graphs")
    assert check("flow_hierarchy", nx.DiGraph()) == empty
    assert check("flow_hierarchy", nx.empty_graph(3, create_using=nx.DiGraph)) == empty
    # NetworkX looks for edges before it looks at the direction.
    assert check("flow_hierarchy", nx.empty_graph(3)) == empty
    assert check("flow_hierarchy", nx.path_graph(3)) == (
        "error",
        nx.NetworkXError,
        "G must be a digraph in flow_hierarchy",
    )
    assert check("flow_hierarchy", nx.Graph([(0, 0)]))[2] == "G must be a digraph in flow_hierarchy"


def test_flow_hierarchy_values():
    assert check("flow_hierarchy", nx.DiGraph([(0, 1), (1, 2)])) == ("value", approx(1.0))
    assert check("flow_hierarchy", nx.cycle_graph(4, create_using=nx.DiGraph)) == (
        "value",
        approx(0.0),
    )
    assert check("flow_hierarchy", nx.DiGraph([(0, 0), (0, 1)])) == ("value", approx(0.5))
    G = nx.DiGraph([(0, 1, {"weight": 2}), (1, 0, {"weight": 3}), (1, 2, {"weight": 5})])
    assert check("flow_hierarchy", G, weight="weight") == ("value", approx(0.5))
    assert check("flow_hierarchy", G) == ("value", approx(1 - 2 / 3))
    assert check("flow_hierarchy", G, weight="absent") == ("value", approx(1 - 2 / 3))
    G.add_edge(2, 2, other=7)
    check("flow_hierarchy", G, weight="weight")
    check("flow_hierarchy", G, weight="other")


@pytest.mark.parametrize(
    "weights",
    [
        [True, True, False, True],
        [2**62, 2**62, 2**62, 1],
        [-1, -2, -3, -4],
        [-1.5, -0.25, -3.0, -4.0],
        [0.0, 1e-300, 2.5, 1e300],
        [3, -1, 4, -1],
        [np.float64(0.5), np.float64(2), np.float64(1), np.float64(3)],
        [np.int64(5), np.int64(1), np.int64(2), np.int64(3)],
    ],
)
def test_flow_hierarchy_weights(weights):
    G = nx.DiGraph([(0, 1), (1, 0), (1, 2), (2, 3)])
    for (u, v), w in zip(G.edges, weights, strict=True):
        G.edges[u, v]["weight"] = w
    expected = call("flow_hierarchy", G, "networkx", weight="weight")
    got = call("flow_hierarchy", G, "graphblas", weight="weight")
    assert got[0] == expected[0] == "value"
    assert type(got[1]) is float  # NetworkX gives np.float64 for NumPy weights
    assert got[1] == pytest.approx(expected[1], rel=0, abs=float_tolerance(G))
    check("flow_hierarchy", G, float_tolerance(G), weight="weight")


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        ([1.0, float("nan"), 1.0, 1.0], "nan"),
        ([float("nan"), -1.0, 2.0, 1.0], "nan"),  # NaN before the signs are looked at
        ([1.0, 1.0, 1.0, float("nan")], "nan"),
        ([float("inf"), 1.0, 1.0, 1.0], "nan"),
        ([1.0, 1.0, 1.0, float("inf")], 1.0),
        ([-float("inf"), -1.0, -1.0, -1.0], "nan"),
        ([1e300, 1e300, 1e300, float("inf")], 1.0),
    ],
)
def test_flow_hierarchy_non_finite(weights, expected):
    G = nx.DiGraph([(0, 1), (1, 0), (1, 2), (2, 3)])
    for (u, v), w in zip(G.edges, weights, strict=True):
        G.edges[u, v]["weight"] = w
    status, value = check("flow_hierarchy", G, weight="weight")
    assert math.isnan(value) if expected == "nan" else value == approx(expected)


@pytest.mark.parametrize(
    ("weights", "reason"),
    [
        ([0, 0, 0, 0], "the weights sum to 0"),
        ([1, -1, 0, 0], "the weights sum to 0"),
        ([0.0, 0.0, 0.0, 0.0], "the weights sum to 0"),
        ([False, False, False, False], "the weights sum to 0"),
        ([np.float64(0)] * 4, "the weights sum to 0"),
        ([0.1, 0.2, -0.3, 1.0], "float weights of both signs"),
        ([1.5, -1.5, 2.0, 1.0], "float weights of both signs"),
        ([1e308, 1e308, 1.0, 1.0], "past half the float range"),
        ([5e307, 5e307, 1.0, 1.0], "past half the float range"),
        ([1 + 2j, 1.0, 1.0, 1.0], "Edge attribute 'weight' has complex values"),
    ],
)
def test_flow_hierarchy_left_to_networkx(weights, reason):
    G = nx.DiGraph([(0, 1), (1, 0), (1, 2), (2, 3)])
    for (u, v), w in zip(G.edges, weights, strict=True):
        G.edges[u, v]["weight"] = w
    left_to_networkx("flow_hierarchy", G, reason, weight="weight")


def test_flow_hierarchy_backend_graphs():
    from graphblas_algorithms import nxapi

    G = nx.DiGraph([(0, 1, {"weight": 2}), (1, 0, {"weight": 3}), (1, 2, {"weight": 5})])
    H = ga.DiGraph.from_networkx(G, weight="weight")
    assert nxapi.flow_hierarchy(H, weight="weight") == approx(0.5)
    assert nxapi.flow_hierarchy(H) == approx(1 - 2 / 3)  # the values are not read
    assert nxapi.flow_hierarchy(ga.DiGraph.from_networkx(G), weight="weight") == approx(1 - 2 / 3)
    nx.set_edge_attributes(G, 1j, "weight")
    with pytest.raises(NotImplementedError, match="complex values"):
        nxapi.flow_hierarchy(ga.DiGraph.from_networkx(G, weight="weight"), weight="weight")


def test_kosaraju():
    G = nx.DiGraph([(0, 1), (1, 0), (1, 2), (2, 3), (3, 2), (4, 1), (2, 5), (6, 6)])
    G.add_node(7)
    check("kosaraju_strongly_connected_components", G)
    assert check("kosaraju_strongly_connected_components", nx.DiGraph()) == ("value", [])
    for source in G:
        left_to_networkx(
            "kosaraju_strongly_connected_components", G, "differs between NetworkX", source=source
        )
    left_to_networkx(
        "kosaraju_strongly_connected_components", G, "differs between NetworkX", source=9
    )
    # NetworkX refuses an undirected graph before dispatching, when the generator is made.
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.kosaraju_strongly_connected_components(nx.path_graph(3), backend="graphblas")
    from graphblas_algorithms import nxapi

    gen = nxapi.kosaraju_strongly_connected_components(ga.DiGraph.from_networkx(G), source=0)
    with pytest.raises(NotImplementedError, match="differs between NetworkX"):
        next(gen)


def test_multigraphs_left_to_networkx():
    from graphblas_algorithms.interface import Dispatcher

    G = nx.MultiDiGraph([(0, 1), (1, 0), (0, 1), (1, 2)])
    for name in ("is_aperiodic", "flow_hierarchy", "kosaraju_strongly_connected_components"):
        assert isinstance(Dispatcher.can_run(name, (G,), {}), str)
        G.__networkx_cache__.clear()
        with graphblas_first():
            assert_same(call(name, G), call(name, G, "networkx"))
