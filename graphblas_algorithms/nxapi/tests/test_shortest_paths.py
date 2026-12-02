"""Negative cycles and unreachable nodes in the floyd_warshall and bellman_ford names."""

import math

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, select

from graphblas_algorithms import DiGraph, Graph, nxapi
from graphblas_algorithms.nxapi.exception import NetworkXUnbounded

FLOYD = ["floyd_warshall", "floyd_warshall_predecessor_and_distance", "floyd_warshall_numpy"]


def convert(G):
    # Every name here is dispatchable with `edge_attrs="weight"`, so this is the graph the
    # dispatcher would build.
    return (DiGraph if G.is_directed() else Graph).from_networkx(G, weight="weight")


def nx_detects_negative_cycles():
    """Whether the installed NetworkX raises for a negative cycle (3.7 and later)."""
    G = nx.DiGraph([(0, 1, {"weight": -1}), (1, 0, {"weight": -1})])
    try:
        nx.floyd_warshall_numpy(G)
    except nx.NetworkXUnbounded:
        return True
    return False


NX_DETECTS_NEGATIVE_CYCLES = nx_detects_negative_cycles()


def negative():
    """Graphs whose shortest paths are undefined, and why each one is a cycle."""
    return {
        # Around the cycle: 1 - 7 + 1 + 1 + 1 = -3.
        "directed cycle": nx.DiGraph(
            [
                (0, 1, {"weight": 1}),
                (1, 2, {"weight": -7}),
                (2, 3, {"weight": 1}),
                (3, 4, {"weight": 1}),
                (4, 0, {"weight": 1}),
            ]
        ),
        # A cycle of one node, which an off-diagonal distance matrix cannot see.
        "self-loop": nx.DiGraph([(0, 0, {"weight": -1}), (0, 1, {"weight": 1})]),
        # Undirected, so the single edge is a two-node cycle costing -2.
        "undirected edge": nx.Graph([(0, 1, {"weight": -1}), (1, 2, {"weight": 1})]),
    }


def bounded():
    """Negative weights, but no negative closed walk, so these must all succeed."""
    return {
        # Around the cycle: 1 - 4 + 1 + 1 + 1 = 0. Zero is not negative.
        "zero cycle": nx.DiGraph(
            [
                (0, 1, {"weight": 1}),
                (1, 2, {"weight": -4}),
                (2, 3, {"weight": 1}),
                (3, 4, {"weight": 1}),
                (4, 0, {"weight": 1}),
            ]
        ),
        "zero self-loop": nx.DiGraph([(0, 0, {"weight": 0}), (0, 1, {"weight": 1})]),
        "acyclic negative edge": nx.DiGraph([(0, 1, {"weight": -5}), (1, 2, {"weight": 1})]),
        "unweighted cycle": nx.DiGraph([(0, 1), (1, 2), (2, 0)]),
        "disconnected": nx.Graph([(0, 1), (2, 3)]),
        "single node": nx.empty_graph(1),
    }


@pytest.mark.parametrize("name", FLOYD)
@pytest.mark.parametrize("case", sorted(negative()))
def test_negative_cycle_raises(name, case):
    """We raise on every NetworkX; NetworkX itself does from 3.7 on."""
    G = negative()[case]
    if NX_DETECTS_NEGATIVE_CYCLES:
        with pytest.raises(nx.NetworkXUnbounded, match="Negative cycle detected"):
            getattr(nx, name)(G)
    with pytest.raises(NetworkXUnbounded, match="Negative cycle detected"):
        getattr(nxapi, name)(convert(G))


def distances(result):
    """The distances one of the FLOYD names returned, as `{pair: value}`.

    Predecessors are left out: two equally short paths are a tie either side may break.
    """
    if isinstance(result, tuple):
        result = result[1]
    if isinstance(result, np.ndarray):
        return {(i, j): v for i, row in enumerate(result.tolist()) for j, v in enumerate(row)}
    return {(u, v): d for u, row in dict(result).items() for v, d in dict(row).items()}


@pytest.mark.parametrize("name", FLOYD)
@pytest.mark.parametrize("case", sorted(bounded()))
def test_bounded_graphs_are_answered_as_networkx_does(name, case):
    """Answered, with NetworkX's distances.

    A guard that refused, or one that returned the unrelaxed weights, would not raise either.
    """
    G = bounded()[case]
    want = getattr(nx, name)(G)
    got = getattr(nxapi, name)(convert(G))
    assert distances(got) == pytest.approx(distances(want))


@pytest.mark.parametrize("case", ["disconnected", "single node", "path", "isolated node"])
def test_floyd_warshall_has_every_pair(case):
    """NetworkX's result reads `inf` for an unreachable pair."""
    G = {
        "disconnected": nx.Graph([(0, 1), (2, 3)]),
        "single node": nx.empty_graph(1),
        "path": nx.path_graph(3),
        "isolated node": nx.Graph([(0, 1)]),
    }[case]
    if case == "isolated node":
        G.add_node(9)
    want = {k: dict(v) for k, v in nx.floyd_warshall(G).items()}
    got = {k: dict(v) for k, v in nxapi.floyd_warshall(convert(G)).items()}
    assert got == want
    for row in got.values():
        assert set(row) == set(G)


@pytest.mark.parametrize("name", ["floyd_warshall", "floyd_warshall_predecessor_and_distance"])
def test_an_edgeless_graph_has_integer_distances(name):
    """NetworkX writes an integer zero on the diagonal."""
    G = nx.empty_graph(2)
    want = distances(getattr(nx, name)(G))
    got = distances(getattr(nxapi, name)(convert(G)))
    assert {k: (v, type(v)) for k, v in got.items()} == {k: (v, type(v)) for k, v in want.items()}


def undirected_shapes():
    return {
        "path": nx.path_graph(6),
        "cycle": nx.cycle_graph(5),
        "star": nx.star_graph(3),
        "tree": nx.balanced_tree(2, 3),
        "bridge": nx.Graph([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (2, 10), (10, 11)]),
        "weighted": nx.Graph(
            [(0, 1, {"weight": 2.0}), (1, 2, {"weight": 1.0}), (0, 2, {"weight": 5.0})]
        ),
        "disconnected": nx.Graph([(0, 1), (2, 3)]),
        "self-loops": nx.Graph([(0, 0), (0, 1), (1, 2), (5, 5)]),
    }


@pytest.mark.parametrize("case", sorted(undirected_shapes()))
def test_undirected_predecessors_match_networkx(case):
    """The node before v on the way from u is not the node before u on the way from v."""
    G = undirected_shapes()[case]
    want = nx.floyd_warshall_predecessor_and_distance(G)[0]
    got = nxapi.floyd_warshall_predecessor_and_distance(convert(G))[0]
    assert {u: dict(row) for u, row in dict(got).items()} == {
        u: dict(row) for u, row in dict(want).items()
    }


def test_a_self_loop_is_its_own_predecessor_in_a_digraph():
    G = nx.DiGraph([(0, 0), (0, 1), (1, 1), (5, 5)])
    want = nx.floyd_warshall_predecessor_and_distance(G)[0]
    got = nxapi.floyd_warshall_predecessor_and_distance(convert(G))[0]
    assert {u: dict(row) for u, row in dict(got).items()} == {
        u: dict(row) for u, row in dict(want).items()
    }


@pytest.mark.parametrize("case", sorted(undirected_shapes()))
def test_reconstruct_path_from_our_predecessors(case):
    """NetworkX's `reconstruct_path` walks our map to the same paths, and terminates."""
    G = undirected_shapes()[case]
    ours = nxapi.floyd_warshall_predecessor_and_distance(convert(G))[0]
    theirs = nx.floyd_warshall_predecessor_and_distance(G)[0]

    def walk(pred, u, v):
        # NetworkX's helper raises for an unreachable pair; compare that too.
        try:
            return nx.reconstruct_path(u, v, pred)
        except KeyError as e:
            return f"KeyError({e})"

    for u in G:
        for v in G:
            if u != v:
                assert walk(ours, u, v) == walk(theirs, u, v)


def answer(call):
    """What a call returns, scalar types included, or the exception it raises with its message."""
    try:
        result = call()
    except nx.NetworkXException as exc:
        return type(exc).__name__, str(exc)
    if isinstance(result, list):
        return result
    if hasattr(result, "items"):
        return {k: (v, type(v)) for k, v in dict(result).items()}
    return result, type(result)


def two_pieces():
    G = nx.Graph([(0, 1, {"weight": 2.0}), (2, 3, {"weight": 3.0})])
    G.add_node(9)
    return G


BELLMAN_FORD = {
    "path, unreachable": lambda G, **kw: nx.bellman_ford_path(G, 0, 3, **kw),
    "path, absent target": lambda G, **kw: nx.bellman_ford_path(G, 0, "x", **kw),
    "path, absent source": lambda G, **kw: nx.bellman_ford_path(G, "x", 0, **kw),
    "path, to itself": lambda G, **kw: nx.bellman_ford_path(G, 0, 0, **kw),
    "path, absent to itself": lambda G, **kw: nx.bellman_ford_path(G, "x", "x", **kw),
    "length, unreachable": lambda G, **kw: nx.bellman_ford_path_length(G, 0, 3, **kw),
    "length, absent target": lambda G, **kw: nx.bellman_ford_path_length(G, 0, "x", **kw),
    "length, absent source": lambda G, **kw: nx.bellman_ford_path_length(G, "x", 0, **kw),
    "length, to itself": lambda G, **kw: nx.bellman_ford_path_length(G, 0, 0, **kw),
    "length, absent to itself": lambda G, **kw: nx.bellman_ford_path_length(G, "x", "x", **kw),
    "single source, absent": lambda G, **kw: nx.single_source_bellman_ford_path_length(
        G, "x", **kw
    ),
}


@pytest.mark.parametrize("call", sorted(BELLMAN_FORD))
@pytest.mark.parametrize("weight", ["weight", None])
def test_bellman_ford_absent_and_unreachable_nodes(call, weight):
    """NetworkX's answer, exception and message: with `weight=None` the walk is breadth-first."""
    want = answer(lambda: BELLMAN_FORD[call](two_pieces(), weight=weight))
    got = answer(lambda: BELLMAN_FORD[call](two_pieces(), weight=weight, backend="graphblas"))
    assert got == want


def iso(directed, value, edges, n):
    """A backend graph stored with one value, so it takes the iso route; and NetworkX's twin."""
    rows, cols = (list(x) for x in zip(*edges, strict=True))
    if not directed:
        rows, cols = rows + cols, cols + rows
    A = Matrix.from_coo(rows, cols, value, nrows=n, ncols=n)
    assert A.ss.is_iso
    H = nx.DiGraph() if directed else nx.Graph()
    H.add_nodes_from(range(n))
    H.add_weighted_edges_from((u, v, value) for u, v in edges)
    return (DiGraph if directed else Graph)(A, weight="weight"), H


@pytest.mark.parametrize("value", [2.0, 2], ids=["float", "int"])
def test_bellman_ford_path_length_with_one_weight_is_a_number(value):
    G, H = iso(False, value, [(0, 1), (1, 2), (2, 3)], 4)
    want = nx.bellman_ford_path_length(H, 0, 3)
    got = nx.bellman_ford_path_length(G, 0, 3)
    assert (got, type(got)) == (want, type(want))


def test_bellman_ford_path_with_one_negative_weight_and_no_cycle():
    G, H = iso(True, -1.0, [(0, 1), (1, 2), (0, 3)], 4)
    for target in (2, 3):
        assert nx.bellman_ford_path(G, 0, target) == nx.bellman_ford_path(H, 0, target)
    assert answer(lambda: nx.bellman_ford_path(G, 2, 0)) == answer(
        lambda: nx.bellman_ford_path(H, 2, 0)
    )


def test_bellman_ford_path_from_away_from_negative_undirected_edges():
    """Every edge negative, but none at the source: no path, and no cycle on the way."""
    G, H = iso(False, -1.0, [(1, 2), (2, 3)], 4)
    assert answer(lambda: nx.bellman_ford_path(G, 0, 2)) == answer(
        lambda: nx.bellman_ford_path(H, 0, 2)
    )


def off_the_way():
    """Negative cycles the walk from 0 reaches, though not on its way to 1."""
    return {
        "cycle": nx.DiGraph(
            [
                (0, 1, {"weight": 1}),
                (0, 2, {"weight": 1}),
                (2, 3, {"weight": -5}),
                (3, 2, {"weight": 1}),
            ]
        ),
        # Two levels past the target, so a walk cut at the target's length never sees it.
        "self-loop": nx.DiGraph(
            [
                (0, 1, {"weight": 1}),
                (0, 2, {"weight": 5}),
                (2, 3, {"weight": 1}),
                (3, 3, {"weight": -1}),
            ]
        ),
    }


@pytest.mark.parametrize("name", ["bellman_ford_path", "bellman_ford_path_length"])
@pytest.mark.parametrize(
    ("graph", "target"),
    [
        ("directed cycle", 3),
        ("self-loop", 1),
        ("off the way: cycle", 1),
        ("off the way: self-loop", 1),
        ("directed cycle", "absent"),
        ("off the way: self-loop", "absent"),
    ],
)
def test_bellman_ford_raises_for_any_negative_cycle_the_walk_reaches(name, graph, target):
    """NetworkX raises, and so does this backend.

    Whether or not the cycle is on the way to the target, and whether or not the target exists.
    """
    graphs = negative() | {f"off the way: {k}": v for k, v in off_the_way().items()}
    G = graphs[graph]
    with pytest.raises(nx.NetworkXUnbounded):
        getattr(nx, name)(G, 0, target)
    with pytest.raises(nx.NetworkXUnbounded):
        getattr(nx, name)(G, 0, target, backend="graphblas")


EDGELESS = {
    "edgeless": lambda: nx.empty_graph(3),
    "edgeless, weighted self-loop": lambda: nx.Graph([(0, 0, {"weight": 2.0})]),
}
LENGTHS = {
    "single source": lambda G, **kw: nx.single_source_bellman_ford_path_length(G, 0, **kw),
    "all pairs": lambda G, **kw: dict(nx.all_pairs_bellman_ford_path_length(G, **kw)),
}


@pytest.mark.parametrize("graph", sorted(EDGELESS))
@pytest.mark.parametrize("name", sorted(LENGTHS))
def test_an_edgeless_graph_has_integer_lengths(graph, name):
    """With no edge between two nodes every length is NetworkX's integer 0."""

    def lengths(**kw):
        result = LENGTHS[name](EDGELESS[graph](), **kw)
        if name == "all pairs":
            result = {k: answer(lambda v=v: v) for k, v in result.items()}
        return answer(lambda: result)

    assert lengths(backend="graphblas") == lengths()


@pytest.mark.parametrize("name", ["bellman_ford_path", "bellman_ford_path_length"])
def test_bellman_ford_from_a_node_to_itself_answers_before_any_walk(name):
    """NetworkX returns `[source]` and 0 there, negative cycle or not."""
    G = negative()["directed cycle"]
    got = answer(lambda: getattr(nx, name)(G, 0, 0, backend="graphblas"))
    assert got == answer(lambda: getattr(nx, name)(G, 0, 0))


@pytest.fixture
def outer_products(monkeypatch):
    """How many nodes Floyd-Warshall's loop processed: it takes one outer product for each."""
    from graphblas_algorithms.algorithms.shortest_paths import dense

    calls = []
    real = dense.any_plus

    class Counting:
        def __call__(self, *args, **kwargs):
            calls.append(1)
            return real(*args, **kwargs)

    monkeypatch.setattr(dense, "any_plus", Counting())
    return calls


def late_cycle(n, at, directed=True):
    """A path of n nodes weighing 1, with a cycle of -1 between nodes `at` and `at + 1`."""
    G = nx.path_graph(n, create_using=nx.DiGraph if directed else nx.Graph)
    nx.set_edge_attributes(G, 1, "weight")
    if directed:
        G.add_edge(at + 1, at, weight=-2)
    else:
        G[at][at + 1]["weight"] = -1
    return G


@pytest.mark.parametrize("name", FLOYD)
@pytest.mark.parametrize(
    "graph",
    ["complete digraph of -1", "directed, late", "undirected, late"],
)
def test_floyd_warshall_stops_at_the_first_negative_cycle(name, graph, outer_products):
    """Past a negative cycle the lengths double at each node, past any bound, so the loop stops.

    The cycle is seen while its first node is processed: on the complete digraph that is the first
    node, and on the paths node 40 of 100, after the 40 nodes before it (39 on the directed path,
    whose first node no edge enters).
    """
    G, processed = {
        "complete digraph of -1": (nx.complete_graph(100, create_using=nx.DiGraph), 0),
        "directed, late": (late_cycle(100, 40), 39),
        "undirected, late": (late_cycle(100, 40, directed=False), 40),
    }[graph]
    if graph.startswith("complete"):
        nx.set_edge_attributes(G, -1, "weight")
    with pytest.raises(NetworkXUnbounded, match="Negative cycle detected"):
        getattr(nxapi, name)(convert(G))
    assert len(outer_products) == processed


@pytest.mark.parametrize("name", FLOYD)
def test_floyd_warshall_without_a_negative_cycle_processes_every_node(name, outer_products):
    """The same path with its cycle at zero: every node with an edge in and out is processed."""
    G = late_cycle(100, 40)
    G[41][40]["weight"] = -1
    want = getattr(nx, name)(G)
    got = getattr(nxapi, name)(convert(G))
    assert distances(got) == pytest.approx(distances(want))
    assert len(outer_products) == 98


# Each answers with lengths, of a graph whose edges all weigh the same, so that a backend
# graph walks breadth-first and multiplies a walk's edge count by the weight. NetworkX adds
# the weights one edge at a time, which for floats can differ in the last bits.
EQUAL_WEIGHTS = {
    "single_source_bellman_ford_path_length": lambda G, **kw: dict(
        nx.single_source_bellman_ford_path_length(G, 0, **kw)
    ),
    "bellman_ford_path_length": lambda G, **kw: {13: nx.bellman_ford_path_length(G, 0, 13, **kw)},
    "all_pairs_bellman_ford_path_length": lambda G, **kw: {
        (u, v): x
        for u, lengths in nx.all_pairs_bellman_ford_path_length(G, **kw)
        for v, x in lengths.items()
    },
    "eccentricity": lambda G, **kw: nx.eccentricity(G, weight="weight", **kw),
}


def near(value, want):
    """`want` exactly for integers, else within float64's or float32's rounding."""
    if isinstance(value, int):
        return want
    return pytest.approx(want, rel=1e-5 if isinstance(value, np.float32) else 1e-12)


@pytest.mark.parametrize("name", sorted(EQUAL_WEIGHTS))
@pytest.mark.parametrize("value", [0.1, 0.7, 1 / 3, 3, 1e-17, np.float32(0.1), np.float32(1 / 3)])
@pytest.mark.parametrize("directed", [False, True])
def test_equal_weights_give_networkx_lengths(name, value, directed):
    """The same nodes as NetworkX's; float lengths within rounding, integer ones exact."""
    # A directed cycle, so that every node reaches every other, as eccentricity asks.
    G, H = iso(directed, value, [(i, (i + 1) % 14) for i in range(13 + directed)], 14)
    want = EQUAL_WEIGHTS[name](H)
    assert EQUAL_WEIGHTS[name](G) == near(value, want)
    assert EQUAL_WEIGHTS[name](H, backend="graphblas") == near(value, want)


# No cutoff here is within rounding of a length, where NetworkX's sums and the backend's
# products could fall on either side of it.
@pytest.mark.parametrize("value", [0.1, 1 / 3, 0.0, 2, 0, np.float32(0.1)])
@pytest.mark.parametrize("cutoff", [-1, 0, 0.35, 2.55, 7.05, 101, math.inf, None])
@pytest.mark.parametrize("n", [14, 200])
def test_equal_weights_end_a_walk_at_the_cutoff(value, cutoff, n):
    """A node is reached when its length is within `cutoff`; the source always is."""
    from graphblas_algorithms import algorithms

    G, H = iso(False, value, [(i, i + 1) for i in range(n - 1)], n)
    got = algorithms.single_source_bellman_ford_path_length(G, 0, cutoff=cutoff)
    want = nx.single_source_dijkstra_path_length(H, 0, cutoff=cutoff)
    assert G.vector_to_nodemap(got) == near(value, want)


@pytest.mark.parametrize(
    ("value", "cutoff"),
    # Each cutoff is the weight times an edge count, and floor division of the cutoff by the
    # weight gives one edge fewer.
    [(0.3, 49 * 0.3), (0.7, 131 * 0.7), (0.001, 222 * 0.001), (0.1, 481 * 0.1)],
)
def test_a_length_equal_to_the_cutoff_is_kept(value, cutoff):
    """The cutoff keeps exactly the lengths within it, as the backend computes them."""
    from graphblas_algorithms import algorithms

    G, _ = iso(True, value, [(i, i + 1) for i in range(499)], 500)
    every = algorithms.single_source_bellman_ford_path_length(G, 0)
    got = algorithms.single_source_bellman_ford_path_length(G, 0, cutoff=cutoff)
    assert cutoff in every.to_coo()[1]
    assert got.isequal(select.valuele(every, cutoff).new())


@pytest.mark.parametrize("weight", [math.nan, math.inf])
@pytest.mark.parametrize("cutoff", [-1, 0, 0.5, 100, math.inf, math.nan, None])
def test_a_nan_or_inf_weight_keeps_the_source_at_zero(weight, cutoff):
    """NetworkX drops a length past `cutoff`, and NaN is past nothing."""
    from graphblas_algorithms import algorithms

    G, H = iso(False, weight, [(i, i + 1) for i in range(4)], 5)
    got = dict(
        G.vector_to_nodemap(algorithms.single_source_bellman_ford_path_length(G, 0, cutoff=cutoff))
    )
    want = nx.single_source_dijkstra_path_length(H, 0, cutoff=cutoff)
    assert got.keys() == want.keys()
    assert got[0] == want[0] == 0
    assert all(got[k] == want[k] or math.isnan(got[k]) and math.isnan(want[k]) for k in want)


@pytest.mark.parametrize("value", [math.inf, 2.0, 3])
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("cutoff", [-1, 0, 0.7, 2, None])
def test_self_loops_alone_take_no_walk_past_the_source(value, directed, cutoff):
    """No edge joins two nodes, so each length is a source's 0 whatever a self-loop weighs."""
    from graphblas_algorithms import algorithms

    H = nx.DiGraph() if directed else nx.Graph()
    H.add_nodes_from(range(3))
    H.add_weighted_edges_from([(0, 0, value), (2, 2, value)])
    # One stored value, so the iso route, which a conversion need not give: NetworkX's matrix
    # of an undirected inf self-loop holds NaN.
    A = Matrix.from_coo([0, 2], [0, 2], value, nrows=3, ncols=3)
    G = (DiGraph if directed else Graph)(A, weight="weight")
    assert G.get_property("is_iso")
    want = nx.single_source_dijkstra_path_length(H, 0, cutoff=cutoff)
    got = algorithms.single_source_bellman_ford_path_length(G, 0, cutoff=cutoff)
    assert G.vector_to_nodemap(got) == want
    D = algorithms.bellman_ford_path_lengths(G, cutoff=cutoff)
    assert [x.tolist() for x in D.to_coo()] == [[0, 1, 2], [0, 1, 2], [0, 0, 0]]
    if cutoff is not None:
        R = nx.ego_graph(H, 0, radius=cutoff, distance="weight", backend="graphblas")
        assert list(R) == list(nx.ego_graph(H, 0, radius=cutoff, distance="weight"))
