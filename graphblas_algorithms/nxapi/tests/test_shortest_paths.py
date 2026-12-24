"""Negative cycles and unreachable nodes in the floyd_warshall and bellman_ford names."""

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix

from graphblas_algorithms import DiGraph, Graph, nxapi
from graphblas_algorithms.nxapi.exception import NetworkXUnbounded

FLOYD = [
    "floyd_warshall",
    "floyd_warshall_predecessor_and_distance",
    "floyd_warshall_tree",
    "floyd_warshall_numpy",
]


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
    return {(u, v): d for u, row in result.items() for v, d in row.items()}


@pytest.mark.parametrize("name", FLOYD)
@pytest.mark.parametrize("case", sorted(bounded()))
def test_bounded_graphs_are_answered_as_networkx_does(name, case):
    """Answered, with NetworkX's distances.

    A guard that refused, or one that returned the unrelaxed weights, would not raise either.
    """
    G = bounded()[case]
    if not hasattr(nx, name):
        pytest.skip(f"NetworkX {nx.__version__} has no {name}")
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
    got = nxapi.floyd_warshall(convert(G))
    assert got == nx.floyd_warshall(G)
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
    assert got == want


def test_a_self_loop_is_its_own_predecessor_in_a_digraph():
    G = nx.DiGraph([(0, 0), (0, 1), (1, 1), (5, 5)])
    want = nx.floyd_warshall_predecessor_and_distance(G)[0]
    got = nxapi.floyd_warshall_predecessor_and_distance(convert(G))[0]
    assert got == want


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
        return {k: (v, type(v)) for k, v in result.items()}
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


def test_a_negative_cycle_in_a_large_graph_is_found_early():
    """In as many steps as the cycle has edges; a step for every node would take minutes."""
    n = 1000
    G = nx.gnm_random_graph(n, 20 * n, seed=1, directed=True)
    nx.set_edge_attributes(G, 1.0, "weight")
    G.add_weighted_edges_from([(0, 1, -2.0), (1, 0, 1.0)])
    for name in FLOYD:
        with pytest.raises(NetworkXUnbounded, match="Negative cycle detected"):
            getattr(nxapi, name)(convert(G))


def zero_length_cycles():
    """Graphs where a step may add nothing, so distances alone do not order the nodes."""
    return {
        "directed": nx.DiGraph(
            [
                (0, 1, {"weight": 1}),
                (1, 2, {"weight": 0}),
                (2, 1, {"weight": 0}),
                (2, 3, {"weight": 1}),
            ]
        ),
        "undirected, all zero": nx.Graph(
            [(0, 1, {"weight": 0}), (1, 2, {"weight": 0}), (2, 0, {"weight": 0})]
        ),
        "a negative edge": nx.DiGraph(
            [
                (0, 1, {"weight": 2}),
                (1, 2, {"weight": -2}),
                (2, 1, {"weight": 2}),
                (2, 3, {"weight": 0}),
            ]
        ),
        # 1 + 1e-20 is 1.0
        "rounded away": nx.Graph(
            [(0, 1, {"weight": 1.0}), (1, 2, {"weight": 1e-20}), (2, 3, {"weight": 1e-20})]
        ),
    }


def check_paths(G, pred, dist, want, weight="weight"):
    """Every path ends at its source, so `reconstruct_path` terminates, and has its distance."""
    for u in G:
        for v in G:
            assert dist[u][v] == want[u][v]
            if u == v or want[u][v] == float("inf"):
                continue
            path = [v]
            while path[-1] != u:
                path.append(pred[u][path[-1]])
                assert len(path) <= len(G)
            assert nx.path_weight(G, path[::-1], weight) == want[u][v]


@pytest.mark.parametrize("case", sorted(zero_length_cycles()))
def test_predecessors_make_no_cycle(case):
    G = zero_length_cycles()[case]
    check_paths(G, *nxapi.floyd_warshall_predecessor_and_distance(convert(G)), nx.floyd_warshall(G))


@pytest.mark.skipif(not hasattr(nx, "floyd_warshall_tree"), reason="NetworkX before 3.7")
@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
def test_floyd_warshall_tree(cls):
    """Ints, some negative; self-loops, lone nodes, pairs without a path, and no nodes at all."""
    rng = np.random.default_rng(0)
    raised = 0
    for n in [0, 1, *[7] * 60]:
        labels = rng.permutation(list("abcdefg"[:n])).tolist()
        G = nx.empty_graph(labels, create_using=cls)
        least = rng.choice([-1, 0, 1])
        for i, j in rng.integers(0, max(n, 1), (n, 2)).tolist():
            G.add_edge(labels[i], labels[j], cost=int(rng.integers(least, 5)))
        try:
            theirs, want = nx.floyd_warshall_tree(G, "cost")
        except nx.NetworkXUnbounded:
            raised += 1
            with pytest.raises(nx.NetworkXUnbounded, match="Negative cycle detected"):
                nx.floyd_warshall_tree(G, "cost", backend="graphblas")
            continue
        pred, dist = nx.floyd_warshall_tree(G, "cost", backend="graphblas")
        check_paths(G, pred, dist, want, "cost")
        assert {u: set(row) for u, row in pred.items()} == {u: set(theirs[u]) for u in theirs}
        assert all(set(row) == set(G) for row in dist.values())
        assert all(type(d) is type(want[u][v]) for u in G for v, d in dist[u].items())
    assert 0 < raised < 30
