"""The names that return paths, trees or edges of a breadth-first search, against NetworkX.

A graph can have several shortest paths and breadth-first trees, and either library may pick any
of them. So these tests check that an answer is a valid one, and compare the rest exactly.
"""

from collections import Counter

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.interface import Dispatcher

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")


def random_graph(seed):
    """Directed for an odd seed. Self-loops, isolated nodes, and labels out of order."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 25))
    G = nx.DiGraph() if seed % 2 else nx.Graph()
    G.add_nodes_from(f"n{i}" for i in rng.permutation(n))
    pairs = rng.integers(0, n, (int(rng.integers(0, 2 * n + 1)), 2)).tolist()
    G.add_edges_from((f"n{i}", f"n{j}") for i, j in pairs)
    return G


@pytest.fixture(params=range(16))
def graphs(request):
    """A NetworkX graph and the same graph of this backend."""
    G = random_graph(request.param)
    return G, (ga.DiGraph if G.is_directed() else ga.Graph).from_networkx(G)


CUTOFFS = [None, 0, 1, 1.5, 2, -1, float("nan"), float("inf")]


def assert_same_but_for_ties(G, got, want):
    """`got` has a path wherever `want` does: as long, with the same ends, along edges of `G`."""
    assert got.keys() == want.keys()
    for node, path in got.items():
        assert (path[0], path[-1], len(path)) == (want[node][0], want[node][-1], len(want[node]))
        assert nx.is_path(G, path)


@pytest.mark.parametrize("cutoff", CUTOFFS)
def test_paths_from_and_to_a_node(graphs, cutoff):
    G, H = graphs
    node = list(G)[-1]
    for name in ("single_source_shortest_path", "single_target_shortest_path"):
        func = getattr(nx, name)
        assert_same_but_for_ties(G, func(H, node, cutoff), func(G, node, cutoff))
    got, want = (dict(nx.all_pairs_shortest_path(graph, cutoff)) for graph in (H, G))
    assert list(got) == list(G)
    for source, paths in got.items():
        assert_same_but_for_ties(G, paths, want[source])


def test_all_pairs_in_batches(graphs, monkeypatch):
    G, H = graphs
    want = dict(nx.all_pairs_shortest_path(H))
    module = ga.algorithms.shortest_paths.unweighted
    monkeypatch.setattr(module, "_PAIRS_PER_BATCH", 3 * len(G))
    assert dict(nx.all_pairs_shortest_path(H)) == want


@pytest.mark.parametrize("levels", [0, 2, 32])
def test_shortest_path_in_each_form(graphs, monkeypatch, levels):
    """`levels` of a search for one path from both ends, then the rest from one."""
    module = ga.algorithms.shortest_paths.unweighted
    monkeypatch.setattr(module, "_LEVELS_FROM_BOTH_ENDS", levels)
    G, H = graphs
    want = dict(nx.shortest_path(G))
    got = dict(nx.shortest_path(H))
    source = next(iter(G))
    assert_same_but_for_ties(G, got[source], want[source])
    assert_same_but_for_ties(G, nx.shortest_path(H, source), nx.shortest_path(G, source))
    to_source = nx.shortest_path(G, target=source)
    assert_same_but_for_ties(G, nx.shortest_path(H, target=source), to_source)
    for target in G:
        assert nx.has_path(H, source, target) == (target in want[source])
        if target in want[source]:
            path = nx.shortest_path(H, source, target)
            assert_same_but_for_ties(G, {target: path}, {target: want[source][target]})
        else:
            with pytest.raises(nx.NetworkXNoPath):
                nx.shortest_path(H, source, target)


def test_one_long_path():
    G = nx.path_graph(500)
    assert nx.shortest_path(ga.Graph.from_networkx(G), 3, 490) == list(range(3, 491))


def test_what_shortest_path_does_not_answer():
    G = nx.path_graph(4)
    H = ga.Graph.from_networkx(G)
    for args in ((9,), (None, 9), (9, 0), (0, 9)):
        with pytest.raises(nx.NodeNotFound) as theirs:
            nx.shortest_path(G, *args)
        with pytest.raises(nx.NodeNotFound) as ours:
            nx.shortest_path(H, *args)
        assert str(ours.value) == str(theirs.value)
    with pytest.raises(ValueError, match="method not supported"):
        nx.shortest_path(H, 0, method="other")


@pytest.mark.parametrize("cutoff", [*CUTOFFS, 0.5])
def test_predecessor(graphs, cutoff):
    G, H = graphs
    source = next(iter(G))
    pred, seen = nx.predecessor(G, source, cutoff=cutoff, return_seen=True)
    got, got_seen = nx.predecessor(H, source, cutoff=cutoff, return_seen=True)
    assert got_seen == seen
    place = {node: i for i, node in enumerate(G)}
    assert got == {node: sorted(before, key=place.get) for node, before in pred.items()}
    assert nx.predecessor(H, source, cutoff=cutoff) == got
    for target in [*G, "absent"]:
        want = (got.get(target, []), seen.get(target, -1))
        assert nx.predecessor(H, source, target, cutoff, True) == want
    assert nx.predecessor(H, source, target, cutoff) == want[0]
    assert nx.predecessor(H, source, source, cutoff) == got[source]


@pytest.mark.parametrize("sort_neighbors", [None, sorted])
@pytest.mark.parametrize("depth_limit", [None, 0, 2])
def test_bfs_tree_is_the_tree_of_bfs_edges(graphs, depth_limit, sort_neighbors):
    G, H = graphs
    source = next(iter(G))
    kwargs = {"depth_limit": depth_limit, "sort_neighbors": sort_neighbors}
    for reverse in (False, True):
        edges = list(nx.bfs_edges(H, source, reverse=reverse, **kwargs))
        T = nx.bfs_tree(H, source, reverse=reverse, **kwargs)
        assert isinstance(T, ga.DiGraph)
        assert list(T) == [source, *(child for _, child in edges)]
        assert set(T.to_networkx().edges) == set(edges)


def end_levels(G, sources):
    return {node: i for i, layer in enumerate(nx.bfs_layers(G, sources)) for node in layer}


def test_bfs_labeled_edges(graphs):
    G, H = graphs
    nodes = list(G)
    for sources in (nodes[0], [nodes[-1], nodes[0], nodes[-1]], []):
        got = list(nx.bfs_labeled_edges(H, sources))
        want = list(nx.bfs_labeled_edges(G, sources))
        level = end_levels(G, sources)

        # Which edge to a node on the next level is its tree edge is a free choice.
        def comparable(edges):
            key = tuple if G.is_directed() else frozenset
            onward = {"tree": "onward", "forward": "onward"}
            return Counter((key((u, v)), onward.get(label, label)) for u, v, label in edges)

        assert comparable(got) == comparable(want)
        tree = [(u, v) for u, v, label in got if label == "tree"]
        assert sorted(v for _, v in tree) == sorted(v for v in level if level[v])
        assert all(level[u] + 1 == level[v] for u, v in tree)
        assert [level[u] for u, _, _ in got] == sorted(level[u] for u, _, _ in got)
        # A node's tree edge is the first edge that reaches it.
        reached = {v for v in level if not level[v]}
        for u, v, label in got:
            assert u in reached
            assert (v not in reached) == (label == "tree")
            reached.add(v)


@pytest.mark.parametrize("orientation", [None, "original", "reverse", "ignore"])
def test_edge_bfs(graphs, orientation):
    G, H = graphs
    nodes = list(G)
    for source in (None, nodes[0], [nodes[-1], "absent", nodes[0]], ["absent"]):
        got = list(nx.edge_bfs(H, source, orientation))
        want = list(nx.edge_bfs(G, source, orientation))
        directed = G.is_directed()
        key = (lambda e: e[:2]) if directed else (lambda e: frozenset(e[:2]))
        assert Counter(map(key, got)) == Counter(map(key, want))
        assert all(len(edge) == 2 + (orientation is not None) for edge in got)
        # An edge is crossed from a node already reached.
        reached = set(nodes if source is None else [source] if source in G else source)
        for tail, head, *how in got:
            near, far = (head, tail) if how == ["reverse"] else (tail, head)
            assert near in reached
            reached.add(far)
        if orientation in ("original", "reverse"):
            assert {tuple(how) for *_, how in got} <= {tuple(how) for *_, how in want}


def test_edge_bfs_refuses_an_orientation_of_a_directed_graph_only():
    for cls in (nx.Graph, nx.DiGraph):
        G = cls([(0, 1)])
        H = (ga.DiGraph if G.is_directed() else ga.Graph).from_networkx(G)
        outcomes = []
        for graph in (G, H):
            try:
                outcomes.append(list(nx.edge_bfs(graph, 0, "sideways")))
            except nx.NetworkXError as e:
                outcomes.append(str(e))
        assert outcomes[0] == outcomes[1]


def test_calls_a_conversion_is_not_worth():
    """NetworkX keeps these for its own graphs, unless `backend=` asks for this one."""
    G = nx.path_graph(1000, create_using=nx.DiGraph)
    assert Dispatcher.should_run("bfs_labeled_edges", (G, 0), {}) is not True
    for name in ("bidirectional_dijkstra", "has_path", "shortest_path", "shortest_path_length"):
        assert Dispatcher.should_run(name, (G, 0, 3), {}) is not True
    # NetworkX searches much of the graph for these
    options = {"weight": "weight", "method": "bellman-ford"}
    assert Dispatcher.should_run("shortest_path", (G, 0, 3), options) is True
    assert Dispatcher.should_run("shortest_path_length", (G, 0, 3), {"weight": "weight"}) is True
    assert Dispatcher.should_run("shortest_path", (G, 0), {}) is True
    assert nx.shortest_path(G, 0, 3, backend="graphblas") == [0, 1, 2, 3]
