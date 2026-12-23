"""The shared breadth-first walk against one written out in Python."""

from itertools import accumulate

import networkx as nx
import numpy as np
import pytest
from graphblas import Vector

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms import _bfs

# `walk` goes on in one of four ways; each has to give the same answer.
WAYS = {
    "as chosen": {},
    "push": {"_FEW_NODES": 0, "_PULL_SHARE": 1},
    "pull": {"_FEW_NODES": 0, "_PULL_SHARE": 0},
    "python": {"_FEW_NODES": 10**9, "_FEW_EDGES": 10**9, "_SCIPY_SEARCHES": 1e-9},
    "scipy": {
        "_FEW_NODES": 10**9,
        "_FEW_EDGES": 10**9,
        "_SCIPY_SEARCHES": 10**9,
        "_SCIPY_FROM": 0,
        "_SCIPY_DEPTH": -1,
    },
}


def random_graph(seed, directed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 60))
    G = nx.empty_graph(n, create_using=nx.DiGraph if directed else nx.Graph)
    G.add_edges_from(rng.integers(0, n, (int(rng.integers(0, 2 * n)), 2)).tolist())
    return G


def expected(G, sources, target, max_level, direction):
    """Each node reached with its level and its first parent."""
    steps = {
        "out": [G.adj],
        "in": [G.pred if G.is_directed() else G.adj],
        "both": [G.adj, G.pred] if G.is_directed() else [G.adj],
    }[direction]
    level = dict.fromkeys(sources, 0)
    parent = {s: s for s in sources}
    frontier, depth = sorted(sources), 0
    while frontier and (max_level is None or depth < max_level) and target not in level:
        depth += 1
        found = []
        for i in frontier:
            for adj in steps:
                for j in adj[i]:
                    if j not in level:
                        level[j], parent[j] = depth, i
                        found.append(j)
        frontier = sorted(found)
    return level, parent


@pytest.mark.parametrize("way", sorted(WAYS))
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("direction", ["out", "in", "both"])
def test_walk(monkeypatch, way, directed, direction):
    for name, value in WAYS[way].items():
        monkeypatch.setattr(_bfs, name, value)
    sums = list(accumulate([0.1] * 60, initial=0))  # not k * 0.1, nor `sum`, which rounds less
    for seed in range(12):
        G = random_graph(seed, directed)
        H = (ga.DiGraph if directed else ga.Graph).from_networkx(G)
        H.get_property("AT")  # so that a walk along out-edges can pull
        last = len(G) - 1
        for sources in ([0], sorted({0, last})):
            for target, max_level in ((None, None), (last // 2, None), (None, 1.5), (None, 0)):
                want = expected(G, sources, target, max_level, direction)
                kwargs = {"target": target, "max_level": max_level, "direction": direction}
                level, parent = _bfs.walk(H, sources, with_parent=True, **kwargs)
                assert (level.to_dict(), parent.to_dict()) == want
                level, parent = _bfs.walk(H, sources, **kwargs)
                assert (level.to_dict(), parent) == (want[0], None)
                lengths, _ = _bfs.walk(H, sources, weight=0.1, dtype=float, **kwargs)
                assert lengths.to_dict() == {i: sums[k] for i, k in want[0].items()}


@pytest.mark.parametrize("way", sorted(WAYS))
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("direction", ["out", "in", "both"])
def test_walk_around_nodes(monkeypatch, way, directed, direction):
    for name, value in WAYS[way].items():
        monkeypatch.setattr(_bfs, name, value)
    for seed in range(12):
        G = random_graph(seed, directed)
        H = (ga.DiGraph if directed else ga.Graph).from_networkx(G)
        around = [i for i in G if i % 7 == 3]
        level = Vector(int, len(G))
        level[around] = -1
        level[0] = 0
        level, _ = _bfs.walk(H, None, direction=direction, resume=(level, None))
        G.remove_nodes_from(around)
        want, _ = expected(G, [0], None, None, direction)
        assert level.to_dict() == want | dict.fromkeys(around, -1)


def test_walk_changes_ways_and_back():
    """Long paths between dense parts, so one walk goes to Python and returns, twice."""
    G = nx.disjoint_union_all([nx.path_graph(300), nx.gnm_random_graph(900, 9000, seed=1)] * 2)
    G.add_edges_from([(299, 300), (1199, 1200), (1499, 1500)])
    level, parent = _bfs.walk(ga.Graph.from_networkx(G), [0], with_parent=True)
    assert (level.to_dict(), parent.to_dict()) == expected(G, [0], None, None, "out")


def test_hubs_on_a_long_path_do_not_keep_the_walk_from_scipy(monkeypatch):
    """GraphBLAS takes the level of each hub, and the nodes between two hubs are few."""
    calls = []
    finish = _bfs._walk_in_scipy
    monkeypatch.setattr(_bfs, "_walk_in_scipy", lambda *args: calls.append(finish(*args)))
    G = nx.path_graph(4000)
    for hub in range(400, 4000, 400):
        G.add_edges_from((hub, (hub, leaf)) for leaf in range(600))
    G = nx.convert_node_labels_to_integers(G)
    level, parent = _bfs.walk(ga.Graph.from_networkx(G), [0], with_parent=True)
    assert len(calls) == 1
    assert (level.to_dict(), parent.to_dict()) == expected(G, [0], None, None, "out")


def test_only_a_deep_walk_goes_to_scipy(monkeypatch):
    """The walk of a tree with 2000 nodes is over after 10 levels, and that of a path is not."""
    calls = []
    finish = _bfs._walk_in_scipy
    monkeypatch.setattr(_bfs, "_walk_in_scipy", lambda *args: calls.append(finish(*args)))
    monkeypatch.setattr(_bfs, "_FEW_NODES", 10**9)
    monkeypatch.setattr(_bfs, "_FEW_EDGES", 10**9)
    for G, n_calls in [(nx.full_rary_tree(2, 2000), 0), (nx.path_graph(2000), 1)]:
        level, _ = _bfs.walk(ga.Graph.from_networkx(G), [0])
        assert len(calls) == n_calls
        assert level.to_dict() == expected(G, [0], None, None, "out")[0]


@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
def test_a_direction_that_does_not_exist(cls):
    G = cls.from_coo([0, 1], [1, 2])
    for call in [
        lambda **kw: _bfs.walk(G, [0], **kw),
        lambda **kw: ga.edge_bfs(G, [0], **kw),
        lambda **kw: ga.find_cycle(G, **kw),
        lambda **kw: list(ga.bfs_edges(G, 0, sort_neighbors=sorted, **kw)),
        lambda **kw: ga.bfs_tree(G, 0, **kw),
        lambda **kw: ga.ego_graph(G, 0, weighted=True, **kw),
    ]:
        with pytest.raises(ValueError, match="got 'reverse'"):
            call(direction="reverse")


@pytest.mark.parametrize("direction", ["out", "in", "both"])
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("seed", range(5))
def test_trees_and_ego_graphs_in_a_direction(seed, directed, direction):
    G = random_graph(seed, directed)
    names = np.random.default_rng(seed).permutation(len(G)).tolist()
    G = nx.relabel_nodes(G, dict(enumerate(names)))
    G.add_weighted_edges_from([(u, v, 1 + (u + v) % 3) for u, v in G.edges])
    H = (ga.DiGraph if directed else ga.Graph).from_networkx(G, weight="weight")
    if directed and direction != "out":
        G = G.reverse() if direction == "in" else G.to_undirected()
    source = names[0]
    far = nx.single_source_shortest_path_length(G, source)
    for sort_neighbors in [None, sorted]:
        kwargs = {"direction": direction, "sort_neighbors": sort_neighbors}
        edges = list(ga.bfs_edges(H, source, **kwargs))
        assert sorted([source, *(v for _, v in edges)]) == sorted(far)
        assert all(far[v] == far[u] + 1 and G.has_edge(u, v) for u, v in edges)
        assert set(ga.bfs_tree(H, source, **kwargs).edges) == set(edges)
    assert set(ga.ego_graph(H, source, 2, direction=direction)) == {v for v in far if far[v] <= 2}
    near = nx.single_source_dijkstra_path_length(G, source, cutoff=4)
    ego = ga.ego_graph(H, source, 4, direction=direction, weighted=True)
    assert set(ego) == near.keys()
    assert ego.is_directed() == directed


@pytest.mark.parametrize("weights", [(1, 9), (9, 1)])
@pytest.mark.parametrize("names", ["ab", "ba"])
def test_both_ways_take_the_lighter_of_two_weights(weights, names):
    N = nx.DiGraph()
    N.add_nodes_from(names)
    N.add_weighted_edges_from([("a", "b", weights[0]), ("b", "a", weights[1])])
    G = ga.DiGraph.from_networkx(N, weight="weight")
    assert set(ga.ego_graph(G, "a", 2, direction="both", weighted=True)) == {"a", "b"}
    # NetworkX goes by the weight that `N.to_undirected()` keeps
    expected = set(nx.ego_graph(N, "a", 2, undirected=True, distance="weight"))
    assert set(nx.ego_graph(G, "a", 2, undirected=True, distance="weight")) == expected


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("max_level", [None, 1.5, 0])
def test_walk_each_is_a_walk_from_each(directed, max_level):
    G = random_graph(5, directed)
    H = (ga.DiGraph if directed else ga.Graph).from_networkx(G)
    levels, parents = _bfs.walk_each(H, None, max_level=max_level, with_parent=True)
    for i in G:
        level, parent = _bfs.walk(H, [i], max_level=max_level, with_parent=True)
        assert levels[i, :].new().isequal(level)
        assert parents[i, :].new().isequal(parent)
