"""The shared breadth-first walk against one written out in Python."""

import networkx as nx
import numpy as np
import pytest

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
    for walk in [_bfs.walk, ga.edge_bfs]:
        with pytest.raises(ValueError, match="got 'reverse'"):
            walk(G, [0], direction="reverse")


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
