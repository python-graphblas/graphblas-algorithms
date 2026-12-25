"""Every simple path between two nodes, found a node at a time."""

from itertools import islice

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms import simple_paths

from .test_weighted_paths import WEIGHTS, random_graphs


def as_list(paths):
    return sorted(map(list, paths), key=repr)


@pytest.fixture(params=["in Python", "changes soon"])
def patience(request, monkeypatch):
    """Whether a search changes to GraphBLAS, as a long one in a large graph does."""
    if request.param == "changes soon":
        monkeypatch.setattr(simple_paths, "_FIRST_STEPS", 3)


@pytest.mark.parametrize("cutoff", [None, np.nan, -np.inf, -1, -0.5, 0, 1, 2.5, 3])
def test_simple_paths(cutoff, patience):
    for seed in range(12):
        G, H = random_graphs(seed, WEIGHTS["zeros"])
        nodes = list(G)
        for source in nodes[:3]:
            for target in [*nodes, nodes[:3], [], [nodes[-1], "absent"], ["absent"]]:
                want = as_list(nx.all_simple_paths(G, source, target, cutoff))
                assert as_list(nx.all_simple_paths(H, source, target, cutoff)) == want


@pytest.mark.parametrize("cutoff", [None, -1, 0, 2, float("inf")])
def test_simple_paths_as_edges(cutoff):
    for seed in range(4):
        G, H = random_graphs(seed, WEIGHTS["zeros"])
        nodes = list(G)
        for target in [*nodes, nodes[:3]]:
            want = as_list(nx.all_simple_edge_paths(G, nodes[0], target, cutoff))
            assert as_list(nx.all_simple_edge_paths(H, nodes[0], target, cutoff)) == want


def test_simple_paths_come_one_at_a_time():
    H = ga.Graph.from_networkx(nx.complete_graph(200))
    paths = list(islice(nx.all_simple_paths(H, 0, 199), 1000))
    assert len(set(map(tuple, paths))) == 1000
    assert all(nx.is_simple_path(H, path) and path[-1] == 199 for path in paths)


@pytest.mark.parametrize("cutoff", [None, 40])
@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
def test_simple_paths_go_into_a_dead_end_once(cls, cutoff, patience):
    # s - a - t, and a clique on a, in which there are more paths than anyone can wait for
    G = nx.Graph([("s", "a"), *nx.relabel_nodes(nx.complete_graph(60), {0: "a"}).edges, ("a", "t")])
    H = (ga.DiGraph if cls is nx.DiGraph else ga.Graph).from_networkx(cls(G))
    assert list(nx.all_simple_paths(H, "s", "t", cutoff)) == [["s", "a", "t"]]


def test_simple_paths_come_soon_among_dead_ends():
    G = nx.convert_node_labels_to_integers(nx.grid_2d_graph(30, 30))
    H = ga.Graph.from_networkx(G)
    paths = list(islice(nx.all_simple_paths(H, 0, 465), 30))  # to the middle
    assert len(set(map(tuple, paths))) == 30
    assert all(nx.is_simple_path(G, path) and path[-1] == 465 for path in paths)


@pytest.mark.parametrize("cutoff", [None, 1500])
def test_simple_paths_do_not_come_back_to_every_dead_end(monkeypatch, cutoff):
    """Nodes that failed before the search learned from them opened all the others again.

    That took 100,000 steps back for each path here.
    """
    steps_back = []
    free = simple_paths._free
    monkeypatch.setattr(simple_paths, "_free", lambda *args: steps_back.append(1) or free(*args))
    H = ga.Graph.from_networkx(nx.convert_node_labels_to_integers(nx.grid_2d_graph(40, 40)))
    assert len(list(islice(nx.all_simple_paths(H, 0, 820, cutoff), 20))) == 20
    assert 0 < len(steps_back) < 20 * len(H)


def test_a_node_with_a_way_to_a_target_is_never_blocked():
    """Without a cutoff it can seem farther than it is, but `n` would mean that it has no way."""
    n = 4
    away = np.array([n + 1, n - 1, n, 0])
    # 2 -> 0 -> 1, and 0 leaves the path
    starts, cols = memoryview(np.array([0, 1, 2, 2, 2])), memoryview(np.array([2, 0]))
    assert simple_paths._free(0, [1], False, memoryview(away), False, 9, starts, cols)
    assert away.tolist() == [n - 1, n - 1, n - 1, 0]


def test_simple_paths_leave_out_what_is_too_far_away(patience):
    # Without a look back from the target, this walks every path of 12 edges in a clique
    G = nx.complete_graph(30)
    nx.add_path(G, range(29, 45))
    H = ga.Graph.from_networkx(G)
    assert not list(nx.all_simple_paths(H, 0, 44, cutoff=12))
    assert list(nx.all_simple_paths(H, 0, 44, cutoff=16)) == [[0, *range(29, 45)]]


@pytest.mark.parametrize("name", ["all_simple_paths", "all_simple_edge_paths"])
def test_simple_paths_of_absent_nodes(name):
    H = ga.Graph.from_networkx(nx.path_graph(3))
    for args in [("a", 2), (0, 7), (0, [[1]])]:
        for G in (H, nx.path_graph(3)):
            with pytest.raises(nx.NodeNotFound, match=r"node .* not in graph"):
                next(getattr(nx, name)(G, *args))


@pytest.mark.parametrize("name", ["all_simple_paths", "all_simple_edge_paths"])
def test_which_simple_paths_of_a_networkx_graph_are_left_to_networkx(name):
    for cutoff, converts in [(None, True), (4, True), (3, False), (0, False)]:
        G = nx.path_graph(3)
        with nx.config(backend_priority=["graphblas"]):
            list(getattr(nx, name)(G, 0, 2, cutoff))
        assert bool(G.__networkx_cache__.get("backends")) == converts
