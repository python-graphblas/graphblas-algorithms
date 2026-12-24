"""The A* names, which find a path between two nodes a node at a time."""

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms.shortest_paths import weighted

from .test_weighted_paths import WEIGHTS, length, random_graphs


@pytest.fixture(params=["in Python", "changes soon"])
def patience(request, monkeypatch):
    """Whether a search changes to SciPy, as a long one in a large graph does."""
    if request.param == "changes soon":
        monkeypatch.setattr(weighted, "_FIRST_EDGES", 3)


def exact(G, target, share):
    """A heuristic: this share of the length of a shortest path to `target`."""
    R = G.reverse() if G.is_directed() else G
    left = nx.single_source_dijkstra_path_length(R, target)

    def heuristic(u, v):
        assert u in G
        assert v == target
        return share * left.get(u, 0)

    return heuristic


@pytest.mark.parametrize("weights", sorted(WEIGHTS))
@pytest.mark.parametrize("cutoff", [None, 0, -1, 0.7, 3])
def test_astar(weights, cutoff, patience):
    for seed, share in enumerate([None, None, 0, 0, 0.5, 0.5, 0.999, 0.999]):
        G, H = random_graphs(seed, WEIGHTS[weights])
        source, *others = G
        for target in [source, *others]:
            options = {"cutoff": cutoff}
            if share is not None:
                options["heuristic"] = exact(G, target, share)
            try:
                want = nx.astar_path_length(G, source, target, **options)
            except nx.NetworkXNoPath:
                for func in (nx.astar_path, nx.astar_path_length):
                    with pytest.raises(nx.NetworkXNoPath, match=f"Node {target} not reachable"):
                        func(H, source, target, **options)
                continue
            assert nx.astar_path_length(H, source, target, **options) == pytest.approx(want)
            path = nx.astar_path(H, source, target, **options)
            assert length(G, path, start=source, end=target) == pytest.approx(want)


def test_astar_visits_few_nodes():
    side = 60
    G = nx.grid_2d_graph(side, side)
    asked = set()

    def distance(u, v):
        asked.add(u)
        return abs(u[0] - v[0]) + abs(u[1] - v[1])

    H = ga.Graph.from_networkx(G)
    path = nx.astar_path(H, (30, 30), (30, 40), distance)
    assert path == [(30, k) for k in range(30, 41)]
    assert len(asked) < 40


def test_astar_with_an_estimate_that_is_too_high():
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 1), (1, 3, 1), (0, 2, 2), (2, 3, 2)])
    H = ga.DiGraph.from_networkx(G, weight="weight")
    too_high = {0: 0, 1: 9, 2: 0, 3: 0}
    for g in (G, H):
        assert nx.astar_path(g, 0, 3, lambda u, _: too_high[u]) == [0, 2, 3]
        assert nx.astar_path_length(g, 0, 3, lambda u, _: too_high[u]) == 4
        with pytest.raises(nx.NetworkXNoPath):  # though a path of 2 is there
            nx.astar_path(g, 0, 3, lambda u, _: too_high[u], cutoff=3.5)


def test_astar_with_negative_weights():
    # The heuristic is not used, as a path through a node may come back shorter
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 4), (0, 2, 5), (2, 1, -3), (1, 3, 1)])
    H = ga.DiGraph.from_networkx(G, weight="weight")
    assert nx.astar_path(H, 0, 3, lambda u, v: 0) == [0, 2, 1, 3]
    assert nx.astar_path_length(H, 0, 3) == 3
    H = ga.Graph.from_networkx(G.to_undirected(), weight="weight")
    with pytest.raises(ValueError, match="Contradictory paths"):
        nx.astar_path(H, 0, 3, lambda u, v: 0)


def test_astar_of_absent_nodes_and_functions():
    G = nx.path_graph(3)
    H = ga.Graph.from_networkx(G)
    for func in (nx.astar_path, nx.astar_path_length):
        for args in [("a", 2), (0, "a")]:
            messages = []
            for g in (G, H):
                with pytest.raises(nx.NodeNotFound) as e:
                    func(g, *args)
                messages.append(str(e.value))
            assert messages[0] == messages[1]
        with pytest.raises(NotImplementedError):
            func(H, 0, 2, weight=lambda u, v, d: 1)


def test_astar_of_a_networkx_graph_is_left_to_networkx():
    G = nx.path_graph(3)
    with nx.config(backend_priority=["graphblas"]):
        assert nx.astar_path(G, 0, 2) == [0, 1, 2]
        assert nx.astar_path_length(G, 0, 2) == 2
    assert not G.__networkx_cache__.get("backends")
    # An explicit call converts it; the heuristic reads the caller's own graph
    nx.set_node_attributes(G, {0: 2.0, 1: 1.0, 2: 0.0}, "left")
    left = nx.get_node_attributes(G, "left")
    assert nx.astar_path(G, 0, 2, lambda u, _: left[u], backend="graphblas") == [0, 1, 2]


@pytest.mark.parametrize("dtype", [bool, np.int8, np.uint64, np.float32])
def test_lengths_are_python_numbers(dtype):
    A = ga.Graph.from_networkx(nx.path_graph(4))._A.dup(dtype)
    H = ga.Graph(A, weight="weight")
    found = nx.astar_path_length(H, 0, 3, lambda u, v: v - u)
    assert found == 3
    assert type(found) is (float if dtype is np.float32 else int)
