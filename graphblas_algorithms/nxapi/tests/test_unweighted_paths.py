"""Shortest paths by the number of edges, and their lengths, against NetworkX.

A graph can have several shortest paths, and either library may pick any of them. So these tests
check that an answer is a valid one, and compare the rest exactly.
"""

import networkx as nx
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.interface import Dispatcher
from graphblas_algorithms.tests._approx import outcome
from graphblas_algorithms.tests._graphs import SMALL_DIGRAPHS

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


@pytest.mark.parametrize("ends", [(9, 0), (0, 9)])
def test_has_path_of_absent_nodes(ends):
    theirs = outcome(nx.has_path, nx.path_graph(4), *ends)
    assert theirs[0] is nx.NodeNotFound
    assert outcome(nx.has_path, nx.path_graph(4), *ends, backend="graphblas") == theirs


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


@pytest.mark.parametrize("graph", sorted(SMALL_DIGRAPHS))
def test_has_path(graph):
    G = SMALL_DIGRAPHS[graph]()
    for s in G:
        for t in G:
            assert nx.has_path(G, s, t, backend="graphblas") == nx.has_path(G, s, t), (s, t)


@pytest.mark.parametrize("cutoff", [0, 1, 1.5, 3, None])
@pytest.mark.parametrize("graph", sorted(SMALL_DIGRAPHS))
def test_lengths_with_cutoff(graph, cutoff):
    G = SMALL_DIGRAPHS[graph]()
    for t in G:
        for func in [nx.single_target_shortest_path_length, nx.single_source_shortest_path_length]:
            got = func(G, t, cutoff=cutoff, backend="graphblas")
            assert got == func(G, t, cutoff=cutoff)
    got = nx.all_pairs_shortest_path_length(G, cutoff, backend="graphblas")
    assert dict(got) == dict(nx.all_pairs_shortest_path_length(G, cutoff))
