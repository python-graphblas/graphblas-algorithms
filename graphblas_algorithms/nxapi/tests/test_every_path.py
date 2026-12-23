"""Every shortest path, and all the predecessors on them, which have one right answer."""

import networkx as nx
import pytest

import graphblas_algorithms as ga

from .test_weighted_paths import WEIGHTS, random_graphs


def as_sets(paths):
    """NetworkX repeats a path where edges of weight 0 lead back to the source."""
    return {node: set(map(tuple, some)) for node, some in paths.items()}


@pytest.mark.parametrize("weights", [None, *sorted(WEIGHTS)])
@pytest.mark.parametrize("method", ["dijkstra", "bellman-ford", "unweighted"])
def test_every_path(weights, method):
    options = {"weight": None if weights is None else "weight", "method": method}
    for seed in range(10):
        G, H = random_graphs(seed, WEIGHTS[weights or "zeros"])
        every = dict(nx.all_pairs_all_shortest_paths(H, **options))
        assert every.keys() == set(G)
        for source, paths in nx.all_pairs_all_shortest_paths(G, **options):
            want = as_sets(paths)
            assert as_sets(every[source]) == want
            assert all(len(some) == len(set(map(tuple, some))) for some in every[source].values())
            got = dict(nx.single_source_all_shortest_paths(H, source, **options))
            assert as_sets(got) == want
        source = next(iter(G))
        for target in G:
            if target in every[source]:
                got = list(nx.all_shortest_paths(H, source, target, **options))
                assert sorted(got) == sorted(every[source][target])
            else:
                with pytest.raises(nx.NetworkXNoPath, match=f"Target {target} cannot be reached"):
                    list(nx.all_shortest_paths(H, source, target, **options))


@pytest.mark.parametrize("weights", sorted(WEIGHTS))
@pytest.mark.parametrize("cutoff", [None, -1, 0, 0.3, 2])
def test_predecessors(weights, cutoff):
    for seed in range(10):
        G, H = random_graphs(seed, WEIGHTS[weights])
        for source in G:
            want = nx.dijkstra_predecessor_and_distance(G, source, cutoff)
            got = nx.dijkstra_predecessor_and_distance(H, source, cutoff)
            assert as_sets_of_nodes(got[0]) == as_sets_of_nodes(want[0])
            assert got[1] == pytest.approx(want[1])
            if cutoff is None and len(G) > 1:
                want = nx.bellman_ford_predecessor_and_distance(G, source)
                got = nx.bellman_ford_predecessor_and_distance(H, source)
                assert as_sets_of_nodes(got[0]) == as_sets_of_nodes(want[0])
                assert got[1] == pytest.approx(want[1])


def as_sets_of_nodes(preds):
    return {node: set(before) for node, before in preds.items()}


def test_a_self_loop_is_on_a_shortest_path_if_it_weighs_nothing():
    for weight, want in ((0.1, []), (0.0, [0])):
        G = nx.Graph()
        G.add_edge(0, 0, weight=weight)
        G.add_edge(1, 1, weight=0.7)
        H = ga.Graph.from_networkx(G, weight="weight")
        for name in ("dijkstra", "bellman_ford"):
            func = getattr(nx, f"{name}_predecessor_and_distance")
            assert func(G, 0) == func(H, 0) == ({0: want}, {0: 0})


def test_bidirectional_shortest_path():
    for seed in range(20):
        G, H = random_graphs(seed, [1.5])
        lengths = dict(nx.all_pairs_shortest_path_length(G))
        for source in G:
            for target in G:
                if target not in lengths[source]:
                    with pytest.raises(nx.NetworkXNoPath, match=f"between {source} and {target}"):
                        nx.bidirectional_shortest_path(H, source, target)
                    continue
                path = nx.bidirectional_shortest_path(H, source, target)
                assert (path[0], path[-1]) == (source, target)
                assert nx.is_path(G, path)
                assert len(path) - 1 == lengths[source][target]


def test_errors():
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 1), (1, 2, -3), (2, 0, 1), (3, 4, 1), (5, 5, -1)])
    H = ga.DiGraph.from_networkx(G, weight="weight")
    by_weight = {"weight": "weight"}
    calls = [
        # Raised by the call, before anything is read
        lambda G: nx.all_shortest_paths(G, 9, 0),
        lambda G: nx.all_shortest_paths(G, 9, 0, **by_weight),
        lambda G: nx.all_shortest_paths(G, 0, 1, **by_weight),
        lambda G: nx.all_shortest_paths(G, 3, 4, method="bellman-ford", **by_weight),
        lambda G: nx.all_shortest_paths(G, 3, 4, method="other", **by_weight),
        lambda G: list(nx.all_shortest_paths(G, 3, 9)),
        lambda G: dict(nx.single_source_all_shortest_paths(G, 9)),
        lambda G: dict(nx.single_source_all_shortest_paths(G, 0, method="other", **by_weight)),
        lambda G: dict(nx.all_pairs_all_shortest_paths(G, **by_weight)),
        lambda G: nx.dijkstra_predecessor_and_distance(G, 9),
        lambda G: nx.dijkstra_predecessor_and_distance(G, 0),
        lambda G: nx.bellman_ford_predecessor_and_distance(G, 9),
        lambda G: nx.bellman_ford_predecessor_and_distance(G, 3),
        lambda G: nx.bidirectional_shortest_path(G, 9, 0),
        lambda G: nx.bidirectional_shortest_path(G, 0, 9),
    ]
    for call in calls:
        with pytest.raises(Exception) as theirs:  # noqa: PT011
            call(G)
        with pytest.raises(theirs.type) as ours:
            call(H)
        assert str(ours.value) == str(theirs.value)


@pytest.mark.parametrize("kwargs", [{}, {"weighted": False}, {"weighted": True}])
def test_the_library_functions(kwargs):
    G, H = random_graphs(3, [1, 2])
    weight = "weight" if kwargs.get("weighted", True) else None
    for source in G:
        want = as_sets(dict(nx.single_source_all_shortest_paths(G, source, weight)))
        got = dict(ga.algorithms.single_source_all_shortest_paths(H, source, **kwargs))
        assert as_sets(got) == want
        for target in G:
            paths = ga.algorithms.all_shortest_paths(H, source, target, **kwargs)
            if target in want:
                assert set(map(tuple, paths)) == want[target]
            else:
                with pytest.raises(ga.algorithms.exceptions.NoPath):
                    list(paths)
