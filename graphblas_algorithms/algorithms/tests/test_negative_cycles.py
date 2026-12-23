"""What the error for a negative cycle says, and how soon it comes."""

import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms.exceptions import Unbounded
from graphblas_algorithms.algorithms.shortest_paths import weighted

FROM_A = {
    "distance_from": lambda G: ga.distance_from(G, ["a"]),
    "distance_to": lambda G: ga.distance_to(G, ["a"]),
    "shortest_path": lambda G: ga.shortest_path(G, "a", "b"),
    "shortest_path_length": lambda G: ga.shortest_path_length(G, "a", "b"),
    "distances": lambda G: ga.distances(G, ["a"]),
    "from every node": ga.distances,
    "nearest_source": lambda G: ga.nearest_source(G, ["a"]),
    "all_shortest_paths": lambda G: list(ga.all_shortest_paths(G, "a", "b")),
}
each_function = pytest.mark.parametrize("func", FROM_A.values(), ids=FROM_A)


@each_function
@pytest.mark.parametrize("weights", [[1, 2, -1, 3], [1.5, 2.0, -np.inf, 3.0], [-2, -2, -2, -2]])
def test_a_negative_edge_of_an_undirected_graph_is_named(func, weights):
    G = ga.Graph.from_edges("abcx", "bcdy", weights)
    with pytest.raises(Unbounded, match=r"^Negative cycle detected. The edge between") as info:
        func(G)
    named = [f"{u!r} and {v!r}" in str(info.value) for u, v in ["ab", "ba", "bc", "cd", "dc"]]
    assert sum(named) == 1
    if len(set(weights)) > 1:
        assert named[-1] or named[-2]


@pytest.mark.parametrize("name", [name for name in FROM_A if name != "from every node"])
def test_a_negative_edge_that_is_not_reached(name):
    G = ga.Graph.from_edges("abx", "bcy", [1, 2, -1])
    FROM_A[name](G)


@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
def test_no_sources_reach_no_cycle(cls):
    for source, target in [("ab", "ba"), ("aa", "ab"), ("ab", "bc")]:
        G = cls.from_edges(source, target, [-1, -1])
        assert ga.distances(G, []).shape == (0, len(G))
        assert ga.distances(G, [], ["a"]).shape == (0, 1)
        assert ga.distance_from(G, []).nvals == 0


def test_it_does_not_take_as_many_rounds_as_nodes(monkeypatch):
    n = 2000
    weight = np.arange(1, n) % 7 + 1
    weight[3] = -1
    G = ga.Graph.from_coo(np.arange(n - 1), np.arange(1, n), weight)
    rounds = []
    check = weighted._check_two_way
    monkeypatch.setattr(weighted, "_check_two_way", lambda *args: rounds.append(1) or check(*args))
    for call in (ga.distance_from, ga.distances):
        with pytest.raises(Unbounded, match=r"between (3 and 4|4 and 3) is"):
            call(G, [0])
    assert 0 < len(rounds) < 20


@each_function
def test_a_negative_self_loop_is_named(func):
    for cls in (ga.Graph, ga.DiGraph):
        G = cls.from_edges("abb", "bba", [1, -1, 1], dup_op=None if cls is ga.DiGraph else "first")
        assert ga.negative_edge_cycle(G)
        with pytest.raises(Unbounded, match="'b' has a negative edge to itself"):
            func(G)


@each_function
def test_a_negative_cycle_of_a_directed_graph(func):
    G = ga.DiGraph.from_edges("abca", "bcaz", [1, 2, -4, 1])
    with pytest.raises(Unbounded, match=r"Each time round it, the way to '[abcz]' is shorter"):
        func(G)


@pytest.mark.parametrize("name", [name for name in FROM_A if name != "distance_to"])
def test_a_negative_cycle_that_is_not_through_the_source(name):
    G = ga.DiGraph.from_edges("abca", "bcbz", [1, 2, -4, 1])
    with pytest.raises(Unbounded, match=r"Each time round it, the way to '[bc]' is shorter"):
        FROM_A[name](G)


def test_negative_edges_without_a_cycle():
    """On this path the last length gets shorter for as many rounds as there are edges."""
    G = ga.DiGraph.from_edges("abcd", "bcde", [-1, -1, -1, -1])
    assert not ga.negative_edge_cycle(G)
    assert ga.distances(G).to_dense(0)[0].tolist() == [0, -1, -2, -3, -4]
    G = ga.DiGraph.from_edges("abcde", "bcdea", [-1, -1, -1, -1, 3])
    assert ga.negative_edge_cycle(G)
