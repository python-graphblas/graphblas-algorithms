"""The matching checks against NetworkX's answer to the same call."""

import random

import pytest
from graphblas import Matrix, Vector

import graphblas_algorithms as ga
from graphblas_algorithms.interface import Dispatcher
from graphblas_algorithms.tests._approx import outcome

nx = pytest.importorskip("networkx")

NAMES = ["is_matching", "is_maximal_matching", "is_perfect_matching"]


def check(G, name, matching):
    """The call on our graph and on a converted copy of `G` answers as NetworkX does."""
    func = getattr(nx, name)
    expected = outcome(lambda: func(G, matching, backend="networkx"))
    ours = Dispatcher.convert_from_nx(G, name=name)
    assert outcome(lambda: func(ours, matching)) == expected
    assert outcome(lambda: func(G, matching, backend="graphblas")) == expected


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("create_using", [nx.Graph, nx.DiGraph])
def test_random_graphs(name, create_using):
    rng = random.Random(5)
    for _ in range(100):
        n = rng.randrange(1, 9)
        nodes = rng.sample(range(100), n)  # ids that do not follow node order
        G = create_using()
        G.add_nodes_from(nodes)
        for _ in range(rng.randrange(2 * n)):
            G.add_edge(rng.choice(nodes), rng.choice(nodes))
        # Mostly edges of the graph, so that the answer is often yes
        pool = list(G.edges) * 3 + [(rng.choice(nodes), rng.choice(nodes))]
        matching = [rng.choice(pool) for _ in range(rng.randrange(n))]
        if rng.random() < 0.5:
            matching = list(nx.maximal_matching(nx.Graph(G)))
        check(G, name, matching)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "matching",
    [
        [],
        {},
        [(0, 1), (2, 3)],
        {0: 1, 1: 0, 2: 3, 3: 2},
        {0: 0},  # a dict may not match a node to itself
        [(0, 0)],
        [(0, 9)],
        [(0, 1, 2)],
        [(0,)],
        [0],
        [([0], 1)],
        # The first edge that rules the matching out decides
        [(0, 2), (0, 9)],
        [(0, 1), (1, 2), (0, 9)],
        [(0, 1), (0, 9), (0, 2)],
        [(0, 9), (0, 0)],
        [(0, 0), (0, 9)],
    ],
)
def test_matching_arguments(name, matching):
    check(nx.path_graph(4), name, matching)


@pytest.mark.parametrize("name", NAMES)
def test_null_graph(name):
    check(nx.Graph(), name, [])


def test_library_functions_take_a_matrix():
    A = Matrix.from_coo([0, 1, 2, 3], [1, 0, 3, 2], 1, nrows=4, ncols=4)
    matching = [(0, 1), (2, 3)]
    assert ga.is_matching(A, matching)
    assert ga.is_maximal_matching(A, matching)
    assert ga.is_perfect_matching(A, matching)


def test_the_result_of_maximal_matching():
    G = ga.Graph.from_networkx(nx.path_graph(6))
    pairs = ga.maximal_matching(G, seed=0)
    assert ga.is_matching(G, pairs)
    assert ga.is_maximal_matching(G, pairs)
    ends = Vector.from_coo([0, 1, 2, 3, 4, 5], [1, 0, 3, 2, 5, 4])
    assert ga.is_perfect_matching(G, ends)
    assert ga.is_edge_cover(G, ends)
    assert ga.is_matching(ga.DiGraph.from_networkx(nx.path_graph(6, nx.DiGraph)), ends)


@pytest.mark.parametrize(
    ("ids", "ends"),
    [
        ([0, 1, 2], [1, 0, 1]),  # 1 is in two pairs
        ([0], [1]),  # 1 has no entry
        ([0, 1, 2], [1, 2, 0]),
        ([2], [2]),  # a self-loop
        ([0, 2], [2, 0]),  # not an edge
    ],
)
def test_other_vectors_are_not_matchings(ids, ends):
    G = ga.Graph.from_networkx(nx.Graph([(0, 1), (1, 2), (2, 2), (2, 3)]))
    ends = Vector.from_coo(ids, ends, size=4)
    assert not ga.is_matching(G, ends)
    assert not ga.is_maximal_matching(G, ends)
    assert not ga.is_perfect_matching(G, ends)


def test_an_edge_cover_need_not_be_a_matching():
    G = ga.Graph.from_networkx(nx.star_graph(3))
    assert ga.is_edge_cover(G, Vector.from_coo([1, 2, 3], [0, 0, 0], size=4))
    assert not ga.is_edge_cover(G, Vector.from_coo([1, 2], [0, 0], size=4))


@pytest.mark.parametrize("func", [ga.is_matching, ga.is_edge_cover])
def test_vectors_that_do_not_fit(func):
    G = ga.Graph.from_networkx(nx.path_graph(4))
    with pytest.raises(ValueError, match="size 3, but the graph has 4 nodes"):
        func(G, Vector(int, 3))
    with pytest.raises(ValueError, match="a row number that is not of a node"):
        func(G, Vector.from_coo([0], [4], size=4))
    for dtype in (bool, float):
        with pytest.raises(TypeError, match="must hold row numbers"):
            func(G, Vector.from_coo([0], [1], dtype, size=4))
