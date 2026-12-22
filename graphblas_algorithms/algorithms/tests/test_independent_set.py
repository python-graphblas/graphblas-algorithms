from functools import partial

import numpy as np
import pytest
from graphblas import Matrix

import graphblas_algorithms as ga


def _random(seed, n=60, m=150):
    source, target = np.random.default_rng(seed).integers(0, n, (2, m))
    return ga.Graph.from_coo(source, target, n=n)  # with self-loops and isolated nodes


GRAPHS = {
    **{f"random {seed}": _random(seed) for seed in range(5)},
    "sparse": _random(0, m=30),
    "complete": ga.Graph.from_coo(*np.triu_indices(6)),
    "path": ga.Graph.from_coo(np.arange(50), np.arange(1, 51)),
    "star": ga.Graph.from_coo(np.zeros(9, int), np.arange(1, 10)),
    "no edges": ga.Graph.from_coo([], [], n=3),
    "no nodes": ga.Graph.from_coo([], []),
}
each_graph = pytest.mark.parametrize("G", GRAPHS.values(), ids=GRAPHS)


def _neighbors(G):
    A = G.matrix.to_dense(0) != 0
    np.fill_diagonal(A, False)
    return [set(np.flatnonzero(row).tolist()) for row in A]


@each_graph
@pytest.mark.parametrize("seed", range(3))
def test_the_set_is_independent_and_maximal(G, seed):
    chosen = ga.maximal_independent_set(G, seed=seed)
    assert chosen.dtype == bool
    members = set(chosen.to_coo()[0].tolist())
    for node, neighbors in enumerate(_neighbors(G)):
        assert (node in members) == neighbors.isdisjoint(members)


@each_graph
def test_the_set_has_the_nodes_it_must(G):
    neighbors = _neighbors(G)
    loop = G.matrix.diag().to_dense(0)
    for node in range(0, len(G), 7):
        if loop[node]:
            with pytest.raises(ga.exceptions.NotIndependent):
                ga.maximal_independent_set(G, [node])
            continue
        apart = set(range(len(G))) - neighbors[node] - {node} - set(np.flatnonzero(loop).tolist())
        given = [node, *sorted(apart)[:1]]
        members = set(ga.maximal_independent_set(G, given, seed=node).to_coo()[0].tolist())
        assert members.issuperset(given)
        for v, others in enumerate(neighbors):
            assert (v in members) == others.isdisjoint(members)


def test_neighbors_cannot_both_be_in_the_set():
    G = GRAPHS["path"]
    assert ga.maximal_independent_set(G, [3, 5, 3]).get(3)
    with pytest.raises(ga.exceptions.NotIndependent):
        ga.maximal_independent_set(G, [3, 9, 4])


def test_few_neighbors_first():
    """The leaves of a star are a larger set than its center."""
    sizes = [ga.maximal_independent_set(GRAPHS["star"], seed=seed).nvals for seed in range(20)]
    assert sizes.count(9) >= 15


@each_graph
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("largest_first", [False, True])
def test_a_color_is_the_smallest_that_no_earlier_neighbor_has(G, seed, largest_first):
    color = ga.greedy_color(G, largest_first=largest_first, seed=seed)
    assert color.nvals == len(G)
    color = color.to_dense().tolist()
    for node, neighbors in enumerate(_neighbors(G)):
        taken = {color[neighbor] for neighbor in neighbors}
        assert color[node] not in taken
        assert set(range(color[node])) <= taken


@each_graph
def test_the_largest_degree_first_and_equals_in_node_order(G):
    neighbors = _neighbors(G)
    loop = G.matrix.diag().to_dense(0).astype(bool)
    color = {}
    for node in sorted(range(len(G)), key=lambda v: -len(neighbors[v]) - 2 * loop[v]):
        taken = {color.get(neighbor) for neighbor in neighbors[node]}
        color[node] = min(set(range(len(G))) - taken)
    assert ga.greedy_color(G).to_dense().tolist() == [color[node] for node in range(len(G))]


def test_the_center_of_a_star_goes_first_only_if_asked():
    G = GRAPHS["star"]
    first = [ga.greedy_color(G, largest_first=False, seed=seed)[0].get() for seed in range(20)]
    assert set(first) == {0, 1}
    assert ga.greedy_color(G)[0].get() == 0


@pytest.mark.parametrize(
    "func", [ga.maximal_independent_set, partial(ga.greedy_color, largest_first=False)]
)
def test_a_seed_or_generator_repeats_the_answer(func):
    G = _random(0)
    answer = func(G, seed=7)
    assert func(G, seed=7).isequal(answer)
    assert func(G, seed=np.random.default_rng(7)).isequal(answer)
    assert any(not func(G, seed=seed).isequal(answer) for seed in range(5))


@pytest.mark.parametrize("func", [ga.maximal_independent_set, ga.greedy_color])
def test_a_directed_graph_is_refused(func):
    A = Matrix.from_coo([0], [1], 1, nrows=2, ncols=2)
    for G in [A, A.T, ga.DiGraph(A)]:
        with pytest.raises(TypeError, match="undirected"):
            func(G)
    assert func(ga.DiGraph(A).to_undirected()).nvals > 0
