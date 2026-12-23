import networkx as nx
import numpy as np
import pytest
from graphblas import Vector, binary

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms import matching

from .test_independent_set import _neighbors, _random, each_graph


def _pairs(G, **kwargs):
    ids, mate = ga.maximal_matching(G, **kwargs).to_coo()
    return dict(zip(ids.tolist(), mate.tolist(), strict=True))


@each_graph
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("weighted", [False, True])
def test_the_pairs_are_a_maximal_matching(G, seed, weighted):
    mate = _pairs(G, seed=seed, weighted=weighted)
    for node, neighbors in enumerate(_neighbors(G)):
        if node in mate:
            assert mate[node] in neighbors
            assert mate[mate[node]] == node
        else:
            assert neighbors <= mate.keys()


def test_the_seed():
    G = _random(0)
    assert _pairs(G, seed=3) == _pairs(G, seed=np.random.default_rng(3))
    assert any(_pairs(G, seed=3) != _pairs(G, seed=seed) for seed in range(5))


def test_nodes_with_few_neighbors_go_first():
    # Every node of a triangle has two leaves of its own, so an edge of the triangle costs a pair
    hub = np.repeat(np.arange(3), 2)
    G = ga.Graph.from_coo([*hub, 0, 0, 1], [*range(3, 9), 1, 2, 2])
    for seed in range(10):
        assert len(_pairs(G, seed=seed)) == 6


def _weighted(seed, n=9):
    rng = np.random.default_rng(seed)
    source, target = np.nonzero(np.triu(rng.random((n, n)) < rng.random()))
    return ga.Graph.from_coo(source, target, rng.integers(0, 6, source.size), n=n)


def test_the_heaviest_edges_go_first():
    for seed in range(60):
        G = _weighted(seed)
        weight = {frozenset(edge): w for *edge, w in G.edges(data="weight") if edge[0] != edge[1]}
        pairs = {frozenset(pair) for pair in _pairs(G, weighted=True, seed=seed).items()}
        # An edge is left out only for one at least as heavy
        for edge, w in weight.items():
            assert edge in pairs or any(edge & pair and weight[pair] >= w for pair in pairs)
        best = nx.max_weight_matching(G.to_networkx())
        total = sum(weight[pair] for pair in pairs)
        assert total >= sum(weight[frozenset(edge)] for edge in best) / 2


def test_equal_weights_are_as_no_weights():
    G = _random(1)
    ones = ga.Graph.from_coo(*G.matrix.to_coo(values=False)[:2], 2.5, n=len(G))
    for seed in range(5):
        assert _pairs(ones, weighted=True, seed=seed) == _pairs(G, seed=seed)


@pytest.mark.parametrize("weights", ["rising", "falling", "random"])
def test_a_loop_gives_the_same_as_rounds(weights):
    n = 100_000  # for which rounds alone would take a minute if the weights rise
    order = np.arange(n - 1)
    order = np.random.default_rng(0).permutation(n - 1) if weights == "random" else order
    order = order[::-1] if weights == "rising" else order
    mate = [-1] * n
    for i in order.tolist():
        if mate[i] < 0 and mate[i + 1] < 0:
            mate[i], mate[i + 1] = i + 1, i
    assert matching._take_in_turn(order, order + 1, n).tolist() == mate


def test_weights_that_cannot_be_sorted():
    G = ga.Graph.from_edges("ab", "bc", [1.0, np.nan])
    with pytest.raises(ValueError, match="must not be NaN"):
        ga.maximal_matching(G, weighted=True)
    assert ga.maximal_matching(G).nvals == 2
    with pytest.raises(TypeError, match="complex"):
        ga.maximal_matching(ga.Graph.from_edges("ab", "bc", [1j, 2]), weighted=True)


def test_a_smaller_graph():
    """As the docstring says."""
    G = ga.Graph.from_edges("abcde", "bcdef", [1, 9, 1, 8, 2])
    labels = Vector.from_dense(np.arange(len(G)))
    labels(binary.min) << ga.maximal_matching(G, weighted=True)
    smaller = ga.contract(G, labels)
    a, b, _, d, _, f = range(6)
    expected = {(a, b): 1, (b, b): 9, (b, d): 1, (d, d): 8, (d, f): 2}
    assert {tuple(edge): w for *edge, w in smaller.edges(data="weight")} == expected
