import numpy as np
import pytest

import graphblas_algorithms as ga

from .test_independent_set import _neighbors, _random, each_graph


def _pairs(G, **kwargs):
    ids, mate = ga.maximal_matching(G, **kwargs).to_coo()
    return dict(zip(ids.tolist(), mate.tolist(), strict=True))


@each_graph
@pytest.mark.parametrize("seed", range(3))
def test_the_pairs_are_a_maximal_matching(G, seed):
    mate = _pairs(G, seed=seed)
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
