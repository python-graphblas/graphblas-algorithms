import numpy as np
import pytest

import graphblas_algorithms as ga

from .test_independent_set import GRAPHS


def _directed(seed, n=60, m=150):
    source, target = np.random.default_rng(seed).integers(0, n, (2, m))
    return ga.DiGraph.from_coo(source, target, n=n)


GRAPHS = {
    **GRAPHS,
    **{f"directed {seed}": _directed(seed) for seed in range(5)},
    "directed path": ga.DiGraph.from_coo(np.arange(50), np.arange(1, 51)),
    "directed star": ga.DiGraph.from_coo(np.zeros(9, int), np.arange(1, 10)),
    "to the center": ga.DiGraph.from_coo(np.arange(1, 10), np.zeros(9, int)),
}


@pytest.mark.parametrize("G", GRAPHS.values(), ids=GRAPHS)
@pytest.mark.parametrize("nodes", [[], [1], [0, 1, 2]])
def test_every_other_node_has_an_edge_from_the_set(G, nodes):
    nodes = [node for node in nodes if node < len(G)]
    A = G.matrix.to_dense(0) != 0
    for seed in range(3):
        chosen = ga.dominating_set(G, nodes, seed=seed)
        assert chosen.dtype == bool
        inside = chosen.to_dense(False)
        assert inside[nodes].all()
        assert (inside | A[inside].any(axis=0)).all()
        assert chosen.isequal(ga.dominating_set(G, nodes, seed=seed))


def test_nodes_with_many_edges_go_first():
    assert ga.dominating_set(GRAPHS["star"]).to_coo()[0].tolist() == [0]
    assert ga.dominating_set(GRAPHS["directed star"]).to_coo()[0].tolist() == [0]
    assert ga.dominating_set(GRAPHS["to the center"]).to_coo()[0].tolist() == list(range(1, 10))


def test_a_node_that_is_not_in_the_graph():
    with pytest.raises(KeyError):
        ga.dominating_set(GRAPHS["star"], [99])


def test_a_long_chain_of_degrees_takes_few_rounds(monkeypatch):
    # Node i of a path has i leaves: by exact degree, each would wait for the next
    from graphblas_algorithms.algorithms import independent_set

    path = np.arange(200)
    leaves = 200 + np.arange(path.sum())
    G = ga.Graph.from_coo([*path[1:], *np.repeat(path, path)], [*path[:-1], *leaves])
    rounds = []
    min_second = independent_set.min_second
    monkeypatch.setattr(
        independent_set, "min_second", {int: lambda x: rounds.append(1) or min_second[int](x)}
    )
    ga.dominating_set(G, seed=0)
    assert 0 < len(rounds) < 40
