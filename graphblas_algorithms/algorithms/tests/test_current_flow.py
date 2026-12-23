import numpy as np
import pytest
from graphblas import Matrix

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms.centrality import current_flow

FUNCTIONS = [
    ga.current_flow_closeness_centrality,
    ga.current_flow_betweenness_centrality,
    ga.edge_current_flow_betweenness_centrality,
]


def connected(rng, n, density, *, scale=1):
    """The strengths of the edges of a random connected graph."""
    strength = np.triu(rng.integers(1, 9, (n, n)) * (rng.random((n, n)) < density), 1).astype(float)
    ends = np.array([rng.integers(i) for i in range(1, n)], int)
    strength[ends, np.arange(1, n)] = scale * rng.integers(1, 9, n - 1)
    return strength + strength.T


def currents(strength):
    """At `[s, t, i, j]`, the current from `i` to `j` if 1 enters at `s` and leaves at `t`."""
    n = len(strength)
    laplacian = np.diag(strength.sum(axis=0)) - strength
    injected = np.eye(n)[:, None] - np.eye(n)
    potential = np.linalg.lstsq(laplacian, injected.reshape(-1, n).T, rcond=None)[0]
    potential = potential.T.reshape(n, n, n)
    return strength * (potential[..., :, None] - potential[..., None, :])


@pytest.mark.parametrize("batch", [1, 2**22])
def test_the_definition(batch, monkeypatch):
    monkeypatch.setattr(current_flow, "_BATCH", batch)
    rng = np.random.default_rng(1)
    for n in [2, 3, 4, 7, 10]:
        for density in [0, 0.3, 1]:
            strength = connected(rng, n, density)
            flow = np.abs(currents(strength))
            G = ga.Graph(Matrix.from_dense(strength, missing_value=0))
            edges = ga.edge_current_flow_betweenness_centrality(G, conductance=True)
            assert (edges.to_dense(0) > 0).tolist() == (strength > 0).tolist()
            assert edges.to_dense(0) == pytest.approx(flow.sum(axis=(0, 1)))
            other = np.ones((n, n, n), bool)
            other[np.arange(n), :, np.arange(n)] = other[:, np.arange(n), np.arange(n)] = False
            through = (flow.sum(axis=3) / 2 * other).sum(axis=(0, 1))
            nodes = ga.current_flow_betweenness_centrality(G, conductance=True)
            assert nodes.to_dense() == pytest.approx(through, abs=1e-9)
            assert nodes.to_dense().min() >= 0
            resistance = ga.all_pairs_effective_resistance(G, conductance=True).to_dense(0)
            closeness = ga.current_flow_closeness_centrality(G, conductance=True)
            assert closeness.to_dense() == pytest.approx((n - 1) / resistance.sum(axis=0))


@pytest.mark.parametrize("func", FUNCTIONS)
def test_the_weights(func):
    strength = connected(np.random.default_rng(2), 8, 0.3)
    A = Matrix.from_dense(strength, missing_value=0)
    G = ga.Graph(A)
    lengths = ga.Graph((1 / A).new())
    ones = ga.Graph((A > 0).new())
    expected = func(G, conductance=True).to_dense(0)
    assert func(lengths).to_dense(0) == pytest.approx(expected)
    assert func(G, weighted=False).to_dense(0) == pytest.approx(func(ones).to_dense(0))
    assert func(G).to_dense(0) != pytest.approx(expected)
    loops = A.dup(int)
    loops.setdiag(5)
    assert func(ga.Graph(loops), conductance=True).to_dense(0) == pytest.approx(expected)
    for bad in [0.0, -1.0, np.inf, np.nan]:
        B = A.dup()
        B[0, 1] << bad
        B[1, 0] << bad
        with pytest.raises(ValueError, match="positive and finite"):
            func(ga.Graph(B))


def test_a_tree_has_one_way():
    rng = np.random.default_rng(3)
    strength = connected(rng, 40, 0)
    G = ga.Graph((1 / Matrix.from_dense(strength, missing_value=0)).new())
    nodes, edges = ga.betweenness_centrality(G), ga.edge_betweenness_centrality(G)
    assert ga.current_flow_betweenness_centrality(G).to_dense() == pytest.approx(
        nodes.to_dense(0), abs=1e-9
    )
    assert ga.edge_current_flow_betweenness_centrality(G).to_dense(0) == pytest.approx(
        edges.to_dense(0)
    )
    assert ga.current_flow_closeness_centrality(G).to_dense() == pytest.approx(
        ga.closeness_centrality(G).to_dense()
    )


def test_more_nodes_than_a_block():
    n = 700  # the inverse is mirrored 512 rows at a time
    G = ga.Graph.from_coo(np.arange(n), np.roll(np.arange(n), 1))
    # In a cycle, k steps one way and n - k the other are two resistors side by side
    k = np.arange(1, n)
    expected = (n - 1) / (k * (n - k) / n).sum()
    assert ga.current_flow_closeness_centrality(G).to_dense() == pytest.approx(np.full(n, expected))
    assert np.ptp(ga.current_flow_betweenness_centrality(G).to_dense()) < 1e-6


@pytest.mark.parametrize("func", FUNCTIONS)
def test_few_nodes_and_pieces(func):
    assert func(ga.Graph(Matrix(float, 0, 0))).nvals == 0
    assert not func(ga.Graph(Matrix(float, 1, 1))).to_dense(0).any()
    G = ga.Graph.from_coo([0, 2], [1, 3])
    with pytest.raises(ga.exceptions.NoPath, match="is not connected"):
        func(G)


@pytest.mark.parametrize("strength", [1e-300, 1e-13, 1.0, 1e13, 1e300])
def test_the_scale_of_the_weights_is_no_matter(strength):
    triangle = ga.Graph.from_coo([0, 0, 1], [1, 2, 2], [strength, strength / 2, strength / 3])
    # Of the edges alone they are 1, 2 and 3 over the strength, and with the way round it is less.
    # Of a pair's current, 1/6, 1/3 or 1/2 goes round.
    closeness = ga.current_flow_closeness_centrality(triangle, conductance=True).to_dense()
    expected = 2 / np.array([5 / 6 + 4 / 3, 5 / 6 + 3 / 2, 4 / 3 + 3 / 2])
    assert closeness / strength == pytest.approx(expected)
    nodes = ga.current_flow_betweenness_centrality(triangle, conductance=True)
    assert nodes.to_dense() == pytest.approx([1, 2 / 3, 1 / 3])
    edges = ga.edge_current_flow_betweenness_centrality(triangle, conductance=True)
    expected = np.array([[0, 10, 8], [10, 0, 6], [8, 6, 0]]) / 3
    assert edges.to_dense(0) == pytest.approx(expected)


def test_weights_that_differ_much():
    G = ga.Graph.from_coo([1, 0, 0], [2, 1, 2], [1e12, 1e-8, 1e-8])
    closeness = ga.current_flow_closeness_centrality(G, conductance=True)
    assert closeness.to_dense() == pytest.approx([2e-8, 4e-8, 4e-8])
    # Two strong pairs with a weak link are worse
    for power in range(16):
        scale = 10.0**power
        G = ga.Graph.from_coo([0, 1, 2], [1, 2, 3], [1 / scale, scale, 1 / scale])
        if power < 7:
            closeness = ga.current_flow_closeness_centrality(G).to_dense()
            assert closeness == pytest.approx(ga.closeness_centrality(G).to_dense(), rel=1e-3)
        else:
            with pytest.raises(ValueError, match="orders of magnitude"):
                ga.current_flow_closeness_centrality(G)
