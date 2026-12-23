import numpy as np
import pytest

import graphblas_algorithms as ga


def ring(n, *, far=0):
    """Each node knows the two before and after it, and some know one far away."""
    node = np.arange(n)
    some = np.random.default_rng(1).integers(0, n, (2, far))
    some = some[:, some[0] != some[1]]
    one = np.concatenate([node, node, some[0]])
    other = np.concatenate([(node + 1) % n, (node + 2) % n, some[1]])
    return ga.Graph.from_coo(one, other, dup_op="first")


def test_a_small_world_and_a_random_graph():
    G = ring(300, far=30)
    assert ga.sigma(G, samples=5, seed=1) > 15
    R = ga.rewire(G, connected=True, seed=2)
    assert 0.3 < ga.sigma(R, samples=5, seed=1) < 3
    assert ga.sigma(G, samples=2, seed=1) == ga.sigma(G, samples=2, seed=1)
    assert ga.sigma(G, samples=2, seed=1) != ga.sigma(G, samples=2, seed=2)


def test_the_definition():
    G = ring(60, far=10)
    rng = np.random.default_rng(5)
    graphs = [G, *(ga.rewire(G, 30, connected=True, seed=rng) for _ in range(3))]
    C = np.array([ga.transitivity(R) for R in graphs])
    L = np.array([ga.average_shortest_path_length(R) for R in graphs])
    expected = (C[0] / C[1:].mean()) / (L[0] / L[1:].mean())
    assert ga.sigma(G, 30, 3, seed=5) == pytest.approx(expected)
    weights = G.with_matrix((2.5 * G.matrix).new())
    assert ga.sigma(weights, 30, 3, seed=5) == pytest.approx(expected)


def test_without_triangles_and_in_pieces():
    assert np.isnan(ga.sigma(ga.Graph.from_coo(range(9), range(1, 10)), samples=2))
    triangle_and_tail = ga.Graph.from_coo([0, 1, 2, 2], [1, 2, 0, 3])
    assert ga.sigma(triangle_and_tail, samples=2) == 1  # there is no other such graph
    with pytest.raises(ga.exceptions.NoPath, match="not connected"):
        ga.sigma(ga.Graph.from_coo([0, 2], [1, 3]))
    with pytest.raises(ValueError, match="samples"):
        ga.sigma(triangle_and_tail, samples=0)
