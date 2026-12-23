"""Diameter, radius, center and periphery, which search from few nodes where they can."""

import numpy as np
import pytest

import graphblas_algorithms as ga


def check(G):
    ecc = ga.eccentricity(G)
    values = ecc.to_dense()
    assert ga.diameter(G) == values.max()
    assert ga.radius(G) == values.min()
    assert ga.periphery(G).isequal(ecc.select("==", values.max()).new(), check_dtype=True)
    assert ga.center(G).isequal(ecc.select("==", values.min()).new(), check_dtype=True)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_bounds_leave_room_for_rounding(dtype):
    # 0.1 + 0.2 + 0.3 is 0.6 from one end of a path and 0.6000000000000001 from the other
    for seed in range(100):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(4, 40))
        target = np.arange(1, n)
        source = target - np.minimum(rng.integers(1, 4, n - 1), target)
        lengths = rng.choice([0.1, 0.2, 0.3, 0.7], n - 1).astype(dtype)
        check(ga.Graph.from_coo(source, target, lengths))


@pytest.mark.parametrize("length", [1e300, 10**17])
def test_a_long_edge(length):
    check(ga.Graph.from_coo([0, 1, 2], [1, 2, 3], [1, length, 2]))


def test_an_edge_of_infinite_length():
    G = ga.Graph.from_coo([0, 1, 2], [1, 2, 3], [1.0, np.inf, 2.0])
    assert ga.diameter(G) == ga.radius(G) == np.inf
    check(G)
