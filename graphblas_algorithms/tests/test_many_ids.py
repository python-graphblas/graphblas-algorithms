"""Many ids, in order but for where the shares of two threads meet: see `vector_from_ids`."""

import os

import graphblas as gb
import numpy as np
import pytest
from graphblas import Matrix, Vector, binary

import graphblas_algorithms as ga
from graphblas_algorithms.classes._labels import vector_from_ids

HALF = 100_000
EVERY = np.arange(2 * HALF)
ORDERS = {
    "even, then odd": np.r_[EVERY[::2], EVERY[1::2]],
    "the last too early": np.r_[EVERY[: HALF - 1], EVERY[-1], EVERY[HALF - 1 : -1]],
    "one twice": np.r_[EVERY[:HALF], EVERY[HALF - 1 : -1]],
    "one twice at the start too": np.r_[0, 0, EVERY[1 : HALF - 1], EVERY[:HALF]],
    "one node, then another": np.repeat([7, 5], HALF),
}


@pytest.fixture(autouse=True)
def two_threads():
    if os.cpu_count() == 1:
        pytest.skip("needs two threads that run at once")
    before = gb.ss.config["nthreads"]
    gb.ss.config["nthreads"] = 2
    yield
    gb.ss.config["nthreads"] = before


# If a graph has 100 times as many nodes, the Vector is sparse, and nothing puts its ids in order
@pytest.mark.parametrize("spread", [1, 100])
@pytest.mark.parametrize("order", ORDERS)
def test_each_value_is_at_its_own_id(order, spread):
    """Without `vector_from_ids`, many of the tries are wrong."""
    ids = ORDERS[order] * spread
    expected, size = np.unique(ids), 2 * HALF * spread
    for _ in range(20):
        found, _ = vector_from_ids(ids, size=size).to_coo()
        assert np.array_equal(found, expected)
        if len(expected) < len(ids):
            with pytest.raises(ValueError, match="Duplicate"):
                vector_from_ids(ids, ids, size=size)
        else:
            found, values = vector_from_ids(ids, 3 * ids, size=size).to_coo()
            assert np.array_equal(found, expected)
            assert np.array_equal(values, 3 * expected)


def test_nodes_in_two_sorted_halves():
    nodes = ORDERS["the last too early"]
    G = ga.Graph(Matrix(bool, len(nodes), len(nodes)))
    large = ga.Graph(Matrix(bool, 100 * len(nodes), 100 * len(nodes)))
    numbers = dict(zip(nodes.tolist(), (3 * nodes).tolist(), strict=True))
    for _ in range(20):
        for v in [G.list_to_vector(nodes, values=3 * nodes), G.dict_to_vector(numbers)]:
            assert np.array_equal(v.to_dense(), 3 * EVERY)
        S = large.list_to_vector(nodes)
        assert binary.pair(S & large.list_to_vector(EVERY)).new().nvals == len(nodes)


def test_smaller_slices():
    """A user can set the least size of a slice, `chunk`, for one thread of Python too."""
    expected = EVERY[:20_000]
    ids = np.r_[expected[1::2], expected[::2]]
    with gb.ss.Context(chunk=1000, nthreads=2):
        for _ in range(20):
            _, values = vector_from_ids(ids, 3 * ids, size=len(ids)).to_coo()
            assert np.array_equal(values, 3 * expected)


def test_the_type_does_not_depend_on_the_order():
    """The oldest python-graphblas we allow makes int64 of a list of int32, but not of an array."""
    values = [np.int32(5), np.int32(6), np.int32(7)]
    for ids in [[0, 1, 2], [0, 2, 1], [2, 1, 0]]:
        v = vector_from_ids(ids, values, size=3)
        assert v.isequal(Vector.from_coo(ids, values, size=3), check_dtype=True)
