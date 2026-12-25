"""Every function with integers that 64 or 8 bits cannot add: the right value, or OverflowError.

The functions and their arguments are those of `test_every_function`, so a new one is tested here
from the start. The exact limits are in `nxapi/tests/test_overflow.py`.
"""

import numpy as np
import pytest
from graphblas import Matrix, Vector

from graphblas_algorithms import DiGraph, Graph

from . import test_every_function as every
from .test_every_function import FUNCTIONS, PARTITION, SPECIAL, outcome, parameters, plain, required

SQUARE = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (3, 4), (4, 5)]
DAG = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 5), (0, 3)]
WEIGHTS = {
    "sums": np.array([2**62, 2**61, 2**62 - 2**20]),
    "squares": np.array([3 * 2**31, 2**32, 2**33]),
    "differences": np.array([2**62, -(2**62) + 2**20, -(2**61)]),
    "unsigned": np.array([2**63, 2**61, 2**62], np.uint64),
    "bytes": np.array([200, 255, 180], np.uint8),
}
# A wheel, whose hub has more neighbors than 8 bits count
SIZE = 141
RIM = np.arange(1, SIZE)
WHEEL = [*((0, i) for i in RIM), *zip(RIM, np.roll(RIM, 1), strict=True)]

# `sigma` reads no weights, and searches from every node of 11 graphs
SMALL = [name for name in FUNCTIONS if name != "sigma"]
# The paths of all pairs, and 20,000 nodes, take seconds to compare
DEAR = {"all_pairs_lengths_and_paths", "all_pairs_shortest_path", "lexicographic_product"}


def answer(name, cls, edges, weights):
    rows, cols = np.transpose(edges)
    G = cls.from_coo(rows, cols, np.resize(weights, len(rows)))
    try:
        return outcome(name, G, "must not be negative", "must be positive and finite")
    except NotImplementedError as exc:
        return str(exc)


@pytest.mark.parametrize("weights", WEIGHTS.values(), ids=WEIGHTS)
@pytest.mark.parametrize("name", SMALL)
def test_as_with_floats(name, weights):
    for cls, edges in [(Graph, SQUARE), (DiGraph, SQUARE), (DiGraph, DAG)]:
        try:
            got = answer(name, cls, edges, weights)
        except OverflowError:
            assert weights.dtype != np.uint8
            continue
        assert got == answer(name, cls, edges, weights.astype(float))


@pytest.fixture
def larger_arguments(monkeypatch):
    """The arguments of `test_every_function` with a place for each node, for `SIZE` nodes."""
    rows = np.arange(SIZE)
    pairs = Matrix.from_coo([0, 1], [1, 0], True, nrows=SIZE, ncols=SIZE)
    other = Matrix.from_coo([0, 1, 4], [1, 4, 0], [3.0, 1.0, 2.0], nrows=SIZE, ncols=SIZE)
    numbers = Vector.from_dense(rows % 3)
    communities = Matrix.from_coo(rows, rows % 2, True)
    arguments = {
        "S": Vector.from_coo([0, 1], True, size=SIZE),
        **dict.fromkeys(["cover", "matching", "within"], pairs),
        **dict.fromkeys(["G2", "H"], other),
        **dict.fromkeys(["groups", "labels", "values"], numbers),
    }
    for name, value in arguments.items():
        monkeypatch.setitem(every.ARGUMENTS, name, value)
    monkeypatch.setitem(every.PARTITION, "S", communities)
    forest = {"groups": communities.T.new()}
    monkeypatch.setitem(every.SPECIAL, "minimum_spanning_forest_per_group", forest)


@pytest.mark.usefixtures("larger_arguments")
@pytest.mark.filterwarnings("ignore:overflow encountered in det")  # so many spanning trees
@pytest.mark.parametrize("name", [name for name in SMALL if name not in DEAR])
def test_a_count_past_8_bits(name):
    weights = np.array([100, 127, 90], np.int8)
    for cls in [Graph, DiGraph]:
        got = answer(name, cls, WHEEL, weights)
        assert got == answer(name, cls, WHEEL, weights.astype(int))


@pytest.mark.usefixtures("larger_arguments")
@pytest.mark.parametrize("cls", [Graph, DiGraph])
@pytest.mark.parametrize(
    "name", [name for name in SMALL if parameters(name)[1] and name not in DEAR]
)
def test_arguments_of_8_bits(name, cls):
    """With an integer of Python's, NumPy adds and multiplies them in 8 bits.

    Each argument of each function gets the largest number of the type, if it takes it as an int.
    """
    first, rest = parameters(name)
    rows, cols = np.transpose(WHEEL)
    G = cls.from_coo(rows, cols, np.resize([1, 3, 2], len(rows)))
    kwargs = required(name) | {p.name: 0 for p in rest if p.name == "seed"}

    def call(parameter, number):
        graph = [G] if first.name == "graphs" else G
        return plain(FUNCTIONS[name](graph, **{**kwargs, parameter: number}))

    for p in rest:
        for number in [np.int8(127), np.uint8(255)]:
            try:
                expected = call(p.name, int(number))
            except Exception:  # noqa: S112  such as a TypeError for a list of nodes
                continue
            assert call(p.name, number) == expected, p.name


# The labels of `classify_nodes` are the columns of its result
TAKE_GROUPS = [
    (name, p.name)
    for name in FUNCTIONS
    for p in parameters(name)[1]
    if name != "classify_nodes"
    and (p.name in {"groups", "labels"} or SPECIAL.get(name, {}).get(p.name) is PARTITION["S"])
]


def less(x, start):
    """`x` with `start` taken off the numbers that are as large, which are names of groups."""
    if isinstance(x, list | tuple):
        return [less(part, start) for part in x]
    return x - start if isinstance(x, int) and x >= start else x


@pytest.mark.parametrize("weights", [None, [1.5, 2.5], np.array([1, 2], np.uint64)], ids=type)
@pytest.mark.parametrize("start", [np.int64(2**53), np.uint64(2**63)], ids=type)
@pytest.mark.parametrize(("name", "parameter"), TAKE_GROUPS)
def test_groups_named_by_large_integers(name, parameter, start, weights):
    """As floats, the first two are one number, and so would be one group."""
    small = np.array([0, 1, 0, 1, 2, 2], start.dtype)
    rows, cols = np.transpose(SQUARE)
    values = None if weights is None else np.resize(weights, len(rows))
    undirected_only = name in {"minimum_spanning_forest_per_group", "overlapping_modularity"}
    for cls in [Graph] if undirected_only else [Graph, DiGraph]:
        G = cls.from_coo(rows, cols, values)
        got, expected = (
            plain(FUNCTIONS[name](G, **{parameter: Vector.from_dense(groups)}))
            for groups in [small + start, small]
        )
        assert less(got, int(start)) == less(expected, int(start))
