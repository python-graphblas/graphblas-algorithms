"""`distances` with `targets`: the columns of what it gives without."""

import numpy as np
import pytest
from graphblas import Matrix

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms.exceptions import Unbounded
from graphblas_algorithms.algorithms.shortest_paths import _distance_batches

SIDE = 24


def _grid(cls, weight, seed=0, **kwargs):
    """A square grid and three pieces more; with edges both ways if directed, of other weights."""
    i = np.arange(SIDE * SIDE).reshape(SIDE, SIDE)
    source = np.concatenate([i[:, :-1], i[:-1].T], axis=None)
    target = np.concatenate([i[:, 1:], i[1:].T], axis=None)
    if cls is ga.DiGraph:
        source, target = np.append(source, target), np.append(target, source)
    source, target = np.append(source, i.size), np.append(target, i.size + 1)
    values = np.random.default_rng(seed).choice(weight, source.size)
    return cls.from_coo(source, target, values, n=i.size + 4, **kwargs)


GRAPHS = {
    f"{cls.__name__} {kind}": _grid(cls, weight)
    for cls in (ga.Graph, ga.DiGraph)
    for kind, weight in {
        "floats": [0.5, 1.25, 3.0],
        "integers": [1, 2, 7],
        "zeros": [0, 1],
        "equal": [2.5],
        "infinite": [1.0, 2.0, np.inf],
    }.items()
}
CORNER = [0, 1, 2, SIDE, SIDE + 1, 2 * SIDE, 3, 4, 5]
FAR = [SIDE * SIDE - 1, 0, SIDE * SIDE - 9]
ISLAND = [SIDE * SIDE, SIDE * SIDE + 1, SIDE * SIDE + 3]


@pytest.mark.parametrize(
    ("kind", "weighted"),
    [*((kind, True) for kind in GRAPHS), ("Graph infinite", False), ("DiGraph infinite", False)],
)
@pytest.mark.parametrize(
    ("sources", "targets"),
    [
        (CORNER, CORNER[::-1]),
        (CORNER, CORNER + ISLAND),
        (CORNER + ISLAND, CORNER + ISLAND + FAR),
        (ISLAND + CORNER, CORNER),
        (CORNER * 2, [7, 7, 3]),
        (FAR, CORNER),
        (None, [5, 2]),
        ([], CORNER),
        (CORNER, []),
        ([], []),
    ],
)
def test_the_columns_of_all_lengths(kind, weighted, sources, targets):
    G = GRAPHS[kind]
    for options in ({}, {"cutoff": 6}, {"dtype": "FP32"}):
        options = {"weighted": weighted, **options}
        expected = ga.distances(G, sources, **options)[:, np.array(targets, int)].new()
        lengths = ga.distances(G, sources, targets, **options)
        assert lengths.dtype == expected.dtype
        assert lengths.to_dense(-1) == pytest.approx(expected.to_dense(-1), rel=1e-6)
        assert lengths.name == "distances"


@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
def test_only_a_part_of_the_graph_is_searched(cls, monkeypatch):
    sizes = []
    search = _distance_batches.bellman_ford_path_lengths
    monkeypatch.setattr(
        _distance_batches,
        "bellman_ford_path_lengths",
        lambda G, *args, **kwargs: sizes.append(len(G)) or search(G, *args, **kwargs),
    )
    G = GRAPHS[f"{cls.__name__} floats"]
    ga.distances(G, CORNER, CORNER)
    *whole, part = sizes
    assert whole == [len(G)] * (2 if G.is_directed() else 1)  # there, and back
    assert part < len(G) / 2
    del sizes[:]
    ga.distances(G, FAR, CORNER)  # too few to look for the part
    assert sizes == [len(G)]
    del sizes[:]
    ga.distances(G, CORNER, CORNER, cutoff=2)  # which ends the search sooner
    assert sizes == [len(G)]
    del sizes[:]
    star = cls.from_coo(np.zeros(29, int), np.arange(1, 30), np.arange(1.0, 30))
    ga.distances(star, range(9), range(9))  # a few steps lead everywhere
    assert sizes == [30]


def test_names():
    names = [f"n{i}" for i in range(SIDE * SIDE + 4)]
    G = _grid(ga.Graph, [0.5, 1.25, 3.0], id_to_key=names)
    corner = [names[i] for i in CORNER]
    expected = ga.distances(GRAPHS["Graph floats"], CORNER, CORNER)
    assert ga.distances(G, corner, corner).isequal(expected)
    for sources, targets in ([corner, ["x"]], [["x"], corner]):
        with pytest.raises(KeyError, match="'x' is not a node"):
            ga.distances(G, sources, targets)


def test_negative_weights():
    # There is a negative cycle, 0 -> 1 -> 0, that no source reaches
    A = Matrix.from_coo([0, 1, 1, 2, 3], [1, 0, 2, 3, 4], [1, -2, 1, -1, 5], nrows=5, ncols=5)
    lengths = ga.distances(A, [2, 3, 2], [4])
    assert lengths.to_dense(-9).tolist() == [[4], [5], [4]]
    with pytest.raises(Unbounded):
        ga.distances(A, [2, 0], [4])


def test_a_type_that_can_hold_the_lengths():
    G = ga.Graph.from_coo(np.arange(9), np.arange(1, 10), np.full(9, 2**61) + np.arange(9))
    ids = list(range(9))
    with pytest.raises(OverflowError):
        ga.distances(G, ids, ids)
    lengths = ga.distances(G, ids, [8, 0], dtype=float)
    assert lengths[0, 0].get() == pytest.approx(2.0**64)
