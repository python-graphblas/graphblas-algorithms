from itertools import pairwise, product

import numpy as np
import pytest
from graphblas import Matrix, Vector, binary, dtypes

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms.exceptions import NoPath, Unbounded
from graphblas_algorithms.algorithms.shortest_paths import weighted as module

WEIGHTS = {
    "integers": [1, 2, 5],
    "zero": [0, 1, 3],
    "equal": [2.5],
    "floats": [0.25, 0.5, 4.0],
    "nan": [1.0, 2.0, np.nan],
    "negative": [-1, 2, 3, 4],
    "negative floats": [-0.5, 1.0, 2.0],
}
each_kind = pytest.mark.parametrize(
    ("weights", "weighted"),
    [*((weights, True) for weights in WEIGHTS.values()), ([-1.0, 0.0, 2.0, np.nan], False)],
    ids=[*WEIGHTS, "steps"],
)
each_class = pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])


def _random(cls, weights, seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 9))
    m = int(rng.integers(0, 2 * n + 1))
    source, target = rng.integers(0, n, (2, m))  # with self-loops and nodes without edges
    G = cls.from_coo(source, target, rng.choice(weights, m), n=n, dup_op=binary.first)
    return cls(G.matrix, id_to_key=[f"n{i}" for i in rng.permutation(n)]), rng


def _all_lengths(G, weighted):
    """Floyd and Warshall's three loops. A node on a cycle below 0 has less than 0 to itself."""
    n = len(G)
    D = np.full((n, n), np.inf)
    for i, j, weight in zip(*G.matrix.to_coo(), strict=True):
        if not np.isnan(weight):
            D[i, j] = weight if weighted else 1
    np.fill_diagonal(D, np.minimum(D.diagonal(), 0))
    for k in range(n):
        for i in range(n):
            for j in range(n):
                D[i, j] = min(D[i, j], D[i, k] + D[k, j])
    return D


def _is_unbounded(D, sources):
    return any(D[s, k] < np.inf and D[k, k] < 0 for s in sources for k in range(len(D)))


def _as_dict(v):
    return dict(zip(*(x.tolist() for x in v.to_coo()), strict=True))


@each_kind
@each_class
@pytest.mark.parametrize("cutoff", [None, 1.5, 3, 0, -1, np.inf])
def test_the_distances(cls, weights, weighted, cutoff):
    most = np.inf if cutoff is None else cutoff
    for seed in range(25):
        G, rng = _random(cls, weights, seed)
        if not weighted:  # an edge is a step whatever its weight
            G = cls(G.matrix.dup(), id_to_key=list(G), weight="weight")
        D = _all_lengths(G, weighted) if weighted else _all_lengths(cls(G.matrix, weight=None), 0)
        ids = rng.integers(0, len(G), 2).tolist()
        nodes = G.list_to_keys(ids)
        for func, lengths in [(ga.distance_from, D), (ga.distance_to, D.T)]:
            if _is_unbounded(lengths, ids):
                with pytest.raises(Unbounded):
                    func(G, nodes, weighted=weighted, cutoff=cutoff)
                continue
            expected = {
                j: length
                for j, length in enumerate(lengths[ids].min(axis=0).tolist())
                if length < np.inf and (length <= most or j in ids)
            }
            got = func(G, nodes, weighted=weighted, cutoff=cutoff)
            if not weighted or G.matrix.dtype == int:
                assert got.dtype == int
            assert _as_dict(got) == expected
        if _is_unbounded(D, ids):
            with pytest.raises(Unbounded):
                ga.distances(G, nodes, weighted=weighted, cutoff=cutoff)
            continue
        got = ga.distances(G, nodes, weighted=weighted, cutoff=cutoff)
        assert got.shape == (2, len(G))
        for row, i in enumerate(ids):
            assert _as_dict(got[row, :].new()) == {
                j: length
                for j, length in enumerate(D[i].tolist())
                if length < np.inf and (length <= most or j == i)
            }


@each_kind
@each_class
@pytest.mark.parametrize("near", [True, False])
def test_one_path(cls, weights, weighted, near, monkeypatch):
    if not near:  # go on at once as if the target were not found after some steps in Python
        monkeypatch.setattr(module, "_FIRST_EDGES", -(2**60))
    for seed in range(12):
        G, _ = _random(cls, weights, seed)
        A = G.matrix.to_dense(np.inf)
        D = _all_lengths(G if weighted else cls(G.matrix, weight=None), weighted)
        names = list(G)
        for i, source in enumerate(names):
            for j, target in enumerate(names):
                if _is_unbounded(D, [i]) or D[i, j] == np.inf:
                    error = Unbounded if _is_unbounded(D, [i]) else NoPath
                    for func in [ga.shortest_path_length, ga.shortest_path]:
                        with pytest.raises(error):
                            func(G, source, target, weighted=weighted)
                    continue
                length = ga.shortest_path_length(G, source, target, weighted=weighted)
                assert length == D[i, j]
                assert isinstance(length, int | float)
                path = ga.shortest_path(G, source, target, weighted=weighted)
                assert (path[0], path[-1]) == (source, target)
                steps = pairwise(G.list_to_ids(path).tolist())
                assert sum(A[step] if weighted else 1 for step in steps) == length


@each_class
@pytest.mark.parametrize(
    ("weights", "weighted"),
    [([1, 2, 5], True), ([0.25, 0.5, 4.0], True), ([2.5], True), ([1, 2, 5], False)],
)
@pytest.mark.parametrize("first_edges", [64, 3])
def test_a_path_with_a_heuristic(cls, weights, weighted, first_edges, monkeypatch):
    monkeypatch.setattr(module, "_FIRST_EDGES", first_edges)
    for seed in range(12):
        G, _ = _random(cls, weights, seed)
        D = _all_lengths(G if weighted else cls(G.matrix, weight=None), weighted)
        row = {name: i for i, name in enumerate(G)}
        for source, target in product(G, G):

            def half_the_length(node, goal, target=target, D=D, row=row):
                assert goal == target
                return D[row[node], row[goal]] / 2

            options = {"weighted": weighted, "heuristic": half_the_length}
            if D[row[source], row[target]] == np.inf:
                with pytest.raises(NoPath):
                    ga.shortest_path(G, source, target, **options)
                continue
            path = ga.shortest_path(G, source, target, **options)
            assert (path[0], path[-1]) == (source, target)
            steps = [(row[u], row[v]) for u, v in pairwise(path)]
            length = sum(G.matrix[step].get() if weighted else 1 for step in steps)
            assert length == D[row[source], row[target]]


def test_a_heuristic_goes_toward_the_target():
    n = 1000
    G = ga.Graph.from_coo(np.arange(n - 1), np.arange(1, n), 2.0)
    asked = []
    path = ga.shortest_path(G, 500, 510, heuristic=lambda u, v: asked.append(u) or 2 * abs(u - v))
    assert path == list(range(500, 511))
    assert min(asked) == 499


@pytest.mark.parametrize("weighted", [True, False])
def test_a_matrix_and_every_node(weighted):
    G, _ = _random(ga.DiGraph, [1.0, 2.0], 5)
    A = G.matrix
    names = list(G)
    ids = list(range(len(G)))
    options = {"weighted": weighted}
    everywhere = ga.distances(G, **options)
    assert everywhere.isequal(ga.distances(G, names, **options))
    assert everywhere.isequal(ga.distances(A, **options))
    assert everywhere.T.isequal(ga.distances(A.T, **options))
    assert ga.distance_from(A, ids[:2], **options).isequal(
        ga.distance_from(G, names[:2], **options)
    )
    assert ga.distance_to(A, ids[:1], **options).isequal(ga.distance_from(A.T, [0], **options))
    assert ga.shortest_path(A, 0, 0, **options) == [0]
    P, D = ga.floyd_warshall_predecessor_and_distance(G, **options)
    assert D.isequal(everywhere)
    for u, v, before in zip(*P.to_coo(), strict=True):
        step = A[before, v].get(0) if weighted else 1
        assert u == v or D[u, before].get() + step == D[u, v].get()


def test_a_walk_that_reaches_many_nodes_at_once():
    rng = np.random.default_rng(1)
    source, target = rng.integers(0, 3000, (2, 9000))
    G = ga.DiGraph.from_coo(source, target, n=3000, dup_op=binary.first)
    turned = ga.DiGraph(G.matrix.T.new(), weight=None)
    level = ga.distance_to(G, [0, 1], weighted=False)
    assert np.bincount(level.to_coo()[1]).max() > 500
    assert level.isequal(ga.distance_from(turned, [0, 1], weighted=False))


def test_no_sources_and_no_nodes():
    G = ga.Graph.from_coo([0], [1], [2.0], n=3)
    for weighted in [True, False]:
        assert ga.distance_from(G, [], weighted=weighted).nvals == 0
        lengths = ga.distances(G, [], weighted=weighted)
        assert lengths.shape == (0, 3)
        # SuiteSparse:GraphBLAS 10.5 counts 1 in each column if the matrix was made of a scalar
        assert lengths.reduce_columnwise("count").new().nvals == 0
        assert ga.distances(Matrix(float, 0, 0), weighted=weighted).shape == (0, 0)


def test_the_type_of_the_lengths():
    G = ga.DiGraph.from_coo([0, 1], [1, 2], [2**61, 2**61])
    for dtype in [None, int, "UINT64"]:
        with pytest.raises(OverflowError):
            ga.distances(G, dtype=dtype)
    assert ga.distances(G, dtype=float)[0, 2].get() == 2.0**62
    for weighted in [True, False]:
        lengths = ga.distances(G, weighted=weighted, dtype="FP32")
        assert lengths.dtype == dtypes.FP32
        for targets in [None, [2]]:
            with pytest.raises(TypeError, match="integer or float `dtype`; got BOOL"):
                ga.distances(G, None, targets, weighted=weighted, dtype=bool)


@pytest.mark.parametrize("dtype", ["FP32", "FP64"])
def test_equal_weights_are_added_as_others_are(dtype):
    """Another weight somewhere else in the graph makes another search find the lengths."""
    n = 40
    same = ga.DiGraph.from_coo(range(n - 1), range(1, n), 0.1, n=n + 2)
    other = ga.DiGraph.from_coo([*range(n - 1), n], [*range(1, n), n + 1], [0.1] * (n - 1) + [2])
    lengths = ga.distances(same, [0], dtype=dtype)
    for cutoff in [None, 0.1, 0.7, *lengths.to_coo()[2].tolist()]:
        got, want = (ga.distances(G, [0], cutoff=cutoff, dtype=dtype) for G in (same, other))
        assert got.isequal(want, check_dtype=True)


@pytest.mark.parametrize("targets", [None, [0, 100, 127, 128]])
@pytest.mark.parametrize("weights", [None, [1] * 128, [1] * 127 + [1.5]])
def test_an_integer_type_holds_every_length_or_raises(weights, targets):
    path = ga.DiGraph.from_coo(range(128), range(1, 129), weights)
    for weighted in [True, False]:
        kwargs = {"weighted": weighted, "dtype": "INT8"}
        lengths = ga.distances(path, [1], targets, **kwargs)
        assert lengths.dtype == dtypes.INT8
        assert lengths[0, -1].get() == 127
        with pytest.raises(OverflowError, match="128 out of bounds"):
            ga.distances(path, [0], targets, **kwargs)


def test_complex_weights_have_no_order():
    A = Matrix.from_coo([0], [1], 1j, nrows=2, ncols=2)
    calls = [
        lambda **kw: ga.distance_from(A, [0], **kw),
        lambda **kw: ga.distance_to(A, [0], **kw),
        lambda **kw: ga.distances(A, **kw),
        lambda **kw: ga.shortest_path_length(A, 0, 1, **kw),
        lambda **kw: ga.shortest_path(A, 0, 1, **kw),
    ]
    for call in calls:
        with pytest.raises(TypeError, match="not complex"):
            call()
        call(weighted=False)


@each_class
def test_what_can_be_reached_is_a_set(cls):
    for seed in range(25):
        G, _ = _random(cls, [1.0], seed)
        D = _all_lengths(G, weighted=False)
        sets = [(ga.descendants, D, False), (ga.ancestors, D.T, False)]
        if cls is ga.Graph:
            sets.append((ga.node_connected_component, D, True))
        for func, lengths, with_itself in sets:
            for i, node in enumerate(G):
                found = lengths[i] < np.inf
                found[i] = with_itself
                ids = np.flatnonzero(found)
                expected = Vector.from_coo(ids, True, dtype=bool, size=len(G))
                assert func(G, node).isequal(expected, check_dtype=True)
