from collections import Counter

import numpy as np
import pytest
from graphblas import Matrix, Vector

import graphblas_algorithms as ga


def _edges(G):
    """`{(source, target): weight}` by the labels of the nodes."""
    rows, cols, values = G.matrix.to_coo()
    return {
        (G.id_to_key[i], G.id_to_key[j]): value
        for i, j, value in zip(rows, cols, values.tolist(), strict=True)
    }


@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
@pytest.mark.parametrize("weights", [None, "integers", "floats"])
def test_edges_between_groups_add_up(cls, weights):
    n = 40
    rng = np.random.default_rng(1)
    source, target = np.unique(np.sort(rng.integers(0, n, (2, 200)), axis=0), axis=1)
    values = np.ones(source.size, int) if weights is None else rng.integers(-5, 9, source.size)
    if weights == "floats":
        values = values / 4
    G = cls.from_coo(source, target, None if weights is None else values, n=n)
    groups = rng.choice([-3, 7, 8, 100], n)
    labeled = np.flatnonzero(rng.random(n) < 0.9)
    result = ga.contract(G, Vector.from_coo(labeled, groups[labeled], size=n))

    expected = Counter()
    for u, v, value in zip(source, target, values.tolist(), strict=True):
        if u in labeled and v in labeled:
            a, b = groups[u].item(), groups[v].item()
            expected[a, b] += value
            if not G.is_directed() and a != b:
                expected[b, a] += value
    assert type(result) is cls
    assert list(result) == [-3, 7, 8, 100]
    assert _edges(result) == expected
    assert result.matrix.dtype == (float if weights == "floats" else int)


def test_contracting_in_two_steps_or_one():
    G = ga.Graph.from_coo([0, 0, 1, 2, 3, 4, 5], [1, 2, 3, 2, 4, 5, 0], [1, 2, 3, 4, 5, 6, 7])
    halves = ga.contract(
        ga.contract(G, Vector.from_dense([0, 0, 1, 1, 2, 2])), Vector.from_dense([0, 0, 1])
    )
    assert _edges(halves) == _edges(ga.contract(G, Vector.from_dense([0, 0, 0, 0, 1, 1])))


@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
def test_modularity_is_that_of_the_groups(cls):
    rng = np.random.default_rng(0)
    G = cls.from_coo(*rng.integers(0, 30, (2, 90)), rng.integers(1, 9, 90) / 4, n=30, dup_op="max")
    labels = Vector.from_dense(rng.integers(0, 5, 30))
    result = ga.contract(G, labels)
    each = Vector.from_dense(np.arange(len(result)))
    assert ga.modularity(result, each) == pytest.approx(ga.modularity(G, labels))


def test_an_undirected_result_is_symmetric_to_the_last_bit():
    """The two directions of an edge are sums of the same floats, whose order matters."""
    rng = np.random.default_rng(0)
    G = ga.Graph.from_coo(*rng.integers(0, 60, (2, 300)), rng.random(300), n=60, dup_op="max")
    result = ga.contract(G, Vector.from_dense(rng.integers(0, 6, 60))).matrix
    assert result.isequal(result.T.new())


def test_a_matrix_and_labels_that_are_missing_or_wrong():
    A = Matrix.from_coo([0, 1], [1, 2], [2.0, 3.0], nrows=3, ncols=3)
    assert _edges(ga.contract(A, Vector.from_dense([5, 5, 6]))) == {(5, 5): 2, (5, 6): 3}
    assert len(ga.contract(A, Vector(int, 3))) == 0
    for G in [Matrix(float, 0, 0), ga.Graph(Matrix("int8", 0, 0))]:
        assert len(ga.contract(G, Vector(int, 0))) == 0
    with pytest.raises(ValueError, match="has size 2"):
        ga.contract(A, Vector.from_dense([0, 1]))
    with pytest.raises(TypeError):
        ga.contract(A, [0, 0, 1])


def test_contracted_nodes_keeps_the_first_weight():
    A = Matrix.from_coo([0, 1, 1, 2], [2, 0, 2, 1], [5, 6, 7, 8], nrows=4, ncols=4)
    result = ga.contracted_nodes(A, 0, 1)
    assert type(result) is ga.DiGraph
    assert _edges(result) == {(0, 0): 6, (0, 2): 5, (2, 0): 8}
    assert _edges(ga.contracted_nodes(A, 0, 1, self_loops=False)) == {(0, 2): 5, (2, 0): 8}
    assert result.id_to_key == [0, 2, 3]
    with pytest.raises(ValueError, match="into itself"):
        ga.contracted_nodes(A, 1, 1)
    with pytest.raises(KeyError):
        ga.contracted_nodes(A, 0, 9)


def test_contracted_nodes_of_an_almost_complete_graph():
    """SuiteSparse:GraphBLAS 10.5 can crash to delete an edge of a graph that just became full."""
    A = Matrix.from_dense(1.0 - np.diag([1, 0, 0, 0]), missing_value=0)
    A.ss.config["sparsity_control"] = {"sparse", "full"}  # a bitmap has no changes that wait
    result = ga.contracted_nodes(A, 0, 3)
    assert _edges(result) == {(u, v): 1 for u in range(3) for v in range(3)}
    assert len(_edges(ga.contracted_nodes(A, 0, 3, self_loops=False))) == 9
