from collections import Counter

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, Vector, binary

import graphblas_algorithms as ga


def _follow(A, rounds):
    """The rounds in plain Python, on a list of `{neighbor: weight}`."""
    label = list(range(len(A)))
    for _ in range(rounds):
        new = []
        for node, neighbors in enumerate(A):
            votes = Counter()
            for neighbor, weight in neighbors.items():
                votes[label[neighbor]] += weight
            most = max(votes.values(), default=None)
            new.append(min((k for k, v in votes.items() if v == most), default=label[node]))
        label = new
    return label


@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("max_iter", [0, 1, 2, 7])
@pytest.mark.parametrize("seed", range(3))
def test_every_node_follows_most_of_its_neighbors(cls, weighted, max_iter, seed):
    n = 40
    rng = np.random.default_rng(seed)
    source, target = rng.integers(0, n, (2, 90))  # with self-loops and nodes without neighbors
    G = cls.from_coo(source, target, rng.integers(1, 9, 90) / 4, n=n, dup_op=binary.min)
    A = [{} for _ in range(n)]
    for u, v, weight in zip(*G.matrix.to_coo(), strict=True):
        if u != v:
            for a, b in [(u, v), (v, u)] if G.is_directed() else [(u, v)]:
                A[a][b] = A[a].get(b, 0) + (weight if weighted else 1)
    labels = ga.label_propagation(G, weighted=weighted, max_iter=max_iter)
    assert labels.dtype == int
    assert labels.to_dense().tolist() == _follow(A, max_iter)


def test_two_groups_with_one_edge_between_them():
    first = np.array(np.triu_indices(6, 1))
    source, target = np.hstack([first, first + 6, [[5], [6]]])
    labels = ga.label_propagation(ga.Graph.from_coo(source, target))
    assert labels.to_dense().tolist() == [0] * 6 + [6] * 6


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize("weighted", [False, True])
def test_modularity_takes_the_labels(cls, weighted):
    H = nx.gnm_random_graph(30, 90, seed=1, directed=cls is nx.DiGraph)
    for i, (_, _, data) in enumerate(H.edges(data=True)):
        data["weight"] = i % 4 + 1
    label = [node % 5 * 10 for node in H]  # numbers with gaps
    groups = [{node for node in H if label[node] == k} for k in sorted(set(label))]
    expected = nx.community.modularity(H, groups, weight="weight" if weighted else None)
    G = (ga.DiGraph if H.is_directed() else ga.Graph).from_networkx(H, weight="weight")
    v = Vector.from_dense(np.array(label))
    assert ga.modularity(G, v, weighted=weighted) == pytest.approx(expected)
    v = v.select("!=", 0).new()
    with pytest.raises(ValueError, match="6 nodes have no community"):
        ga.modularity(G, v)


def test_modularity_of_one_community_is_zero():
    G = ga.Graph.from_networkx(nx.karate_club_graph())
    labels = ga.label_propagation(G)
    assert set(labels.to_dense().tolist()) == {0}
    assert ga.modularity(G, labels) == pytest.approx(0)


def test_two_nodes_swap_for_ever():
    G = ga.Graph.from_coo([0], [1])
    assert ga.label_propagation(G, max_iter=10).to_dense().tolist() == [0, 1]
    assert ga.label_propagation(G, max_iter=11).to_dense().tolist() == [1, 0]


def test_a_matrix_and_no_edges():
    A = Matrix.from_coo([0, 1], [1, 2], [9.0, 1.0], nrows=4, ncols=4)
    assert ga.label_propagation(A).isequal(ga.label_propagation(ga.DiGraph(A)))
    assert ga.label_propagation(Matrix(float, 3, 3)).to_dense().tolist() == [0, 1, 2]
    assert ga.label_propagation(Matrix(float, 0, 0)).size == 0


def test_complex_weights_have_no_order():
    A = Matrix.from_coo([0, 1], [1, 0], 1j)
    with pytest.raises(TypeError, match="not complex"):
        ga.label_propagation(A, weighted=True)
    assert ga.label_propagation(A).nvals == 2
