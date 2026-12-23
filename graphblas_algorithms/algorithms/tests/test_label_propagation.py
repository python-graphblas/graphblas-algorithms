from collections import Counter

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, Vector, binary

import graphblas_algorithms as ga

TIES = ["random", "stay", "largest"]


@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
@pytest.mark.parametrize("weights", [None, [1, 2, 3], [0.1, 0.2, 0.3], [0, 1], [1.0, np.inf], [0]])
@pytest.mark.parametrize("ties", TIES)
def test_each_label_is_one_of_the_most_common_around_its_node(cls, weights, ties):
    for seed in range(12):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(1, 30))
        source, target = rng.integers(0, n, (2, int(rng.integers(0, 3 * n))))
        values = 1 if weights is None else rng.choice(weights, len(source))
        dup_op = None if weights is None else binary.min
        G = cls.from_coo(source, target, values, n=n, dup_op=dup_op)
        weighted = weights is not None
        label = ga.label_propagation(G, weighted=weighted, ties=ties, seed=seed)
        assert label.dtype == int
        label = label.to_dense().tolist()
        assert all(label.index(k) == k for k in label)  # the first node of the community
        votes = [Counter() for _ in range(n)]
        for u, v, weight in zip(*G.matrix.to_coo(), strict=True):
            for a, b in [(u, v), (v, u)] if G.is_directed() else [(u, v)]:
                votes[a][label[b]] += weight
        for node in range(n):
            if any(votes[node].values()):
                assert votes[node][label[node]] >= max(votes[node].values()) - 1e-9
            else:
                assert label[node] == node


@pytest.mark.parametrize("ties", TIES)
def test_two_groups_with_one_edge_between_them(ties):
    first = np.array(np.triu_indices(6, 1))
    source, target = np.hstack([first, first + 6, [[5], [6]]])
    G = ga.Graph.from_coo(source, target)
    for seed in range(5):
        labels = ga.label_propagation(G, ties=ties, seed=seed)
        assert labels.to_dense().tolist() == [0] * 6 + [6] * 6


def test_ties():
    G = ga.Graph.from_networkx(nx.convert_node_labels_to_integers(nx.grid_2d_graph(20, 20)))

    def count(ties, seed):
        label = ga.label_propagation(G, ties=ties, seed=seed)
        return len(np.unique(label.to_dense()))

    # Any of the equals makes about half as many communities on a grid as staying does
    assert max(count("random", seed) for seed in range(5)) < min(
        count("stay", seed) for seed in range(5)
    )
    assert ga.label_propagation(G, seed=1).isequal(ga.label_propagation(G, ties="random", seed=1))


def test_max_iter():
    G = ga.Graph.from_networkx(nx.gnm_random_graph(200, 500, seed=1))
    none, one, two, many, settled = (
        ga.label_propagation(G, max_iter=max_iter, seed=0) for max_iter in [0, 1, 2, 1000, None]
    )
    assert none.to_dense().tolist() == list(range(200))
    assert not one.isequal(none)
    assert not two.isequal(one)
    assert not settled.isequal(two)
    assert settled.isequal(many)


@pytest.mark.parametrize("ties", TIES)
def test_a_nan_weight_is_no_vote(ties):
    """With one, the labels of this graph never settled."""
    A = np.zeros((4, 4))
    for i, j in [(0, 3), (1, 2), (1, 3), (2, 3)]:
        A[i, j] = A[j, i] = 1
    want = ga.label_propagation(ga.Graph(Matrix.from_dense(A)), weighted=True, ties=ties, seed=0)
    A[[1, 2, 3], [1, 2, 3]] = np.nan
    G = ga.Graph(Matrix.from_dense(A))
    assert ga.label_propagation(G, weighted=True, ties=ties, seed=0).isequal(want)


@pytest.mark.parametrize("weighted", [True, False])
def test_self_loops(weighted):
    """The diagonal of a correlation matrix kept every node by itself."""
    A = np.kron(np.eye(2), np.full((5, 5), 0.6))
    A[0, 5] = A[5, 0] = 0.1
    G = ga.Graph(Matrix.from_dense(A, missing_value=0))
    np.fill_diagonal(A, 3)
    H = ga.Graph(Matrix.from_dense(A, missing_value=0))
    want = [0] * 5 + [5] * 5
    for graph in (G.without_self_loops(), G, H):
        labels = ga.label_propagation(graph, weighted=weighted, seed=0)
        assert labels.to_dense().tolist() == want
    labels = ga.label_propagation(H, weighted=weighted, self_loops=True, seed=0)
    assert labels.to_dense().tolist() == (list(range(10)) if weighted else want)


def test_the_seed():
    G = ga.Graph.from_networkx(nx.grid_2d_graph(10, 10))
    answer = ga.label_propagation(G, seed=7)
    assert ga.label_propagation(G, seed=np.random.default_rng(7)).isequal(answer)
    assert not ga.label_propagation(G, seed=8).isequal(answer)


def test_a_matrix_and_no_edges():
    A = Matrix.from_coo([0, 1], [1, 2], [9.0, 1.0], nrows=4, ncols=4)
    assert ga.label_propagation(A, seed=1).isequal(ga.label_propagation(ga.DiGraph(A), seed=1))
    assert ga.label_propagation(Matrix(float, 3, 3)).to_dense().tolist() == [0, 1, 2]
    assert ga.label_propagation(Matrix(float, 0, 0)).size == 0


def test_what_is_refused():
    A = Matrix.from_coo([0, 1], [1, 0], 1j)
    with pytest.raises(TypeError, match="not complex"):
        ga.label_propagation(A, weighted=True)
    assert ga.label_propagation(A).nvals == 2
    A = Matrix.from_coo([0, 1], [1, 0], [-1.0, -1.0])
    with pytest.raises(ValueError, match="weights must not be negative"):
        ga.label_propagation(A, weighted=True)
    assert len(set(ga.label_propagation(A).to_dense().tolist())) == 1
    with pytest.raises(ValueError, match="got 'first'"):
        ga.label_propagation(A, ties="first")


def test_a_negative_self_loop_matters_only_if_it_counts():
    G = ga.Graph(Matrix.from_coo([0, 0, 1], [0, 1, 0], [-1.0, 2.0, 2.0]))
    assert ga.label_propagation(G, weighted=True).to_dense().tolist() == [0, 0]
    with pytest.raises(ValueError, match="weights must not be negative"):
        ga.label_propagation(G, weighted=True, self_loops=True)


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
    with pytest.raises(ValueError, match="`S` has size 1, but the graph has"):
        ga.modularity(G, v[:1].new())


def test_modularity_of_one_community_is_zero():
    G = ga.Graph.from_networkx(nx.karate_club_graph())
    assert ga.modularity(G, Vector.from_dense(np.zeros(len(G), int))) == pytest.approx(0)


@pytest.mark.parametrize("weights", [[np.inf], [1, np.inf], [1e308, 1.5e308]])
@pytest.mark.parametrize("ties", TIES)
def test_labels_settle_where_sums_are_infinite(weights, ties):
    """Such sums are all equal, and with "random" the labels went on changing."""
    rng = np.random.default_rng(0)
    source, target = rng.integers(0, 200, (2, 2000))
    G = ga.Graph.from_coo(source, target, rng.choice(weights, 2000), n=200, dup_op=binary.first)
    some, more = (
        ga.label_propagation(G, weighted=True, ties=ties, max_iter=max_iter, seed=0)
        for max_iter in [100, 200]
    )
    assert some.isequal(more)


def test_an_infinite_weight_counts_more_than_all_others():
    G = ga.Graph.from_coo([0, 0, 0, 1, 1, 2], [1, 2, 3, 2, 3, 3], [np.inf, 9, 9, 9, 9, np.inf])
    for seed in range(5):
        labels = ga.label_propagation(G, weighted=True, seed=seed)
        assert labels.to_dense().tolist() == [0, 0, 2, 2]


def test_small_weights_count_beside_some_too_large_to_add_up():
    """Two groups of three, a node with a weak edge to each, and two pairs."""
    source, target = [1, 1, 2, 4, 4, 5, 0, 0, 7, 9], [2, 3, 3, 5, 6, 6, 1, 4, 8, 10]
    G = ga.Graph.from_coo(source, target, [1] * 6 + [1e-30, 3e-30, 1e308, 1e308])
    for seed in range(10):
        labels = ga.label_propagation(G, weighted=True, seed=seed)
        assert labels.to_dense().tolist() == [0, 1, 1, 1, 0, 0, 0, 7, 7, 9, 9]
