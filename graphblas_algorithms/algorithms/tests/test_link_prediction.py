from functools import partial

import graphblas as gb
import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, Vector

from graphblas_algorithms import DiGraph, Graph
from graphblas_algorithms.algorithms import link_prediction

KERNELS = [
    "jaccard_coefficient",
    "resource_allocation_index",
    "adamic_adar_index",
    "preferential_attachment",
    "common_neighbor_centrality",
]


WITHIN = Matrix.from_coo([0, 1, 0, 2, 3, 2], [1, 0, 2, 0, 2, 3], True, nrows=6, ncols=6)
COMMUNITY_SCORES = [
    partial(getattr(link_prediction, name), within=WITHIN)
    for name in (
        "cn_soundarajan_hopcroft",
        "ra_index_soundarajan_hopcroft",
        "within_inter_cluster",
    )
]


def _graph():
    """A self-loop, a node of degree 1 and an isolated node: ids 0 to 5."""
    G = nx.Graph([(0, 1), (1, 2), (2, 2), (0, 2), (3, 2)])
    G.add_nodes_from([4, 5])
    G.add_edge(4, 0)
    return Graph.from_networkx(G)


def _ids(values):
    return np.array(values, np.int64)


@pytest.mark.parametrize("name", KERNELS)
def test_one_node_against_many_is_the_same_as_pairs(name):
    """The masked product over pairs and the product of one row agree, repeats included."""
    G = _graph()
    kernel = getattr(link_prediction, name)
    v = _ids([0, 1, 2, 3, 4, 5, 3, 0])
    for u in range(6):
        row = kernel(G, u, v)
        pairs = kernel(G, np.full(len(v), u), v)
        np.testing.assert_allclose(row, pairs, rtol=1e-12)
        assert row.dtype == pairs.dtype


@pytest.mark.parametrize("cls", [Graph, DiGraph])
@pytest.mark.parametrize("density", [0.02, 0.1, 0.5, 1])
@pytest.mark.parametrize("n_pairs", [10, 1000])
@pytest.mark.parametrize("stored", ["by_row", "by_col"])
def test_many_pairs_of_a_dense_graph(cls, density, n_pairs, stored, monkeypatch):
    monkeypatch.setitem(gb.ss.config, "format", stored)
    rng = np.random.default_rng(5)
    n = 60
    dense = rng.random((n, n)) < density  # with self-loops
    if cls is Graph:
        dense |= dense.T
    G = cls(Matrix.from_dense(np.where(dense, 2.5, 0), missing_value=0))
    u, v = rng.integers(0, n, (2, n_pairs))
    either = (dense[u] | dense[v]).sum(axis=1)
    apart = dense & ~np.eye(n, dtype=bool)
    both = (apart[u] & apart[v]).sum(axis=1)
    scores = link_prediction.jaccard_coefficient(G, u, v)
    np.testing.assert_allclose(scores, both / np.maximum(either, 1), rtol=1e-15)
    for groups in [np.zeros(n, int), np.arange(n) % 2]:  # if dense, the first gives a bitmap
        within = link_prediction.edges_within(G, Vector.from_dense(groups))
        near = apart & (groups[:, None] == groups)
        scores = link_prediction.cn_soundarajan_hopcroft(G, u, v, within)
        np.testing.assert_array_equal(scores, both + (near[u] & near[v]).sum(axis=1))


@pytest.mark.parametrize("delta", [0, -1, np.nan])
def test_delta_is_above_0(delta):
    with pytest.raises(ValueError, match=f"delta must be above 0; got {delta}"):
        link_prediction.within_inter_cluster(_graph(), 0, 1, WITHIN, delta)


def test_repeated_and_reversed_pairs_are_scored_once_and_placed_back():
    G = _graph()
    u = _ids([2, 0, 2, 3, 0, 5, 2])
    v = _ids([0, 2, 0, 0, 3, 5, 2])
    rv = link_prediction.jaccard_coefficient(G, u, v)
    # N(0) = {1, 2, 4}, N(2) = {0, 1, 2, 3}, N(3) = {2}: shared neighbors exclude the pair
    np.testing.assert_array_equal(rv[:5], [1 / 5, 1 / 5, 1 / 5, 1 / 3, 1 / 3])
    assert rv[5] == 0  # no neighbors on either side
    assert rv[6] == 3 / 4  # N(2) without 2, over N(2)


@pytest.mark.parametrize("func", [*map(vars(link_prediction).get, KERNELS), *COMMUNITY_SCORES])
@pytest.mark.parametrize("labels", [range(5, -1, -1), "abcdef", [(0, i) for i in range(6)]])
def test_pairs_are_given_by_label(func, labels):
    G = _graph()
    H = Graph(G.matrix, id_to_key=labels)
    labels = list(labels)
    u, v = [0, 0, 1, 2, 3, 4], [2, 3, 3, 4, 5, 1]
    expected = func(G, u, v)
    assert len(set(expected.tolist())) > 1
    named = [[labels[i] for i in ids] for ids in (u, v)]
    np.testing.assert_array_equal(func(H, *named), expected)
    np.testing.assert_array_equal(func(H, *map(H.list_to_keys, (u, v))), expected)
    rows = Vector.from_coo([1, 3], True, size=6)
    np.testing.assert_array_equal(func(H, labels[0], rows), func(G, 0, [1, 3]))
    for i, j, score in zip(*named, expected.tolist(), strict=True):
        assert func(H, i, j) == score
        assert func(H, i, [j]).tolist() == func(H, [i], j).tolist() == [score]
    for pair in [("absent", [labels[0]]), ([labels[0]], ["absent"])]:
        with pytest.raises(KeyError, match="'absent' is not a node of the graph"):
            func(H, *pair)


def test_pairs_in_a_table():
    pd = pytest.importorskip("pandas")
    G = Graph(_graph().matrix, id_to_key="abcdef")
    df = pd.DataFrame({"u": ["a", "b"], "v": ["c", "d"]}, index=[7, 3])
    expected = link_prediction.jaccard_coefficient(G, ["a", "b"], ["c", "d"])
    assert link_prediction.jaccard_coefficient(G, df["u"], df["v"]).tolist() == expected.tolist()


def test_no_pairs():
    G = _graph()
    empty = _ids([])
    for name in KERNELS:
        rv = getattr(link_prediction, name)(G, empty, empty)
        assert rv.shape == (0,)
    assert link_prediction.common_neighbor_centrality(G, empty, empty, alpha=1).dtype == np.int64


def test_degrees_count_a_self_loop_twice():
    G = _graph()
    rv = link_prediction.preferential_attachment(G, 2, _ids([2, 3, 5]))
    np.testing.assert_array_equal(rv, [25, 5, 0])
    assert rv.dtype == np.int64


def test_a_common_neighbor_of_degree_one_is_inf_for_adamic_adar():
    G = _graph()
    # node 0's neighbors: 1 and 2 (degree 2 and 5) and 4 (degree 1)
    rv = link_prediction.adamic_adar_index(G, _ids([0, 1, 3]), _ids([0, 1, 3]))
    assert np.isinf(rv[0])
    assert np.isfinite(rv[1:]).all()


def test_common_neighbor_centrality_distances():
    G = _graph()
    n = len(G)
    u = _ids([3, 3, 3, 5, 4])
    v = _ids([1, 4, 2, 0, 3])
    rv = link_prediction.common_neighbor_centrality(G, u, v, alpha=0.5)
    # distances 2, 3, 1, none and 3; common neighbors 1, 0, 0, 0, 0
    np.testing.assert_array_equal(rv, [0.5 + 0.5 * n / 2, 0.5 * n / 3, 0.5 * n, 0.0, 0.5 * n / 3])
    weighted = Graph((G._A * 10).new())
    for one, many in [(u, v), (3, v[:3])]:
        expected = link_prediction.common_neighbor_centrality(G, one, many)
        got = link_prediction.common_neighbor_centrality(weighted, one, many)
        np.testing.assert_array_equal(got, expected)
    counts = link_prediction.common_neighbor_centrality(G, u, v, alpha=1)
    np.testing.assert_array_equal(counts, [1, 0, 0, 0, 0])
    assert counts.dtype == np.int64
