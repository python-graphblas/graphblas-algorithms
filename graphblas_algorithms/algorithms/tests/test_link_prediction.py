import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms import Graph
from graphblas_algorithms.algorithms import link_prediction

KERNELS = [
    "jaccard_coefficient",
    "resource_allocation_index",
    "adamic_adar_index",
    "preferential_attachment",
    "common_neighbor_centrality",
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


def test_repeated_and_reversed_pairs_are_scored_once_and_placed_back():
    G = _graph()
    u = _ids([2, 0, 2, 3, 0, 5, 2])
    v = _ids([0, 2, 0, 0, 3, 5, 2])
    rv = link_prediction.jaccard_coefficient(G, u, v)
    # N(0) = {1, 2, 4}, N(2) = {0, 1, 2, 3}, N(3) = {2}: shared neighbors exclude the pair
    np.testing.assert_array_equal(rv[:5], [1 / 5, 1 / 5, 1 / 5, 1 / 3, 1 / 3])
    assert np.isnan(rv[5])  # no neighbors on either side
    assert rv[6] == 3 / 4  # N(2) without 2, over N(2)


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


def test_adamic_adar_weights_are_one_over_the_log_of_the_degree():
    """Within 1e-12 of NetworkX's `1 / math.log(degree)`; inf at degree 1, with no warning."""
    import math
    import warnings

    G = nx.star_graph(5)  # degrees 5 and 1
    G.add_edges_from((i, j) for i in range(6, 40) for j in range(i + 1, i + 1 + i % 7))
    G = Graph.from_networkx(G)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        weights = link_prediction._neighbor_weights(G, "adamic_adar")
    ids, values = weights.to_coo()
    degrees = link_prediction._degrees(G)[ids]
    assert set(degrees.tolist()) >= {1, 2, 5}
    for degree, value in zip(degrees.tolist(), values.tolist(), strict=True):
        if degree == 1:
            assert value == np.inf
        else:
            assert value == pytest.approx(1 / math.log(degree), rel=1e-12)


def test_common_neighbor_centrality_distances():
    G = _graph()
    n = len(G)
    u = _ids([3, 3, 3, 5, 4])
    v = _ids([1, 4, 2, 0, 3])
    rv = link_prediction.common_neighbor_centrality(G, u, v, alpha=0.5)
    # distances 2, 3, 1, none and 3; common neighbors 1, 0, 0, 0, 0
    np.testing.assert_array_equal(rv, [0.5 + 0.5 * n / 2, 0.5 * n / 3, 0.5 * n, 0.0, 0.5 * n / 3])
    counts = link_prediction.common_neighbor_centrality(G, u, v, alpha=1)
    np.testing.assert_array_equal(counts, [1, 0, 0, 0, 0])
    assert counts.dtype == np.int64
