"""Flows and cuts against NetworkX's, up to the limits of SciPy's 32-bit integers."""

from collections import Counter

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms import flow

INF = float("inf")
HALF = 2**30
CAPACITIES = {
    "small": [0, 1, 2, 3, 7, 20],
    "unlimited": [1, 2, 5, INF, INF],
    "odd": [3, 4.0, -2, float("nan"), 0, INF],
    "32 bits": [HALF - 1, HALF - 7, 5],
    "over 32 bits": [HALF + 3, 2 * HALF - 1, 2 * HALF, 2**61, 5, 1],
    "with a common factor": [x * 10**10 for x in (1, 10, 25, 40)],
}


def random_graphs(seed, capacities):
    """The same graph twice, NetworkX's and ours. Directed for an odd seed, ids out of order."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 11))
    G = nx.empty_graph(0, create_using=nx.DiGraph if seed % 2 else nx.Graph)
    names = [f"node {i}" for i in rng.permutation(n)]
    G.add_nodes_from(names)
    for u, v in rng.integers(0, n, (int(rng.integers(0, 4 * n)), 2)):
        G.add_edge(names[u], names[v], capacity=capacities[rng.integers(len(capacities))])
    order = [names[i] for i in rng.permutation(n)]
    edges = [(u, v, capacity) for u, v, capacity in G.edges(data="capacity")]
    source, target, values = zip(*edges, strict=True) if edges else ((), (), ())
    cls = ga.DiGraph if seed % 2 else ga.Graph
    return G, cls.from_edges(source, target, np.array(values), nodes=order, weight="capacity")


def check_flow(G, source, target, value, flow):
    """It is within the capacities of the NetworkX graph `G`, and nothing is lost on the way."""
    into = Counter()
    for u, row in flow.items():
        for v, amount in row.items():
            assert 0 < amount <= G.edges[u, v]["capacity"]
            assert u not in flow.get(v, ())
            into[v] += amount
            into[u] -= amount
    assert into.pop(target, 0) == value
    assert into.pop(source, 0) == -value
    assert not any(into.values())


@pytest.mark.parametrize("kind", CAPACITIES)
def test_against_networkx(kind):
    answers = Counter()
    for seed in range(60):
        G, H = random_graphs(seed, CAPACITIES[kind])
        source, target = list(G)[:2]
        try:
            expected = nx.minimum_cut(G, source, target)
        except nx.NetworkXUnbounded:
            for func in (ga.maximum_flow, ga.minimum_cut):
                with pytest.raises(ga.exceptions.Unbounded, match="without a limit"):
                    func(H, source, target)
            answers["unbounded"] += 1
            continue
        try:
            value, flow = ga.maximum_flow(H, source, target)
        except NotImplementedError as e:
            answers["too large" if "Divide all of them" in str(e) else str(e)] += 1
            continue
        assert (type(value), flow.dtype) == (int, "INT64")
        check_flow(G, source, target, value, H.matrix_to_dicts(flow))
        cut = ga.minimum_cut(H, source, target)
        assert (cut.value, H.vector_to_set(cut.source_side)) == (value, expected[1][0])
        assert cut.source_side.dtype == bool
        assert value == expected[0]
        answers["flow" if value else "none"] += 1
    assert answers["flow"] > 10
    assert ("unbounded" in answers) == (INF in CAPACITIES[kind])
    assert ("too large" in answers) == (kind == "over 32 bits")
    assert set(answers) <= {"flow", "none", "unbounded", "too large"}


def test_an_edge_and_its_opposite_fit_in_32_bits_together():
    """SciPy adds the two capacities, and gives a wrong flow without an error if that overflows."""
    capacity = 3 * 2**29
    rng = np.random.default_rng(0)
    refused = 0
    for _ in range(100):
        A = np.triu((rng.random((6, 6)) < 0.5) * rng.integers(capacity // 2, capacity, (6, 6)), 1)
        G = nx.from_numpy_array(A + A.T, edge_attr="capacity")
        try:
            value = ga.maximum_flow(ga.Graph.from_networkx(G, weight="capacity"), 0, 5).value
        except NotImplementedError:
            refused += 1
        else:
            assert value == nx.maximum_flow_value(G, 0, 5)
    assert 0 < refused < 100
    two_ways = "sasb", "atbt", [2 * HALF - 1, 2 * HALF - 1, 2 * HALF - 3, 2 * HALF - 3]
    with pytest.raises(NotImplementedError, match=r"up to 2.15e\+09. Divide"):
        ga.maximum_flow(ga.Graph.from_edges(*two_ways), "s", "t")
    assert ga.maximum_flow(ga.DiGraph.from_edges(*two_ways), "s", "t").value == 4 * HALF - 4


def test_sums_over_32_bits_where_the_flow_is_under():
    """SciPy finds 1610612723 here if it is given these capacities."""
    source, target = [0, 0, 0, 0, 1, 1, 2, 2, 4, 4], [1, 2, 3, 6, 2, 5, 3, 4, 5, 6]
    eighths = np.array([3, 2, 5, 1, 6, 7, 3, 4, 7, 6])
    less = np.array([4, 7, 8, 2, 1, 5, 0, 0, 5, 5])
    G = ga.Graph.from_coo(source, target, eighths * 2**28 - less)
    with pytest.raises(NotImplementedError, match="Divide all of them"):
        ga.maximum_flow(G, 0, 6)
    G = ga.Graph.from_coo(source, target, eighths * 2**28)
    assert ga.maximum_flow(G, 0, 6).value == 7 * 2**28


def test_the_edges_of_the_cut():
    """Those that `edge_boundary` gives for the source's side, whichever way they were written."""
    capacities = [9, 4, 3, 5, 7]
    source, target = [
        "spring",
        "spring",
        "mill",
        "mill",
        "farm",
    ], ["mill", "farm", "farm", "town", "town"]
    turned = ["spring", "spring", "mill", "town", "farm"], ["mill", "farm", "farm", "mill", "town"]
    for G in (
        ga.DiGraph.from_edges(source, target, capacities),
        ga.Graph.from_edges(*turned, capacities),
    ):
        value, side = ga.minimum_cut(G, "spring", "town")
        cut = ga.edge_boundary(G, side)
        assert G.matrix_to_dicts(cut) == {"mill": {"town": 1}, "farm": {"town": 1}}
        assert G.matrix.dup(mask=cut.S).reduce_scalar().get() == value == 12
        assert ga.cut_size(G, side, weighted=True) == value


def test_a_large_capacity_where_little_can_flow():
    for large in (2**40, 2**62, 1e300, INF):
        G = ga.DiGraph.from_edges("saab", "abct", [5, large, large, 7])
        assert ga.maximum_flow(G, "s", "t").value == 5
        value, side = ga.minimum_cut(G, "s", "t")
        assert (value, G.vector_to_set(side)) == (5, {"s", "c"})


def test_a_fraction():
    G = ga.DiGraph.from_edges("sa", "at", [1, 0.25])
    for func in (ga.maximum_flow, ga.minimum_cut):
        with pytest.raises(NotImplementedError, match=r"a capacity is 0\.25\. Multiply"):
            func(G, "s", "t")
    assert ga.maximum_flow(ga.DiGraph(G.matrix * 4), 0, 2).value == 1


def test_the_other_inputs():
    A = Matrix.from_coo([0, 0, 1, 2, 3], [1, 2, 3, 3, 3], [2, 3, 9, 1, 8])
    value, flow = ga.maximum_flow(A, 0, 3)
    assert value == 3
    assert flow.isequal(Matrix.from_coo([0, 0, 1, 2], [1, 2, 3, 3], [2, 1, 2, 1], nrows=4, ncols=4))
    assert ga.maximum_flow(A.T, 3, 0).value == 3
    value, side = ga.minimum_cut(A, 3, 0)
    assert (value, side.to_dict()) == (0, {1: True, 2: True, 3: True})
    for G in (ga.DiGraph(A, weight=None), ga.Graph.from_coo([0, 0, 1, 2], [1, 2, 3, 3])):
        assert ga.maximum_flow(G, 0, 3).value == 2  # each edge carries 1
    with pytest.raises(ValueError, match="source and target are the same node: 1"):
        ga.maximum_flow(A, 1, 1)
    with pytest.raises(KeyError, match="7 is not a node"):
        ga.minimum_cut(A, 0, 7)
    with pytest.raises(TypeError, match="real numbers"):
        ga.maximum_flow(Matrix.from_coo([0], [1], [2j], nrows=2, ncols=2), 0, 1)


@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
def test_it_searches_from_the_end_with_less_capacity(monkeypatch, cls):
    """That can be many times faster, and does not show in the answer."""
    import scipy as sp

    starts = []
    solve = sp.sparse.csgraph.maximum_flow
    monkeypatch.setattr(
        sp.sparse.csgraph,
        "maximum_flow",
        lambda A, start, end: starts.append(start) or solve(A, start, end),
    )
    G = cls.from_coo([0, 0, 1, 2], [1, 2, 3, 3], [5, 5, 2, 1])
    H = cls.from_coo([3, 3, 1, 2], [1, 2, 0, 0], [2, 1, 5, 5])
    for graph, source, target in ((G, 0, 3), (H, 3, 0)):
        value, flow = ga.maximum_flow(graph, source, target)
        assert value == 3
        assert flow[source, 1].new() == 2
        assert flow[2, target].new() == 1
        side = ga.minimum_cut(graph, source, target).source_side
        assert set(side) == ({0, 1, 2} if source == 0 else {3})
    assert starts == [3] * 4


def test_neighbors_get_numbers_near_each_other():
    k = 30
    grid = np.arange(k * k).reshape(k, k)
    # Two grids and some nodes without edges, all numbered at random
    tails = np.concatenate([grid[1:].ravel(), grid[:, 1:].ravel()])
    heads = np.concatenate([grid[:-1].ravel(), grid[:, :-1].ravel()])
    n = 2 * k * k + 7
    names = np.random.default_rng(0).permutation(n)
    tails, heads = names[np.append(tails, tails + k * k)], names[np.append(heads, heads + k * k)]
    number = flow._numbers_by_place(tails, heads, n)
    assert sorted(number.tolist()) == list(range(n))
    assert abs(number[tails] - number[heads]).max() < 8 * k
    assert flow._numbers_by_place(tails[:0], heads[:0], 0).size == 0
