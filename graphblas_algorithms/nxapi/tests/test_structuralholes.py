import math

import networkx as nx
import numpy as np
import pytest

FUNCS = [nx.constraint, nx.effective_size]


@pytest.mark.parametrize("weight", [None, "weight"])
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("func", FUNCS)
def test_same_as_networkx(func, directed, weight):
    for seed in range(5):
        G = nx.gnp_random_graph(12, 0.05 + seed / 10, seed=seed, directed=directed)
        rng = np.random.default_rng(seed)
        for _, _, attrs in G.edges(data=True):
            attrs["weight"] = float(rng.integers(1, 9))
        # NetworkX normalizes the ties of each node as intended only if `nodes` is given, and then
        # takes a node with only incoming edges as isolated, so give it the undirected ties.
        ties = nx.Graph()
        ties.add_nodes_from(G)
        for u, v, w in G.edges(data=weight, default=1):
            ties.add_edge(u, v, weight=w + (ties[u][v]["weight"] if ties.has_edge(u, v) else 0))
        expected = func(ties, nodes=list(G), weight="weight", backend="networkx")
        result = func(G, weight=weight, backend="graphblas")
        assert result == pytest.approx(expected, nan_ok=True)
        some = {node: expected[node] for node in [7, 2, 5]}
        result = func(G, nodes=[7, 2, 5], weight=weight, backend="graphblas")
        assert result == pytest.approx(some, nan_ok=True)


@pytest.mark.parametrize("func", FUNCS)
def test_nodes_with_no_ties(func):
    G = nx.DiGraph([(0, 1), (2, 1), (3, 3)])
    G.add_node(4)
    nx.set_edge_attributes(G, {(0, 1): 1, (2, 1): 0, (3, 3): 5}, "weight")
    for nodes in [None, list(G)]:
        result = func(G, nodes=nodes, backend="graphblas")
        assert [node for node in G if math.isnan(result[node])] == [3, 4]
        # A weight of 0 is not a tie
        result = func(G, nodes=nodes, weight="weight", backend="graphblas")
        assert [node for node in G if math.isnan(result[node])] == [2, 3, 4]


@pytest.mark.parametrize("func", FUNCS)
def test_nodes_from_an_iterator(func):
    G = nx.path_graph(4)
    result = func(G, nodes=iter([0, 1]), backend="graphblas")
    assert result == pytest.approx(func(G, nodes=[0, 1]))


@pytest.mark.parametrize("func", FUNCS)
def test_errors(func):
    with pytest.raises(nx.NetworkXError, match="no nodes"):
        func(nx.Graph(), backend="graphblas")
    assert func(nx.Graph(), nodes=[], backend="graphblas") == {}
    with pytest.raises(KeyError):
        func(nx.path_graph(3), nodes=[0, 99], backend="graphblas")
    with pytest.raises(TypeError, match=r"For one node, give \[2\]"):
        func(nx.path_graph(3), nodes=2, backend="graphblas")


@pytest.mark.parametrize(("weight", "expected"), [(None, 2), ("weight", 7)])
def test_mutual_weight(weight, expected):
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 2), (1, 0, 5), (1, 2, 3)])
    mutual_weight = nx.algorithms.structuralholes.mutual_weight
    assert mutual_weight(G, 0, 1, weight, backend="graphblas") == expected
    for u, v in [(1, 2), (2, 1), (0, 2), (0, 0), ("absent", 0), (0, "absent")]:
        result = mutual_weight(G, u, v, weight, backend="graphblas")
        assert result == mutual_weight(G, u, v, weight, backend="networkx")
