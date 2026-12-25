import math

import networkx as nx
import numpy as np
import pytest
from networkx.algorithms.structuralholes import normalized_mutual_weight

import graphblas_algorithms as ga
from graphblas_algorithms.tests._graphs import native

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


@pytest.mark.parametrize("weight", [None, "weight"])
@pytest.mark.parametrize("directed", [False, True])
def test_pairs(directed, weight):
    """With self-loops, nodes without edges, edges both ways, and weights of 0."""
    for seed in range(5):
        rng = np.random.default_rng(seed)
        G = nx.DiGraph() if directed else nx.Graph()
        G.add_nodes_from("abcdefg")
        for u, v in rng.choice(list("abcdef"), (10, 2)).tolist():
            G.add_edge(u, v, weight=int(rng.integers(0, 5)))
        H = native(G)
        constraint = H.vector_to_dict(ga.constraint(H, weighted=weight is not None))
        assert 0 < len(constraint) < len(G)
        for u in G:
            for v in [*G, "absent"]:
                for func, args in [
                    (nx.local_constraint, ()),
                    (normalized_mutual_weight, ()),
                    (normalized_mutual_weight, (max,)),
                ]:
                    if args and not any(True for _ in nx.all_neighbors(G, u)):
                        continue  # there is no greatest of nothing
                    expected = func(G, u, v, *args, weight=weight, backend="networkx")
                    for graph, backend in [(H, None), (G, "graphblas")]:
                        result = func(graph, u, v, *args, weight=weight, backend=backend)
                        assert result == pytest.approx(expected, rel=1e-12)
            if u in constraint:
                tied = [
                    v for v in G if nx.algorithms.structuralholes.mutual_weight(H, u, v, weight)
                ]
                parts = [ga.local_constraint(H, u, v, weighted=weight is not None) for v in tied]
                assert sum(parts) == pytest.approx(constraint[u], rel=1e-12)


def test_pairs_errors():
    G = native(nx.DiGraph([("a", "b")]))
    for func in [nx.local_constraint, normalized_mutual_weight]:
        with pytest.raises(nx.NetworkXError, match="absent is not in the digraph"):
            func(G, "absent", "a")
    for pair in [("a", "absent"), ("absent", "a")]:
        with pytest.raises(KeyError, match="'absent' is not a node"):
            ga.local_constraint(G, *pair)
    with pytest.raises(ValueError, match="weights must not be negative"):
        ga.local_constraint(ga.Graph.from_coo([0], [1], -1), 0, 1)


def test_ties_are_added_up_exactly():
    """In 64 bits this sum of weights would wrap."""
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 2**62), (1, 0, 2**62), (0, 2, 2**62), (2, 0, 2**62)])
    assert normalized_mutual_weight(native(G), 0, 1, weight="weight") == 0.5
    assert nx.local_constraint(native(G), 0, 1, weight="weight") == 0.25


@pytest.mark.parametrize("unit", [1e-300, 1e-200, 1e-160, 1e160, 1e200, 1e300])
def test_the_unit_of_the_weights_does_not_matter(unit):
    """The product of two of these weights is out of a float's range."""
    G = nx.Graph([(0, 1), (1, 2), (0, 2), (2, 2)])
    nx.set_edge_attributes(G, unit, "weight")
    for u in G:
        for v in G:
            expected = nx.local_constraint(G, u, v, backend="networkx")
            assert ga.local_constraint(native(G), u, v) == pytest.approx(expected, rel=1e-12)
