import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms import DiGraph

LEVELS, DIFFERENCES = nx.trophic_levels, nx.trophic_differences
INCOHERENCE = nx.trophic_incoherence_parameter


def _web(seed, least=0.1):
    """With self-loops, cycles, weights and names that are not in order."""
    rng = np.random.default_rng(seed)
    G = nx.gnp_random_graph(25, 0.08, seed=seed, directed=True)
    G.remove_edges_from([(u, v) for u, v in G.edges if v < 5])
    G.add_edges_from((int(rng.integers(0, v)), v) for v in range(5, 25))
    G.add_edge(9, 9)
    for *_, data in G.edges(data=True):
        data["w"] = float(rng.uniform(least, 3))
    return nx.relabel_nodes(G, {node: f"n{node * 7 % 31}" for node in G})


@pytest.mark.parametrize("weight", [None, "w"])
@pytest.mark.parametrize("least", [0.1, -1])  # NetworkX has a number for negative weights too
def test_against_networkx(weight, least):
    for seed in range(5):
        G = _web(seed, least)
        for H in [G, DiGraph.from_networkx(G, weight=weight)]:
            for func in [LEVELS, DIFFERENCES]:
                expected = func(G, weight=weight, backend="networkx")
                got = func(H, weight=weight, backend="graphblas")
                assert got == pytest.approx(expected, rel=1e-8, abs=1e-8)
            for cannibalism in [False, True]:
                kwargs = {"weight": weight, "cannibalism": cannibalism}
                expected = INCOHERENCE(G, **kwargs, backend="networkx")
                got = INCOHERENCE(H, **kwargs, backend="graphblas")
                assert got == pytest.approx(expected, rel=1e-8, abs=1e-8)


NOT_ANY = nx.cycle_graph(3, create_using=nx.DiGraph)
NOT_ALL = nx.DiGraph([(0, 1), (2, 3), (3, 2)])
LOOP = nx.DiGraph([(0, 0), (1, 2), (2, 1)])  # without cannibalism, 0 is a node to start from


@pytest.mark.parametrize("G", [nx.DiGraph(), NOT_ANY, NOT_ALL, LOOP])
@pytest.mark.parametrize("func", [LEVELS, DIFFERENCES, INCOHERENCE])
def test_the_same_errors(func, G):
    errors = []
    for backend in ["networkx", "graphblas"]:
        with pytest.raises(nx.NetworkXError) as info:
            func(G, backend=backend)
        errors.append(str(info.value))
    assert errors[0] == errors[1]


def test_negative_weights():
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 2, 1), (1, 2, -1), (2, 3, 1)])  # their sum is 0
    assert LEVELS(G, backend="graphblas") == {0: 1, 1: 1, 2: 1, 3: 2}  # an error in NetworkX
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 1), (0, 2, -1.5e308), (1, 2, -1.5e308)])  # out of range
    assert LEVELS(G, backend="graphblas") == pytest.approx({0: 1, 1: 2, 2: 2.5})


def test_negative_weights_without_an_answer():
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 1), (1, 1, 1), (2, 1, -1), (0, 2, 1)])
    G.add_weighted_edges_from([(0, 3, -1), (3, 3, 1), (1, 3, 1)])
    with pytest.raises(nx.NetworkXError, match="every node has a path from a basal node"):
        LEVELS(G, backend="graphblas")


@pytest.mark.parametrize("G", [nx.empty_graph(2, nx.DiGraph), nx.DiGraph([(0, 0)])])
def test_incoherence_without_edges(G):
    assert np.isnan(INCOHERENCE(G, backend="networkx"))
    assert np.isnan(INCOHERENCE(G, backend="graphblas"))
