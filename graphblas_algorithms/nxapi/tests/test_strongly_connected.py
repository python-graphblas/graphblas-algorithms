import math

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms import exceptions

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")


def random_digraph(seed):
    """Self-loops, isolated nodes, edges both ways, and ids that do not follow the node order."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 30))
    G = nx.DiGraph()
    G.add_nodes_from(rng.permutation(n).tolist())
    for u, v in rng.integers(0, n, (int(rng.integers(0, 3 * n)), 2)).tolist():
        G.add_edge(u, v, weight=int(rng.integers(1, 9)))
    if seed % 3 == 0:
        nx.add_path(G, range(n), weight=2)
    if seed % 4 == 0:
        nx.add_cycle(G, range(n), weight=1.5)
    return G


def sets(components):
    return {frozenset(component) for component in components}


@pytest.mark.parametrize("seed", range(60))
def test_random_digraphs(seed):
    G = random_digraph(seed)
    H = ga.DiGraph.from_networkx(G, weight="weight")
    expected = list(nx.strongly_connected_components(G))
    for func in (nx.strongly_connected_components, nx.kosaraju_strongly_connected_components):
        components = list(func(H))
        assert len(components) == len(expected)
        assert sets(components) == sets(expected)
    attracting = list(nx.attracting_components(H))
    assert len(attracting) == nx.number_attracting_components(H)
    assert sets(attracting) == sets(nx.attracting_components(G))
    assert nx.number_strongly_connected_components(H) == len(expected)
    for func in (nx.is_strongly_connected, nx.is_attracting_component, nx.is_semiconnected):
        assert func(H) is func(G)
    if len(expected) == 1:
        assert nx.is_aperiodic(H) is nx.is_aperiodic(G)
    else:
        with pytest.raises(nx.NetworkXError, match="not strongly connected"):
            nx.is_aperiodic(H)
    if G.size():
        for weight in (None, "weight"):
            assert nx.flow_hierarchy(H, weight) == pytest.approx(nx.flow_hierarchy(G, weight))


@pytest.mark.parametrize("seed", range(20))
def test_condensation(seed):
    G = random_digraph(seed)
    H = ga.DiGraph.from_networkx(G)
    expected = nx.condensation(G)
    C, component = ga.algorithms.condensation(H)
    number = H.vector_to_nodemap(component)
    # The numbers may differ from NetworkX's, so match the components by a member.
    same = {expected.graph["mapping"][node]: number[node] for node in G}
    assert sorted(same.values()) == list(range(C.nrows))
    assert all(same[expected.graph["mapping"][node]] == number[node] for node in G)
    rows, cols, counts = C.to_coo()
    edges = set(zip(rows.tolist(), cols.tolist(), strict=True))
    assert edges == {(same[u], same[v]) for u, v in expected.edges}
    assert counts.sum() == sum(number[u] != number[v] for u, v in G.edges)


@pytest.mark.parametrize("seed", range(20))
def test_condensation_as_a_graph(seed):
    G = random_digraph(seed)
    H = ga.DiGraph.from_networkx(G, weight="weight")
    # Given the components, the numbers are theirs, and everything is NetworkX's.
    scc = list(nx.strongly_connected_components(G))
    assert nx.utils.graphs_equal(nx.condensation(H, scc).to_networkx(), nx.condensation(G, scc))
    C = nx.condensation(H).to_networkx()
    scc = [C.nodes[i]["members"] for i in range(len(C))]
    assert nx.utils.graphs_equal(C, nx.condensation(G, scc))
    with pytest.raises(KeyError):
        nx.condensation(H, scc[1:])


@pytest.mark.parametrize("lengths", [(3,), (4, 6), (4, 6, 9), (1,), (2, 2)])
def test_period(lengths):
    """Cycles that share one node: the period is the greatest divisor of all their lengths."""
    G = nx.DiGraph()
    for i, length in enumerate(lengths):
        nx.add_cycle(G, [0, *((i, j) for j in range(1, length))])
    H = ga.DiGraph.from_networkx(G)
    assert nx.is_aperiodic(H) is (math.gcd(*lengths) == 1)


def test_the_null_graph():
    G = ga.DiGraph.from_networkx(nx.DiGraph())
    assert list(nx.strongly_connected_components(G)) == list(nx.attracting_components(G)) == []
    assert nx.number_strongly_connected_components(G) == nx.number_attracting_components(G) == 0
    assert nx.is_attracting_component(G) is False
    for func in (nx.is_strongly_connected, nx.is_semiconnected, nx.is_aperiodic):
        with pytest.raises(nx.NetworkXPointlessConcept):
            func(G)
    with pytest.raises(nx.NetworkXError, match="empty"):
        nx.flow_hierarchy(G)
    C, component = ga.algorithms.condensation(G)
    assert C.shape == (0, 0)
    assert component.size == 0


def test_undirected_graphs():
    G = ga.Graph.from_networkx(nx.path_graph(3))
    for func in (nx.is_strongly_connected, nx.is_semiconnected, nx.number_attracting_components):
        with pytest.raises(nx.NetworkXNotImplemented):
            func(G)
    for func in (nx.flow_hierarchy, nx.is_aperiodic):
        with pytest.raises(nx.NetworkXException):
            func(G)


def test_flow_hierarchy_weights():
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 1.0), (1, 0, -0.5), (1, 2, 2.0)])
    H = ga.DiGraph.from_networkx(G, weight="weight")
    assert nx.flow_hierarchy(H, "weight") == pytest.approx(0.8)
    large = nx.DiGraph()
    large.add_weighted_edges_from([(0, 1, 2**62), (1, 0, 2**62), (1, 2, 2**62)])
    large = ga.DiGraph.from_networkx(large, weight="weight")
    assert nx.flow_hierarchy(large, "weight") == pytest.approx(1 / 3)
    G[1][2]["weight"] = -0.5
    with pytest.raises(ZeroDivisionError):
        nx.flow_hierarchy(ga.DiGraph.from_networkx(G, weight="weight"), "weight")
    with pytest.raises(exceptions.EmptyGraphError):
        ga.algorithms.flow_hierarchy(ga.DiGraph.from_networkx(nx.empty_graph(2, nx.DiGraph)))


def test_kosaraju_source():
    G = ga.DiGraph.from_networkx(nx.path_graph(3, create_using=nx.DiGraph))
    for source in [0, False]:  # which are the same node
        with pytest.raises(NotImplementedError):
            list(nx.kosaraju_strongly_connected_components(G, source=source))
