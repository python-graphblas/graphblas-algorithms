from itertools import permutations

import networkx as nx
import pytest


def test_every_triad():
    arcs = list(permutations(range(3), 2))
    for code in range(2 ** len(arcs)):
        G = nx.empty_graph(3, create_using=nx.DiGraph)
        G.add_edges_from(arc for bit, arc in enumerate(arcs) if code >> bit & 1)
        census = nx.triadic_census(G, backend="graphblas")
        assert census == nx.triadic_census(G, backend="networkx")
        assert census[nx.triad_type(G)] == 1


@pytest.mark.parametrize("seed", range(10))
def test_triadic_census(seed):
    G = nx.gnp_random_graph(15, 0.1 + seed / 20, seed=seed, directed=True)
    G.add_edges_from([(v, u) for u, v in G.edges if (u + v) % 3 == 0])
    looped = G.copy()
    looped.add_edges_from((v, v) for v in range(5))  # these do not count
    for nodelist in [None, [], [3], range(3, 9), list(G)]:
        expected = nx.triadic_census(G, nodelist, backend="networkx")
        assert nx.triadic_census(looped, nodelist, backend="graphblas") == expected


def test_triadic_census_errors():
    G = nx.DiGraph([(0, 1)])
    for nodelist in [[0, 0], [0, 99]]:
        with pytest.raises(ValueError, match="duplicate nodes or nodes not in G"):
            nx.triadic_census(G, nodelist, backend="graphblas")
    with pytest.raises(nx.NetworkXNotImplemented, match="undirected"):
        nx.triadic_census(nx.Graph(), backend="graphblas")
