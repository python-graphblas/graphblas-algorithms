import math

import networkx as nx
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.tests._graphs import native


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("weight", [None, "weight"])
def test_voronoi_cells(seed, weight):
    """Each node with a nearest center, whichever of them if there are several."""
    G = nx.gnp_random_graph(20, 0.08, seed=seed, directed=seed % 2 == 1)
    G.add_weighted_edges_from((u, v, u * v % 5) for u, v in [*G.edges])
    H = native(G, weight="weight")
    centers = {3, 8, 15}
    cells = nx.voronoi_cells(H, centers, weight=weight)
    expected = nx.voronoi_cells(G, centers, weight=weight)
    assert cells.keys() == expected.keys()
    assert cells.pop("unreachable", None) == expected.pop("unreachable", None)
    assert sorted(node for cell in cells.values() for node in cell) == sorted(
        node for cell in expected.values() for node in cell
    )
    far = {c: nx.single_source_dijkstra_path_length(G, c, weight=weight) for c in centers}
    for center, cell in cells.items():
        for node in cell:
            assert far[center][node] == min(far[c].get(node, math.inf) for c in centers)


def test_voronoi_cells_with_negative_weights():
    G = nx.DiGraph()
    G.add_weighted_edges_from([("a", "b", 4), ("b", "c", -3), ("d", "c", 2), ("c", "e", 1)])
    H = ga.DiGraph.from_networkx(G, weight="weight")
    assert nx.voronoi_cells(H, {"a", "d"}) == {"a": {"a", "b", "c", "e"}, "d": {"d"}}
    G.add_edge("e", "b", weight=1)
    with pytest.raises(ValueError, match="Contradictory paths found"):
        nx.voronoi_cells(ga.DiGraph.from_networkx(G, weight="weight"), {"a", "d"})


def test_voronoi_cells_errors():
    G = ga.Graph.from_networkx(nx.path_graph(3))
    with pytest.raises(ValueError, match="sources must not be empty"):
        nx.voronoi_cells(G, set())
    with pytest.raises(nx.NodeNotFound, match="Node 7 not found in graph"):
        nx.voronoi_cells(G, {7})
