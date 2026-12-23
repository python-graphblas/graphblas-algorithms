"""edge_bfs against NetworkX, which may take the edges of a level in another order."""

from collections import Counter

import networkx as nx
import pytest

from graphblas_algorithms.tests._graphs import native


@pytest.mark.parametrize("orientation", [None, "original", "reverse", "ignore"])
def test_edge_bfs(graphs, orientation):
    G, H = graphs
    nodes = list(G)
    for source in (None, nodes[0], [nodes[-1], "absent", nodes[0]], ["absent"]):
        got = list(nx.edge_bfs(H, source, orientation))
        want = list(nx.edge_bfs(G, source, orientation))
        directed = G.is_directed()
        key = (lambda e: e[:2]) if directed else (lambda e: frozenset(e[:2]))
        assert Counter(map(key, got)) == Counter(map(key, want))
        assert all(len(edge) == 2 + (orientation is not None) for edge in got)
        # An edge is crossed from a node already reached.
        reached = set(nodes if source is None else [source] if source in G else source)
        for tail, head, *how in got:
            near, far = (head, tail) if how == ["reverse"] else (tail, head)
            assert near in reached
            reached.add(far)
        if orientation in ("original", "reverse"):
            assert {tuple(how) for *_, how in got} <= {tuple(how) for *_, how in want}


def test_edge_bfs_refuses_an_orientation_of_a_directed_graph_only():
    for cls in (nx.Graph, nx.DiGraph):
        G = cls([(0, 1)])
        H = native(G)
        outcomes = []
        for graph in (G, H):
            try:
                outcomes.append(list(nx.edge_bfs(graph, 0, "sideways")))
            except nx.NetworkXError as e:
                outcomes.append(str(e))
        assert outcomes[0] == outcomes[1]
