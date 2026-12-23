import networkx as nx
import pytest

from graphblas_algorithms.tests._graphs import SMALL_DIGRAPHS


@pytest.mark.parametrize("graph", sorted(SMALL_DIGRAPHS))
def test_ancestors(graph):
    G = SMALL_DIGRAPHS[graph]()
    for t in G:
        assert nx.ancestors(G, t, backend="graphblas") == nx.ancestors(G, t)
