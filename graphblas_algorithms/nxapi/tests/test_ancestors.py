import networkx as nx
import pytest

from graphblas_algorithms.tests._approx import outcome
from graphblas_algorithms.tests._graphs import SMALL_DIGRAPHS


@pytest.mark.parametrize("graph", sorted(SMALL_DIGRAPHS))
def test_ancestors(graph):
    G = SMALL_DIGRAPHS[graph]()
    for t in G:
        assert nx.ancestors(G, t, backend="graphblas") == nx.ancestors(G, t)


@pytest.mark.parametrize("func", [nx.ancestors, nx.descendants])
@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
def test_an_absent_node(cls, func):
    theirs = outcome(func, cls([(0, 1)]), "absent")
    assert theirs[0] is nx.NetworkXError
    assert outcome(func, cls([(0, 1)]), "absent", backend="graphblas") == theirs
