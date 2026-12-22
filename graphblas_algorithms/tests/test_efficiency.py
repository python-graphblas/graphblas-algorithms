import networkx as nx
import pytest

from graphblas_algorithms import Graph
from graphblas_algorithms.interface import Dispatcher


@pytest.mark.parametrize(("u", "v"), [(0, "zz"), ("zz", 0), ("zz", "zz")])
def test_efficiency_of_a_missing_node(u, v):
    G = nx.path_graph(3)
    for efficiency, graph in [(nx.efficiency, G), (Dispatcher.efficiency, Graph.from_networkx(G))]:
        with pytest.raises(nx.NodeNotFound):
            efficiency(graph, u, v)
