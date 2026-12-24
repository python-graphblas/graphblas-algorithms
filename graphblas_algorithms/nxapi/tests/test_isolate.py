"""`is_isolate` for a node the graph does not have, as NetworkX answers it.

NetworkX's `is_isolate` is `G.degree(n) == 0`, and `G.degree` reads anything that is not a
node as an nbunch: an iterable gives a degree view, which is never 0, and a non-iterable or an
unhashable member raises NetworkXError.
"""

import networkx as nx
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.tests._approx import outcome
from graphblas_algorithms.tests._graphs import native

GRAPHS = {
    "null graph": nx.Graph,
    "path": lambda: nx.path_graph(3),
    "with isolates": lambda: nx.Graph({0: [], 1: [2]}),
}


@pytest.mark.parametrize("graph", sorted(GRAPHS))
@pytest.mark.parametrize(
    "n",
    [99, "absent", (7, 7), frozenset({5}), [0, 1], [[1]], 0, 1],
    ids=["absent", "a string", "a tuple", "a frozenset", "a list of nodes", "unhashable", "0", "1"],
)
def test_is_isolate_matches_networkx(graph, n):
    G = GRAPHS[graph]()
    assert outcome(nx.is_isolate, G, n, backend="graphblas") == outcome(nx.is_isolate, G, n)


def test_isolates_is_an_iterator():
    result = nx.isolates(nx.Graph({5: [], 3: [], 0: [1]}), backend="graphblas")
    first = next(result)
    assert {first, *result} == {3, 5}


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
def test_isolates_have_no_edge_in_or_out(cls):
    G = cls([(0, 1), (3, 3)])
    G.add_nodes_from([2, 4])
    H = native(G)
    assert [node for node in G if ga.is_isolate(H, node)] == [2, 4]
    assert H.vector_to_set(ga.isolates(H)) == {2, 4}
    assert ga.number_of_isolates(H) == 2
