"""`is_isolate` for a node the graph does not have, as NetworkX answers it.

NetworkX's `is_isolate` is `G.degree(n) == 0`, and `G.degree` reads anything that is not a
node as an nbunch: an iterable gives a degree view, which is never 0, and a non-iterable or an
unhashable member raises NetworkXError.
"""

import networkx as nx
import pytest


def outcome(G, n, **kwargs):
    try:
        return nx.is_isolate(G, n, **kwargs)
    except nx.NetworkXError as exc:
        return f"NetworkXError: {exc}"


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
    assert outcome(G, n, backend="graphblas") == outcome(G, n)


ISOLATE_GRAPHS = {
    "isolates out of order": lambda: nx.Graph({5: [], 3: [], 0: [1], 1: [0], 9: [], 2: []}),
    "string nodes": lambda: nx.Graph({"b": [], "a": ["c"], "c": ["a"], "z": []}),
    "directed": lambda: nx.DiGraph({4: [], 1: [2], 2: [], 0: []}),
    "no isolates": lambda: nx.path_graph(4),
    "null graph": nx.Graph,
}


@pytest.mark.parametrize("graph", sorted(ISOLATE_GRAPHS))
def test_isolates_is_an_iterator_of_networkxs_nodes(graph):
    G = ISOLATE_GRAPHS[graph]()
    expected = list(nx.isolates(G))
    result = nx.isolates(G, backend="graphblas")
    assert iter(result) is result
    # The order of the isolates is not part of the answer.
    assert sorted(result, key=repr) == sorted(expected, key=repr)


def test_isolates_next():
    G = nx.Graph({5: [], 3: [], 0: [1], 1: [0], 9: []})
    expected = set(nx.isolates(G))
    assert next(nx.isolates(G, backend="graphblas")) in expected


def test_isolates_empty_result_is_exhausted_iterator():
    G = nx.path_graph(3)
    result = nx.isolates(G, backend="graphblas")
    assert iter(result) is result
    with pytest.raises(StopIteration):
        next(result)
    assert list(result) == []
