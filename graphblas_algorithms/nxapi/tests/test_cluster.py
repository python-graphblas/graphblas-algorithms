import networkx as nx
import pytest

from graphblas_algorithms import DiGraph, nxapi


def test_directed():
    # XXX" is transitivity supposed to work on directed graphs like this?
    G = nx.complete_graph(5, create_using=nx.DiGraph())
    G.remove_edge(1, 2)
    G.remove_edge(2, 3)
    G.add_node(5)
    G2 = DiGraph.from_networkx(G)
    expected = nx.transitivity(G)
    result = nxapi.transitivity(G2)
    assert expected == result
    # clustering
    expected = nx.clustering(G)
    result = nxapi.clustering(G2)
    assert result == expected
    expected = nx.clustering(G, [0, 1, 2])
    result = nxapi.clustering(G2, [0, 1, 2])
    assert result == expected
    for i in range(6):
        assert nx.clustering(G, i) == nxapi.clustering(G2, i)
    # average_clustering
    expected = nx.average_clustering(G)
    result = nxapi.average_clustering(G2)
    assert result == expected
    expected = nx.average_clustering(G, [0, 1, 2])
    result = nxapi.average_clustering(G2, [0, 1, 2])
    assert result == expected
    expected = nx.average_clustering(G, count_zeros=False)
    result = nxapi.average_clustering(G2, count_zeros=False)
    assert result == expected


def _plus_nodes(G, *nodes):
    G.add_nodes_from(nodes)
    return G


def _counts(result):
    return {node: dict(count) for node, count in result.items()}


@pytest.mark.parametrize(
    "make",
    [
        nx.Graph,
        lambda: nx.empty_graph(1),
        lambda: nx.empty_graph(2),
        lambda: _plus_nodes(nx.path_graph(3), 9),
        lambda: _plus_nodes(nx.complete_graph(3), 9),
    ],
    ids=[
        "null",
        "one node",
        "two nodes",
        "path and an isolated node",
        "triangle and an isolated node",
    ],
)
def test_generalized_degree_lists_every_node(make):
    """A node with no neighbours is listed, with an empty count."""
    got = nx.generalized_degree(make(), backend="graphblas")
    assert _counts(got) == _counts(nx.generalized_degree(make()))


def test_generalized_degree_of_one_node_is_keyed_by_triangle_count():
    def make():
        return nx.Graph([("a", "b"), ("b", "c"), ("c", "a"), ("c", "d")])

    for node in make():
        got = nx.generalized_degree(make(), node, backend="graphblas")
        assert dict(got) == dict(nx.generalized_degree(make(), node))


def test_generalized_degree_lists_every_requested_node():
    G = _plus_nodes(nx.complete_graph(3), 9)
    got = nx.generalized_degree(G, iter([0, 9]), backend="graphblas")
    assert _counts(got) == {0: {1: 2}, 9: {}}


def _outcome(func, *args, **kwargs):
    """The answer as plain dicts, or the exception's type and message."""
    try:
        rv = func(*args, **kwargs)
    except Exception as exc:
        return type(exc), str(exc)
    if not hasattr(rv, "keys"):
        return rv
    return {k: dict(v) if hasattr(v, "keys") else v for k, v in rv.items()}


def _same(got, want):
    """Equal in shape and in every int, node and exception; floats to a relative 1e-12."""
    if isinstance(got, dict) and isinstance(want, dict):
        return got.keys() == want.keys() and all(_same(got[k], want[k]) for k in got)
    if isinstance(got, float) and isinstance(want, float):
        return got == pytest.approx(want, rel=1e-12)
    return got == want


@pytest.mark.parametrize(
    "name",
    ["triangles", "clustering", "average_clustering", "square_clustering", "generalized_degree"],
)
@pytest.mark.parametrize(
    "nodes",
    [
        lambda: ["absent"],
        lambda: [0, "absent"],
        lambda: [0, 1, "absent", "gone"],
        list,
        lambda: "absent",
        lambda: frozenset({7}),
        lambda: [0, 0, 2],
        lambda: iter([0, "absent", 3]),
        lambda: 99,
        lambda: [[1, 2]],
    ],
    ids=[
        "only an absent node",
        "one present one absent",
        "two absent",
        "empty",
        "a string, a sequence of characters",
        "a frozenset of absent nodes",
        "a repeat",
        "an iterator",
        "a non-iterable absent node",
        "an unhashable member",
    ],
)
@pytest.mark.parametrize(
    "make",
    [lambda: nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3)]), nx.Graph],
    ids=["four nodes", "null"],
)
def test_nbunch_follows_networkx(make, name, nodes):
    """A member the graph does not have is skipped; a non-node and an unhashable member raise."""
    func = getattr(nx, name)
    got = _outcome(func, make(), nodes(), backend="graphblas")
    want = _outcome(func, make(), nodes())
    assert _same(got, want), f"{got} against {want}"


@pytest.mark.parametrize(
    "nodes",
    [lambda: None, lambda: ["typo"], lambda: "absent", list, lambda: [0, "typo", 3]],
    ids=["every node", "only an absent node", "a string", "empty", "one absent"],
)
@pytest.mark.parametrize(
    "make",
    [lambda: nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3)]), lambda: nx.empty_graph(4)],
    ids=["four nodes", "no edges"],
)
def test_square_clustering_in_chunks_follows_networkx(make, nodes):
    got = nx.square_clustering(make(), nodes(), chunksize=2, backend="graphblas")
    assert dict(got) == pytest.approx(nx.square_clustering(make(), nodes()), rel=1e-12)
