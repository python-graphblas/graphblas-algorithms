"""The graph operators against NetworkX's answer to the same call."""

import pytest

from graphblas_algorithms.interface import Dispatcher

nx = pytest.importorskip("networkx")

# The node-set relations a two-graph operator meets: (G's edges, G's extra nodes, H's ...).
SHAPES = {
    "same nodes": ([(0, 1, 1), (1, 2, 2)], (), [(0, 1, 9), (1, 2, 8)], ()),
    "partial overlap": ([(0, 1, 1), (1, 2, 2)], (), [(0, 1, 9), (2, 3, 8)], ()),
    "one shared node": ([(0, 1, 1), (1, 2, 2)], (), [(2, 3, 8), (3, 4, 7)], ()),
    "H a superset": ([(0, 1, 1)], (), [(0, 1, 9), (1, 2, 8), (2, 3, 7)], ()),
    "disjoint": ([(0, 1, 1), (1, 2, 2)], (), [(10, 11, 8), (11, 12, 7)], ()),
    "isolated nodes": ([(0, 1, 1)], (5,), [(0, 1, 9)], (6,)),
    "self-loops": ([(0, 0, 1), (0, 1, 2)], (), [(1, 1, 9), (0, 1, 8)], ()),
    "empty and not": ([], (), [(0, 1, 9)], ()),
    "both empty": ([], (), [], ()),
}


def build(edges, nodes, directed, weight, **graph_attrs):
    G = nx.DiGraph() if directed else nx.Graph()
    for u, v, w in edges:
        G.add_edge(u, v, **({} if weight is None else {weight: w}))
    G.add_nodes_from(nodes)
    G.graph.update(graph_attrs)
    return G


def convert(G, name):
    return Dispatcher.convert_from_nx(
        G, name=name, preserve_edge_attrs=True, preserve_graph_attrs=True
    )


def summarize(G):
    """Edges with their data, nodes, and graph attributes; edges unordered when undirected."""
    key = (lambda u, v: (u, v)) if G.is_directed() else (lambda u, v: frozenset((u, v)))
    return (
        {key(u, v): tuple(sorted(data.items())) for u, v, data in G.edges(data=True)},
        set(G.nodes),
        dict(G.graph),
    )


def outcome(call):
    """The result summarized, or the exception's type; the conversion back can raise too."""
    try:
        result = call()
        if not isinstance(result, nx.Graph):
            result = Dispatcher.convert_to_nx(result)
    except Exception as exc:
        return f"raises {type(exc).__name__}"
    return summarize(result)


def operands(shape, directed, weight):
    g_edges, g_nodes, h_edges, h_nodes = SHAPES[shape]
    G = build(g_edges, g_nodes, directed, weight, name="G", only_g=1)
    H = build(h_edges, h_nodes, directed, weight, name="H", only_h=2)
    return G, H


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("directed", [False, True], ids=["undirected", "directed"])
@pytest.mark.parametrize("weight", [None, "weight"], ids=["plain", "weighted"])
@pytest.mark.parametrize(
    "name",
    ["compose", "union", "disjoint_union", "intersection", "difference", "symmetric_difference"],
)
def test_two_graph_operator_matches_networkx(name, shape, directed, weight):
    """Edges with their data, nodes and graph attributes, or the exception, as NetworkX gives."""
    G, H = operands(shape, directed, weight)
    expected = outcome(lambda: getattr(nx, name)(G, H, backend="networkx"))
    got = outcome(lambda: getattr(Dispatcher, name)(convert(G, name), convert(H, name)))
    assert got == expected
