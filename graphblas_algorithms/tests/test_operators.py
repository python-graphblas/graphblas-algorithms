"""The graph operators against NetworkX's answer to the same call."""

import itertools

import pytest

from graphblas_algorithms import nxapi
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


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("directed", [False, True], ids=["undirected", "directed"])
def test_full_join_matches_networkx(shape, directed):
    """Graphs without edge data join on the matrix path; overlapping node sets raise."""
    G, H = operands(shape, directed, None)
    expected = outcome(lambda: nx.full_join(G, H, backend="networkx"))
    got = outcome(lambda: Dispatcher.full_join(convert(G, "full_join"), convert(H, "full_join")))
    assert got == expected


def _weighted_pair(g_weight, h_weight):
    return operands("disjoint", False, g_weight)[0], operands("disjoint", False, h_weight)[1]


@pytest.mark.parametrize(
    ("g_weight", "h_weight"),
    [("weight", "weight"), ("weight", None), (None, "weight")],
    ids=["both weighted", "G weighted", "H weighted"],
)
def test_a_full_join_with_edge_data_is_declined(g_weight, h_weight):
    """NetworkX gives the edges the join adds no data; one matrix cannot hold both kinds."""
    G, H = _weighted_pair(g_weight, h_weight)
    assert isinstance(Dispatcher.can_run("full_join", (G, H), {}), str)
    backend_graphs = (convert(G, "full_join"), convert(H, "full_join"))
    assert isinstance(Dispatcher.can_run("full_join", backend_graphs, {}), str)
    plain = operands("disjoint", False, None)
    assert Dispatcher.can_run("full_join", plain, {}) is True
    plain_backend = tuple(convert(g, "full_join") for g in plain)
    assert Dispatcher.can_run("full_join", plain_backend, {}) is True


def test_networkx_answers_a_declined_full_join(backend_priority):
    """Offered the call first, this backend declines it and NetworkX builds the result."""
    G, H = _weighted_pair("weight", "weight")
    expected = summarize(nx.full_join(G, H))  # outside the block: nested calls dispatch too
    with backend_priority("full_join"):
        assert summarize(nx.full_join(G, H)) == expected


def test_a_declined_full_join_of_backend_graphs_raises(backend_priority):
    """`fallback_to_nx` off, so a declined call on this backend's graphs raises."""
    G, H = (convert(g, "full_join") for g in _weighted_pair("weight", "weight"))
    with backend_priority("full_join"), pytest.raises(NotImplementedError):
        nx.full_join(G, H)


@pytest.mark.parametrize(
    ("name", "weight"),
    [("union", None), ("union", "weight"), ("full_join", None)],
    ids=["union", "weighted union", "full_join"],
)
def test_a_renamed_operand_keeps_its_graph_attributes(name, weight):
    """A renamed operand is rebuilt with prefixed keys, and the rebuild keeps its attributes."""
    G, H = operands("partial overlap", False, weight)
    expected = getattr(nx, name)(G, H, rename=("a", "b"), backend="networkx")
    result = getattr(Dispatcher, name)(convert(G, name), convert(H, name), rename=("a", "b"))
    assert summarize(Dispatcher.convert_to_nx(result)) == summarize(expected)


@pytest.mark.parametrize("name", ["union", "full_join"])
def test_the_not_disjoint_message_says_what_to_do_instead(name):
    G, H = operands("partial overlap", False, None)
    with pytest.raises(nx.NetworkXError) as theirs:
        getattr(nx, name)(G, H, backend="networkx")
    with pytest.raises(nx.NetworkXError) as ours:
        getattr(Dispatcher, name)(convert(G, name), convert(H, name))
    assert str(ours.value) == str(theirs.value)


MIXED_ORDERS = ["Graph, DiGraph", "DiGraph, Graph"]
# Edge data of (the Graph, the DiGraph): "one weighted" is refused for its edges by the
# operators that keep them, so it shows which refusal comes first.
MIXED_WEIGHTS = {
    "plain": (None, None),
    "weighted": ("weight", "weight"),
    "one weighted": ("weight", None),
}


def mixed_pair(order, weights):
    """A Graph and a DiGraph on the same nodes, in `order`."""
    g_edges, _, h_edges, _ = SHAPES["same nodes"]
    G = build(g_edges, (), False, weights[0])
    H = build(h_edges, (), True, weights[1])
    return (G, H) if order == "Graph, DiGraph" else (H, G)


@pytest.mark.parametrize("order", MIXED_ORDERS)
@pytest.mark.parametrize("weights", MIXED_WEIGHTS)
@pytest.mark.parametrize("graphs", ["backend graphs", "networkx graphs"])
@pytest.mark.parametrize(
    "name", ["compose", "union", "disjoint_union", "intersection", "full_join"]
)
def test_a_directed_and_an_undirected_graph_raise_as_in_networkx(name, graphs, weights, order):
    """NetworkX refuses the pair whatever its nodes and edges hold; so does this backend."""
    G, H = mixed_pair(order, MIXED_WEIGHTS[weights])
    with pytest.raises(nx.NetworkXError) as theirs:
        getattr(nx, name)(G, H, backend="networkx")
    if graphs == "backend graphs":
        G, H = convert(G, name), convert(H, name)
    with pytest.raises(nx.NetworkXError) as ours:
        getattr(nx, name)(G, H, backend="graphblas")
    assert str(ours.value) == str(theirs.value)


# The mixed pairs whose edges NetworkX takes from the order the Graph reports each edge in.
DECLINED_MIXED = [
    ("difference", "Graph, DiGraph"),
    ("symmetric_difference", "Graph, DiGraph"),
    ("symmetric_difference", "DiGraph, Graph"),
]


@pytest.mark.parametrize("graphs", ["backend graphs", "networkx graphs"])
@pytest.mark.parametrize(("name", "order"), DECLINED_MIXED)
def test_a_difference_whose_edges_follow_the_report_order_is_declined(name, order, graphs):
    """NetworkX keeps or drops an undirected edge by the direction the Graph reports it in."""
    G, H = mixed_pair(order, MIXED_WEIGHTS["plain"])
    if graphs == "backend graphs":
        G, H = convert(G, name), convert(H, name)
    reason = Dispatcher.can_run(name, (G, H), {})
    assert isinstance(reason, str)
    assert "a Graph and a DiGraph" in reason
    with pytest.raises(NotImplementedError):
        getattr(nx, name)(G, H, backend="graphblas")
    if graphs == "backend graphs":
        with pytest.raises(NotImplementedError, match="a Graph and a DiGraph"):
            getattr(nxapi, name)(G, H)


def _all_node_orders(edges, nodes, directed):
    """The graph on `edges` built with its nodes added in every order."""
    for order in itertools.permutations(nodes):
        G = nx.DiGraph() if directed else nx.Graph()
        G.add_nodes_from(order)
        G.add_edges_from(edges)
        yield G


@pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")
@pytest.mark.parametrize("graphs", ["backend graphs", "networkx graphs"])
def test_a_digraph_less_a_graph_is_served(graphs):
    """Each directed edge is dropped where the Graph has it either way, whatever the orders."""
    d_edges = [(0, 1), (1, 0), (1, 2), (3, 2), (2, 0), (3, 3)]
    u_edges = [(0, 1), (2, 3), (3, 3)]
    answers = set()
    for G in _all_node_orders(d_edges, range(4), True):
        for H in _all_node_orders(u_edges, [3, 1, 0, 2], False):
            expected = summarize(nx.difference(G, H, backend="networkx"))
            answers.add(repr(sorted(expected[0])))
            if graphs == "backend graphs":
                G2, H2 = convert(G, "difference"), convert(H, "difference")
            else:
                G2, H2 = G, H
            assert Dispatcher.can_run("difference", (G2, H2), {}) is True
            R = Dispatcher.convert_to_nx(nx.difference(G2, H2, backend="graphblas"))
            assert R.is_directed()
            assert summarize(R) == expected
    assert len(answers) == 1  # NetworkX's answer does not depend on the orders here


def test_a_digraph_less_a_graph_on_other_nodes_raises_as_in_networkx():
    G = nx.DiGraph([(0, 1), (1, 2)])
    H = nx.Graph([(0, 1), (1, 3)])
    with pytest.raises(nx.NetworkXError) as theirs:
        nx.difference(G, H, backend="networkx")
    with pytest.raises(nx.NetworkXError) as ours:
        nx.difference(G, H, backend="graphblas")
    assert str(ours.value) == str(theirs.value)


@pytest.mark.parametrize(("name", "order"), DECLINED_MIXED)
def test_networkx_answers_a_declined_difference(name, order, backend_priority):
    """Offered the call first, this backend declines it and NetworkX's answer comes back."""
    G, H = mixed_pair(order, MIXED_WEIGHTS["plain"])
    expected = summarize(getattr(nx, name)(G, H))  # outside the block: nested calls dispatch too
    with backend_priority(name):
        assert summarize(getattr(nx, name)(G, H)) == expected
