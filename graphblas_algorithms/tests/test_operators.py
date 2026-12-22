"""The graph operators against NetworkX's answer to the same call."""

import pytest

from graphblas_algorithms.classes import Graph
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


def _bare_as_one(G):
    """`G` with a weight of 1 on each edge without data, if any edge is weighted."""
    if any(data for *_, data in G.edges(data=True)):
        for *_, data in G.edges(data=True):
            data.setdefault("weight", 1)
    return G


@pytest.mark.parametrize(
    ("g_weight", "h_weight"),
    [("weight", None), (None, "weight")],
    ids=["G weighted", "H weighted"],
)
@pytest.mark.parametrize("directed", [False, True], ids=["undirected", "directed"])
@pytest.mark.parametrize(
    ("name", "shape"),
    [
        ("compose", "partial overlap"),
        ("union", "disjoint"),
        ("disjoint_union", "disjoint"),
        ("full_join", "disjoint"),
    ],
)
def test_a_bare_edge_weighs_one_beside_weighted_ones(name, shape, directed, g_weight, h_weight):
    G = operands(shape, directed, g_weight)[0]
    H = operands(shape, directed, h_weight)[1]
    expected = _bare_as_one(getattr(nx, name)(G, H, backend="networkx"))
    got = getattr(nx, name)(convert(G, name), convert(H, name))
    assert summarize(Dispatcher.convert_to_nx(got)) == summarize(expected)


def test_full_join_of_weighted_graphs_weighs_the_new_edges_one():
    G, H = _weighted_pair("weight", "weight")
    expected = _bare_as_one(nx.full_join(G, H, backend="networkx"))
    got = nx.full_join(convert(G, "full_join"), convert(H, "full_join"))
    assert summarize(Dispatcher.convert_to_nx(got)) == summarize(expected)


@pytest.mark.parametrize(
    ("name", "g_weight", "h_weight"),
    [
        ("compose", "weight", None),
        ("union", None, "weight"),
        ("full_join", "weight", "weight"),
    ],
)
def test_networkx_keeps_the_bare_edges_of_its_own_graphs(
    name, g_weight, h_weight, backend_priority
):
    """`should_run` declines the conversion, so a NetworkX caller gets NetworkX's result."""
    G, H = _weighted_pair(g_weight, h_weight)
    assert isinstance(Dispatcher.should_run(name, (G, H), {}), str)
    expected = summarize(getattr(nx, name)(G, H))  # outside: nested calls dispatch too
    with backend_priority(name):
        assert summarize(getattr(nx, name)(G, H)) == expected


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


def test_a_rename_that_merges_two_nodes_is_declined():
    G, H = nx.Graph([(1, "1")]), nx.Graph([(5, 6)])
    with pytest.raises(NotImplementedError, match="same name"):
        Dispatcher.union(convert(G, "union"), convert(H, "union"), rename=("g", "h"))


@pytest.mark.parametrize("name", ["union", "compose", "disjoint_union"])
def test_the_first_graph_s_nodes_come_first(name):
    G, H = nx.Graph([(3, 1), (1, 2)]), nx.Graph([(9, 7), (7, 8)])
    result = getattr(Dispatcher, name)(convert(G, name), convert(H, name))
    assert list(result) == list(getattr(nx, name)(G, H))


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


# NetworkX answers these pairs by the order in which the Graph reports its edges.
DECLINED = [("difference", False), ("symmetric_difference", False), ("symmetric_difference", True)]


@pytest.mark.parametrize(("name", "directed_first"), DECLINED)
def test_a_declined_difference_of_a_directed_and_an_undirected_graph(
    name, directed_first, backend_priority
):
    G, H = nx.DiGraph([(0, 1), (2, 1)]), nx.Graph([(0, 1), (1, 2), (0, 2)])
    G, H = (G, H) if directed_first else (H, G)
    with pytest.raises(NotImplementedError):
        getattr(nx, name)(convert(G, name), convert(H, name), backend="graphblas")
    expected = summarize(getattr(nx, name)(G, H))  # outside the block: nested calls dispatch too
    with backend_priority(name):
        assert summarize(getattr(nx, name)(G, H)) == expected


def test_a_directed_graph_less_an_undirected_one():
    """Each directed edge the Graph has, either way round, goes."""
    G = nx.DiGraph([(0, 1), (1, 0), (1, 2), (3, 2), (0, 3), (2, 2)])
    H = nx.Graph([(1, 0), (2, 3), (1, 3)])
    expected = summarize(nx.difference(G, H))
    assert outcome(lambda: nx.difference(G, H, backend="graphblas")) == expected
    G, H = convert(G, "difference"), convert(H, "difference")
    assert outcome(lambda: nx.difference(G, H)) == expected


@pytest.mark.parametrize("name", ["compose", "disjoint_union", "union"])
@pytest.mark.parametrize("weighted_first", [True, False])
def test_an_edgeless_operand_does_not_turn_ints_to_floats(name, weighted_first):
    pair = [nx.Graph([(0, 1, {"weight": 2**60 + 1})]), nx.empty_graph(["a", "b"])]
    G, H = pair if weighted_first else reversed(pair)
    got = Dispatcher.convert_to_nx(getattr(nx, name)(G, H, backend="graphblas"))
    [(_u, _v, weight)] = got.edges(data="weight")
    assert weight == 2**60 + 1
    assert type(weight) is int


def test_disjoint_union_numbers_the_nodes_in_their_order():
    """The ids of the second graph are not in the order of its nodes."""
    G = nx.path_graph(2)
    H = nx.Graph([("a", "b"), ("b", "c"), ("c", "c")])
    A = Graph.from_networkx(H)._A
    ids = [2, 0, 1]
    shuffled = Graph(A[ids, ids].new(), key_to_id={"a": 1, "b": 2, "c": 0}, weight=None)
    assert summarize(Dispatcher.convert_to_nx(shuffled)) == summarize(H)
    got = nx.disjoint_union(Graph.from_networkx(G), shuffled)
    assert summarize(Dispatcher.convert_to_nx(got)) == summarize(nx.disjoint_union(G, H))
