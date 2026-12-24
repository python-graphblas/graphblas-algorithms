"""The graph operators against NetworkX's answer to the same call."""

import itertools
from functools import partial

import numpy as np
import pytest
from graphblas import Matrix, unary

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms import _chunks
from graphblas_algorithms.classes import Graph
from graphblas_algorithms.interface import Dispatcher

nx = pytest.importorskip("networkx")

BIG = 2**53 + 1  # a float cannot hold it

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


def test_a_small_product_is_left_to_networkx():
    """Small by nodes and edges, as NetworkX loops over both."""
    path, complete = nx.path_graph(9), nx.complete_graph(9)
    assert isinstance(Dispatcher.should_run("strong_product", (path, path), {}), str)
    assert Dispatcher.should_run("strong_product", (path, complete), {}) is True


def test_a_small_lexicographic_product_can_have_many_edges():
    pair, isolated = nx.path_graph(2), nx.empty_graph(30)  # 900 edges
    assert isinstance(Dispatcher.should_run("strong_product", (pair, isolated), {}), str)
    assert Dispatcher.should_run("lexicographic_product", (pair, isolated), {}) is True


@pytest.mark.parametrize("name", ["tensor_product", "compose", "compose_all"])
def test_a_graph_of_ours_is_not_converted_back(name, backend_priority):
    """These two graphs are left to NetworkX if both are its own, for their size or their data."""
    G, H = nx.path_graph(3), nx.Graph([(0, 1, {"weight": 2.0})])
    if name == "tensor_product":
        H = nx.path_graph(3)
    for pair in [(G, H), (convert(G, name), H), (G, convert(H, name))]:
        args = (list(pair),) if name == "compose_all" else pair
        with backend_priority(name):
            result = getattr(nx, name)(*args)
        assert isinstance(result, nx.Graph) == all(isinstance(g, nx.Graph) for g in pair)


@pytest.mark.parametrize("rename", [("a-",), ("a-", None), (None, "b-")], ids=repr)
def test_union_can_rename_one_graph(rename):
    G, H = operands("partial overlap", False, "weight")
    expected = nx.union(G, H, rename=rename, backend="networkx")
    result = Dispatcher.union(convert(G, "union"), convert(H, "union"), rename=rename)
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
@pytest.mark.parametrize("many", [False, True])
@pytest.mark.parametrize("weighted_first", [True, False])
def test_an_edgeless_graph_does_not_turn_ints_to_floats(name, many, weighted_first):
    graphs = [nx.Graph([(0, 1, {"weight": 2**60 + 1})]), nx.empty_graph(["a", "b"])]
    if not weighted_first:
        graphs.reverse()
    if many:
        got = getattr(nx, f"{name}_all")(graphs, backend="graphblas")
    else:
        got = getattr(nx, name)(*graphs, backend="graphblas")
    [(_u, _v, weight)] = Dispatcher.convert_to_nx(got).edges(data="weight")
    assert weight == 2**60 + 1
    assert type(weight) is int


KEEP_WEIGHTS = [
    ("compose", {}),
    ("union", {"rename": "ab"}),
    ("disjoint_union", {}),
    ("cartesian_product", {}),
    ("lexicographic_product", {}),
    ("compose_all", {}),
    ("union_all", {"rename": "abc"}),
    ("disjoint_union_all", {}),
]


@pytest.mark.parametrize("directed", [False, True], ids=["undirected", "directed"])
@pytest.mark.parametrize("unsigned_first", [True, False])
@pytest.mark.parametrize(
    ("unsigned", "signed", "dtype"),
    [
        ([BIG, 5], [-1, BIG], "INT64"),
        ([5, 2**63], [BIG, 1], "UINT64"),
        ([5, BIG], [BIG, 1], "that of the first"),
        ([5, 2**63], [BIG, -1], None),
    ],
)
@pytest.mark.parametrize(("name", "kwargs"), KEEP_WEIGHTS)
def test_uint64_with_signed_integers_stays_exact(
    name, kwargs, unsigned, signed, dtype, unsigned_first, directed
):
    """GraphBLAS makes floats of the two, in which 2**53 + 1 is 2**53."""
    cls = ga.DiGraph if directed else ga.Graph
    graphs = [
        cls.from_edges("ab", "bc", np.array(unsigned, np.uint64)),
        cls.from_edges("bc", "cd", np.array(signed, np.int64)),
    ]
    if not unsigned_first:
        graphs.reverse()
    if name.endswith("_all"):
        graphs.append(cls.from_edges("a", "d", np.array([3], np.int8)))

    def call(library, graphs):
        args = [graphs] if name.endswith("_all") else graphs
        return getattr(library, name)(*args, **kwargs)

    if dtype is None:
        with pytest.raises(OverflowError, match=rf"from -1 to {2**63}, .*`G.with_matrix\(") as exc:
            call(ga, graphs)
        # As it says, which is no longer exact
        assert str(exc.value).endswith(TO_FLOAT)
        graphs = [G.with_matrix(G.matrix.dup(float)) for G in graphs]
        assert call(ga, graphs).matrix.dtype == float
        return
    got = call(ga, graphs)
    if dtype == "that of the first":
        dtype = graphs[0].matrix.dtype
    assert got.matrix.dtype == dtype
    want = call(nx, [G.to_networkx() for G in graphs])
    assert nx.utils.graphs_equal(got.to_networkx(), want)


TO_FLOAT = "convert all integers to float: `G.with_matrix(G.matrix.dup(float))`"


@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
@pytest.mark.parametrize(
    "floats", [np.float32([0.5, 2]), np.array([0.5, 1e300]), [1j, 2]], ids=type
)
@pytest.mark.parametrize(("name", "kwargs"), [*KEEP_WEIGHTS, ("full_join", {"rename": "ab"})])
def test_no_integer_is_rounded_beside_floats(name, kwargs, floats, cls):
    """NetworkX keeps each number as it is, and a matrix has one type."""
    H = cls.from_edges("bc", "cd", floats)

    def join(*graphs):
        return getattr(ga, name)(*([graphs] if name.endswith("_all") else graphs), **kwargs)

    for rounded, dtype in [(BIG, np.int64), (-BIG, np.int64), (2**64 - 1, np.uint64)]:
        G = cls.from_edges("ab", "bc", np.array([rounded, 5], dtype))
        for graphs in [(G, H), (H, G)]:
            with pytest.raises(OverflowError, match=f"The weight {rounded} would be ") as exc:
                join(*graphs)
            assert str(exc.value).endswith(TO_FLOAT)
        G = G.with_matrix(G.matrix.dup(float))
        assert float(rounded) in join(G, H).matrix.to_coo()[2]
    seconds = 1_766_620_800 * 10**9  # in nanoseconds, which are past 2**53
    for kept, dtype in [(seconds, int), (2**62, int), (-(2**63), int), (2**63, np.uint64)]:
        G = cls.from_edges("ab", "bc", np.array([kept, 5], dtype))
        for graphs in [(G, H), (H, G)]:
            assert kept in join(*graphs).matrix.to_coo()[2]


@pytest.mark.parametrize("name", ["compose_all", "union_all"])
def test_string_and_number_values_are_not_mixed(name):
    A = Matrix.from_coo([0, 1], [1, 0], ["x", "x"], nrows=2, ncols=2)
    B = Matrix.from_coo([0, 1], [1, 0], [5, 5], nrows=2, ncols=2)
    graphs = [
        Graph(A, key_to_id={0: 0, 1: 1}, weight="weight"),
        Graph(B, key_to_id={2: 0, 3: 1}, weight="weight"),
    ]
    with pytest.raises(TypeError, match="no type holds both"):
        getattr(nx, name)(graphs)


def several(directed, weight, *, disjoint):
    """Three graphs; unless `disjoint`, each shares nodes and edges with the one before."""
    rv = []
    for i in range(3):
        step = 10 * i if disjoint else i
        edges = [(step, step + 1, i + 1), (step + 2, step + 1, i + 4), (step + 2, step + 2, i + 7)]
        rv.append(build(edges, [step + 5], directed, weight, name=i, **{f"only{i}": i}))
    return rv


@pytest.mark.parametrize("directed", [False, True], ids=["undirected", "directed"])
@pytest.mark.parametrize("weight", [None, "weight"], ids=["plain", "weighted"])
@pytest.mark.parametrize(
    "name", ["compose_all", "union_all", "disjoint_union_all", "intersection_all"]
)
def test_operator_on_many_graphs_matches_networkx(name, weight, directed):
    graphs = several(directed, weight, disjoint=name == "union_all")
    expected = outcome(lambda: getattr(nx, name)(graphs, backend="networkx"))
    assert not isinstance(expected, str)
    converted = [convert(G, name) for G in graphs]
    assert outcome(lambda: getattr(Dispatcher, name)(converted)) == expected


@pytest.mark.parametrize(
    "rename", [("a-",), ("a-", "b-", "c-"), (None, "x"), itertools.count()], ids=repr
)
def test_union_all_renames_as_networkx_does(rename):
    graphs = several(False, "weight", disjoint=False)
    converted = [convert(G, "union_all") for G in graphs]
    if isinstance(rename, itertools.count):
        rename, again = itertools.count(), itertools.count()
    else:
        again = rename
    expected = outcome(lambda: nx.union_all(graphs, rename=again, backend="networkx"))
    assert outcome(lambda: Dispatcher.union_all(converted, rename=rename)) == expected


@pytest.mark.parametrize(
    "name", ["compose_all", "union_all", "disjoint_union_all", "intersection_all"]
)
def test_operator_on_many_graphs_raises_as_networkx_does(name):
    mixed = [nx.path_graph(2), nx.DiGraph([(5, 6)])]
    for graphs in [[], mixed]:
        converted = [convert(G, name) for G in graphs]
        expected = outcome(partial(getattr(nx, name), graphs, backend="networkx"))
        assert outcome(partial(getattr(nx, name), converted, backend="graphblas")) == expected
        assert expected.startswith("raises")


def test_bare_edges_of_a_weighted_result_weigh_1_wherever_they_come():
    """A bare graph's edge never replaces the value another graph gave that edge."""
    weighted = build([(0, 1, 7)], (), False, "weight")
    bare = build([(0, 1, None), (1, 2, None)], (), False, None)
    for graphs in ([weighted, bare], [bare, weighted]):
        result = Dispatcher.compose_all([convert(G, "compose_all") for G in graphs])
        assert result.to_networkx()[0][1]["weight"] == 7
        assert result.to_networkx()[1][2]["weight"] == 1


def test_a_list_of_native_graphs_needs_no_backend_argument():
    G = Graph.from_networkx(nx.path_graph(2))
    H = Graph.from_networkx(nx.path_graph([2, 3]))
    assert sorted(nx.union_all([G, H]).edges) == [(0, 1), (2, 3)]


@pytest.mark.parametrize(
    "name", ["compose_all", "disjoint_union_all", "intersection_all", "union_all"]
)
def test_a_list_of_matrices_is_refused_with_what_to_do(name):
    A = Matrix.from_coo([0], [1], 1, nrows=2, ncols=2)
    with pytest.raises(TypeError, match="Expected a graph; got Matrix"):
        getattr(nx, name)([A, A], backend="graphblas")


@pytest.mark.parametrize("func", [ga.difference, ga.symmetric_difference])
def test_a_difference_needs_the_same_nodes(func):
    G = ga.Graph.from_edges("ab", "bc")
    H = ga.Graph.from_edges("a", "b")
    with pytest.raises(ga.exceptions.GraphBlasAlgorithmException, match="all nodes as `nodes`"):
        func(G, H)
    H = ga.Graph.from_edges("a", "b", nodes="cba")
    assert set(map(frozenset, func(G, H).edges)) == {frozenset("bc")}


@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
def test_what_cannot_fit_in_memory_is_refused(cls):
    G = cls(Matrix(int, 2**40, 2**40))
    with pytest.raises(MemoryError, match="complement would have"):
        ga.complement(G)
    with pytest.raises(MemoryError, match="full_join would have"):
        ga.full_join(G, cls.from_edges("a", "b"))


def test_what_may_fit_in_memory_is_not_refused(monkeypatch):
    monkeypatch.setattr(_chunks, "_memory", lambda: 10**7)
    small, large = (ga.Graph(Matrix(int, n, n)) for n in (1500, 1600))
    G = ga.complement(small)
    assert G.number_of_edges() == 1500 * 1499 // 2
    with pytest.raises(MemoryError, match="complement would have 1600 nodes"):
        ga.complement(large)
    K = ga.complement(ga.Graph(Matrix(int, 45, 45)))
    assert len(ga.strong_product(K, K)) == 45**2
    with pytest.raises(MemoryError, match="tensor_product would have 2025 nodes"):
        ga.tensor_product(K, K)


@pytest.mark.parametrize("weights", [None, [2.0, 3.0]])
def test_the_intersection_of_one_graph_is_its_bare_edges(weights):
    G = ga.Graph.from_edges("ab", "bc", weights)
    H = ga.intersection_all([G])
    assert H.matrix is not G.matrix  # or an edit of one would change the other
    assert list(H) == list(G)
    assert H.matrix.isequal(unary.one[int](G.matrix).new(), check_dtype=True)
    assert H.to_edges()[2] is None
