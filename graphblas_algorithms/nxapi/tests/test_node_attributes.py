"""The node attribute mixing names against NetworkX's own answers.

Floats agree within rounding, counts and pairs exactly, and orders NetworkX leaves arbitrary
(the matrix's numbering without `mapping`, the dict's keys, the pairs) are checked as sets.
"""

import math
import numbers
import pickle
from collections import Counter
from collections.abc import Iterator
from fractions import Fraction

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi
from graphblas_algorithms.interface import Dispatcher

from .test_assortativity import GRAPHS, automatic

pytestmark = [
    pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs"),
    pytest.mark.filterwarnings("ignore::RuntimeWarning"),  # numpy's nan from 0 / 0, as there
]

NAMES = [
    "attribute_assortativity_coefficient",
    "attribute_mixing_dict",
    "attribute_mixing_matrix",
    "node_attribute_xy",
    "numeric_assortativity_coefficient",
]
REL = 1e-12
NAN = float("nan")
KINDS = {
    "strings": ["red", "green", "blue", "cyan", "magenta"],
    "ints": [1, 2, 3, 4],
    # 5, 13, 21 and 29 want one slot of a small set, so its order is the order of filling.
    "ints that want one slot": [5, 13, 21, 29],
    "floats": [0.5, 1.5, -2.25, 3.0],
    "numbers of several types": [1, 1.0, True, 2.5, np.int64(2), np.float32(0.5), Fraction(1, 2)],
    "one nan object": [NAN, 1.0, 2.0],
    "nan objects": "nan objects",
    "zeros of both signs": [0.0, -0.0, 1.0],
    "big ints": [2**70, 3, 2**63, -(2**65)],
    "ints past 2**53 beside a float": [2**53 + 1, 0.5, 7],
    "ints whose squares wrap int64": [2**40, 3, 2**33],
    "strings and ints": ["a", 1, "b", 2],
    "tuples": [(1, 2), (3, 4), (5, 6)],
    "None held": [None, 1, 2],
    "bools": [True, False],
    "one value": [5],
}
SWEPT = [
    "null",
    "one node",
    "one self-loop",
    "two isolated",
    "star",
    "karate",
    "self-loops",
    "disconnected, isolated",
    "mixed keys",
    "node order unlike key order",
    "null directed",
    "directed self-loop",
    "D2",
    "both ways, isolated",
]


def assign(G, kind, *, missing=False, attr="a"):
    """Give the nodes values of `kind`, every fourth node none when `missing`."""
    values = KINDS[kind]
    for i, node in enumerate(G):
        if missing and i % 4 == 1:
            continue
        if values == "nan objects":
            G.nodes[node][attr] = float("nan") if i % 3 else 1.5  # a new NaN object each time
        else:
            G.nodes[node][attr] = values[(5 * i + 2) % len(values)]
    return G


def run(func, G, kwargs, backend):
    """What a call gives, a generator read out; "automatic" puts graphblas first."""
    try:
        if backend == "automatic":
            rv = automatic(func.__name__, G, **kwargs)
        else:
            rv = func(G, backend=backend, **kwargs)
        return "value", list(rv) if isinstance(rv, Iterator) else rv
    except NotImplementedError:
        raise
    except Exception as exc:
        return "raised", type(exc), str(exc)


def _exact(value):
    """`value` as a Fraction, or None for nan and the infinities."""
    if isinstance(value, numbers.Integral):
        return Fraction(int(value))
    if isinstance(value, Fraction):
        return value
    value = float(value)
    return Fraction(value) if math.isfinite(value) else None


def true_numeric(G, attribute, nodes):
    """The Pearson correlation of NetworkX's value pairs, from exact sums."""
    nodes = list(G) if nodes is None else list(nodes)
    held = {G.nodes[node][attribute] for node in nodes}
    pairs = [
        (x, y)
        for x, y in nx.node_attribute_xy(G, attribute, nodes, backend="networkx")
        if x in held and y in held
    ]
    pairs = [(_exact(x), _exact(y)) for x, y in pairs]
    if not pairs or any(x is None or y is None for x, y in pairs):
        return NAN
    n = len(pairs)
    mx = sum(x for x, _ in pairs) / n
    my = sum(y for _, y in pairs) / n
    cov = sum((x - mx) * (y - my) for x, y in pairs)
    vx = sum((x - mx) ** 2 for x, _ in pairs)
    vy = sum((y - my) ** 2 for _, y in pairs)
    if vx == 0 or vy == 0:
        return NAN
    return math.copysign(math.sqrt(cov * cov / (vx * vy)), cov)


def numbered(G, attribute, nodes, normalized):
    """The mixing matrix numbered in the order nodes first hold the values, None last."""
    d = nx.attribute_mixing_dict(G, attribute, nodes, backend="networkx")
    firsts = dict.fromkeys(data[attribute] for _, data in G.nodes(data=True) if attribute in data)
    if any(attribute not in data for _, data in G.nodes(data=True)):
        firsts.setdefault(None)
    met = [value for value in firsts if value in d]
    a = np.zeros((len(met), len(met)))
    for i, x in enumerate(met):
        for j, y in enumerate(met):
            a[i, j] = d[x].get(y, 0)
    return a / a.sum() if normalized else a


def close(got, want):
    if isinstance(want, float) and math.isnan(want):
        assert math.isnan(got)
    else:
        assert got == pytest.approx(want, rel=REL, abs=1e-15)


def assert_valid(name, G, kwargs, got, want):
    """`got` is NetworkX's `want` under the contract: the same error, or the same contents."""
    if want[0] == "raised" or got[0] == "raised":
        assert got == want
        return
    got, want = got[1], want[1]
    attribute = kwargs["attribute"]
    if name == "node_attribute_xy":
        assert Counter(got) == Counter(want)
    elif name == "attribute_mixing_dict":
        assert got == want  # by key, as a dict compares; counts and their shares exact
    elif name == "attribute_mixing_matrix":
        if kwargs.get("mapping") is None:
            nodes = kwargs.get("nodes")
            want = numbered(G, attribute, nodes, kwargs.get("normalized", True))
        assert got.shape == want.shape
        np.testing.assert_allclose(got, want, rtol=REL, atol=1e-15)
    elif name == "attribute_assortativity_coefficient":
        close(got, float(want))
    else:
        close(got, true_numeric(G, attribute, kwargs.get("nodes")))


def check(name, G, *args, **kwargs):
    """True if this backend serves the call, with what NetworkX gives under the contract.

    A call left to NetworkX raises NotImplementedError with `backend="graphblas"`, and NetworkX
    answers it under the priority.
    """
    func = getattr(nx, name)
    if args:
        [kwargs["attribute"]] = args
    spent = {key: list(val) for key, val in kwargs.items() if isinstance(val, Iterator)}

    def fresh():
        return {**kwargs, **{key: iter(val) for key, val in spent.items()}}

    want = run(func, G, fresh(), "networkx")
    plain = {**kwargs, **spent}
    automatic_answer = run(func, G, fresh(), "automatic")
    try:
        got = run(func, G, fresh(), "graphblas")
    except NotImplementedError:
        assert automatic_answer == want or repr(automatic_answer) == repr(want)
        return False
    assert_valid(name, G, plain, got, want)
    assert_valid(name, G, plain, automatic_answer, want)
    return True


def served_here(name, G, attribute, kwargs):
    """Whether the call is served: all but the numeric name on values not real numbers."""
    if name != "numeric_assortativity_coefficient":
        return True
    nodes = kwargs.get("nodes")
    try:
        held = {G.nodes[node][attribute] for node in (G if nodes is None else nodes)}
    except (KeyError, TypeError):
        return True  # raises as NetworkX raises
    return all(isinstance(value, numbers.Real) for value in held)


def calls(G):
    """The calls each graph is checked with: every name, with and without `nodes`."""
    nodes = list(G)
    some = nodes[1:4]
    held = list(dict.fromkeys(data.get("a") for _, data in G.nodes(data=True)))
    yield "attribute_assortativity_coefficient", {}
    yield "attribute_assortativity_coefficient", {"nodes": some}
    yield "attribute_assortativity_coefficient", {"nodes": iter(some)}
    yield "attribute_mixing_matrix", {}
    yield "attribute_mixing_matrix", {"normalized": False}
    yield "attribute_mixing_matrix", {"nodes": [*some, "not a node"], "normalized": False}
    yield "attribute_mixing_matrix", {"mapping": {v: i for i, v in enumerate(reversed(held))}}
    yield "attribute_mixing_matrix", {"mapping": {v: len(held) - 1 - i for i, v in enumerate(held)}}
    yield "attribute_mixing_matrix", {"mapping": dict.fromkeys(held, 0)}  # not one-to-one
    yield "attribute_mixing_matrix", {"mapping": list(held)}  # raises in NetworkX
    yield "attribute_mixing_dict", {}
    yield "attribute_mixing_dict", {"nodes": some, "normalized": True}
    yield "node_attribute_xy", {}
    yield "node_attribute_xy", {"nodes": [*some, "not a node"]}
    yield "numeric_assortativity_coefficient", {}
    yield "numeric_assortativity_coefficient", {"nodes": some}


def _keyable(G):
    try:
        {data.get("a") for _, data in G.nodes(data=True)}
    except TypeError:
        return False
    return True


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("kind", list(KINDS))
@pytest.mark.parametrize("graph", SWEPT)
def test_awkward_values(graph, kind, missing):
    # NetworkX's answer within rounding, or its error (a missing value is KeyError for the
    # numeric name, a None for the others).
    G = assign(GRAPHS[graph](), kind, missing=missing)
    for name, kwargs in calls(G):
        served = served_here(name, G, "a", kwargs)
        assert check(name, G, "a", **kwargs) is served, (name, kwargs)


@pytest.mark.parametrize("graph", list(GRAPHS))
def test_every_graph(graph):
    for missing in [False, True]:
        G = assign(GRAPHS[graph](), "strings", missing=missing)
        for name, kwargs in calls(G):
            served = served_here(name, G, "a", kwargs)
            assert check(name, G, "a", **kwargs) is served, (name, kwargs)


def _hub(order):
    """Node 0 joins nodes 1, 2 and 3, with values 13, 21 and 29, in `order`; 1 joins 2."""
    G = nx.Graph()
    G.add_nodes_from(range(4))
    G.add_edges_from((0, v) for v in order)
    G.add_edge(1, 2)
    for node, value in zip(range(4), [5, 13, 21, 29], strict=True):
        G.nodes[node]["a"] = value
    return G


def test_values_are_numbered_in_the_order_nodes_hold_them():
    # The same nodes in the same order and the same edges, added in another order. NetworkX
    # meets the values along node 0's neighbors in the order they were added, and these all
    # want one slot of its set, so its numbering follows that order; here it does not.
    G1, G2 = _hub([1, 2, 3]), _hub([3, 1, 2])
    assert sorted(map(sorted, G1.edges)) == sorted(map(sorted, G2.edges))
    M1 = nx.attribute_mixing_matrix(G1, "a", backend="networkx")
    M2 = nx.attribute_mixing_matrix(G2, "a", backend="networkx")
    assert not np.array_equal(M1, M2)
    got = [nx.attribute_mixing_matrix(G, "a", backend="graphblas") for G in [G1, G2]]
    np.testing.assert_array_equal(got[0], got[1])
    np.testing.assert_array_equal(got[0], numbered(G1, "a", None, True))
    for G in [G1, G2]:
        for name in NAMES:
            assert check(name, G, "a")


@pytest.mark.parametrize("seed", range(20))
def test_graphs_built_from_shuffled_edges(seed):
    # Each node's neighbors come in the order its edges were added, not in node order; with
    # values that want one slot of NetworkX's set, the order it meets them decides the matrix.
    rng = np.random.default_rng(seed)
    for directed in [False, True]:
        H = nx.gnp_random_graph(
            int(rng.integers(2, 31)), rng.random() * 0.4, seed, directed=directed
        )
        nodes, edges = list(H), list(H.edges)
        nodes = [nodes[i] for i in rng.permutation(len(nodes))]
        edges = [edges[i] for i in rng.permutation(len(edges))]
        for kind in ["ints that want one slot", "strings"]:
            # A new graph for each: NetworkX's cached conversion would keep the old values.
            G = H.__class__()
            G.add_nodes_from(nodes)
            G.add_edges_from(edges)
            G = assign(G, kind, missing=seed % 2 == 1)
            for name, kwargs in calls(G):
                served = served_here(name, G, "a", kwargs)
                assert check(name, G, "a", **kwargs) is served, (name, kwargs)


def test_numeric_is_the_true_coefficient_where_networkx_s_squares_wrap():
    # 2**40 and 2.0**40 are one value; NetworkX's set keeps the one its `nodes` meet first, and
    # squares it in int64, where it wraps, or in float64. Here it is a float either way.
    G = nx.path_graph(5)
    nx.set_node_attributes(G, {0: 2.0**40, 1: 2**40, 2: 3, 3: 2**40, 4: 3}, "a")
    with_int = nx.numeric_assortativity_coefficient(G, "a", nodes=[1, 0, 2, 3, 4])
    with_float = nx.numeric_assortativity_coefficient(G, "a", nodes=[0, 1, 2, 3, 4])
    assert with_int != pytest.approx(with_float)
    want = true_numeric(G, "a", None)
    assert with_float == pytest.approx(want, rel=REL)
    for nodes in [None, [1, 0, 2, 3, 4], [0, 1, 2, 3, 4]]:
        got = nx.numeric_assortativity_coefficient(G, "a", nodes=nodes, backend="graphblas")
        assert got == pytest.approx(want, rel=REL)


def test_many_values_are_served():
    G = nx.path_graph(5000)
    nx.set_node_attributes(G, {node: (node * 7) % 4999 for node in G}, "a")
    for name in NAMES:
        if name != "attribute_mixing_matrix":  # a dense 5000 x 5000 matrix
            assert check(name, G, "a")
    mapping = {value: i for i, value in enumerate(range(10))}
    assert check("attribute_mixing_matrix", G, "a", mapping=mapping)


def test_values_no_dict_can_key_are_left_to_networkx():
    G = nx.path_graph(4)
    nx.set_node_attributes(G, {0: [1], 1: [2], 2: [1], 3: [2]}, "a")
    for name in NAMES:
        assert not check(name, G, "a")
        with pytest.raises(NotImplementedError, match="cannot be read"):
            getattr(nxapi, name)(G, "a")


def test_a_node_without_the_value_raises_keyerror_in_the_numeric_name():
    G = nx.path_graph(4)
    nx.set_node_attributes(G, {0: 1, 1: 2, 3: 4}, "a")
    for nodes in [None, [0, 1, 2], [2, 99]]:
        with pytest.raises(KeyError, match="'a'"):
            nx.numeric_assortativity_coefficient(G, "a", nodes=nodes, backend="graphblas")
    # The other names read it as None.
    assert check("attribute_assortativity_coefficient", G, "a")
    assert check("attribute_mixing_matrix", G, "a", mapping={None: 0, 1: 1, 2: 2, 4: 3})


@pytest.mark.parametrize(
    ("nodes", "served"),
    [([1, 99], False), ([99, 1], False), ([slice(0, 2)], False), ([[1]], False), (7, True)],
    ids=repr,
)
def test_numeric_with_nodes_networkx_cannot_look_up(nodes, served):
    # NetworkX raises, each by its own message (a view's lookup words it otherwise), so a
    # node it cannot look up is left to it. A `nodes` it cannot iterate raises here as there.
    G = nx.Graph([(1, 2), ("a", "b"), (1, "b")])
    nx.set_node_attributes(G, 3, "a")
    assert check("numeric_assortativity_coefficient", G, "a", nodes=nodes) is served
    view = nx.subgraph_view(G, filter_node=lambda node: node != 2)
    assert check("numeric_assortativity_coefficient", view, "a", nodes=nodes) is served


class OwnNodes(nx.Graph):
    """A graph class with its own `nodes`, which NetworkX's mixing reads the values through."""

    @property
    def nodes(self):
        return nx.reportviews.NodeView(self)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "case",
    ["attribute None", "callable attribute", "unhashable attribute", "AntiGraph", "own nodes"],
)
def test_declines_what_networkx_reads_another_way(name, case):
    from networkx.algorithms.approximation.kcomponents import _AntiGraph

    G = nx.path_graph(5)
    attribute = "a"
    if case == "attribute None":
        attribute = None
    elif case == "callable attribute":
        attribute = len
    elif case == "unhashable attribute":
        attribute = ["a"]
    elif case == "AntiGraph":
        G = _AntiGraph(G)
    elif case == "own nodes":
        G = OwnNodes(G)
    for node in G:
        G.nodes[node]["a"] = node % 2
    reason = Dispatcher.can_run(name, (G, attribute), {})
    assert isinstance(reason, str)
    with pytest.raises(NotImplementedError) as direct:
        getattr(nxapi, name)(G, attribute)
    assert str(direct.value) == reason
    want = run(getattr(nx, name), G, {"attribute": attribute}, "networkx")
    got = run(getattr(nx, name), G, {"attribute": attribute}, "automatic")
    assert repr(got) == repr(want)


def test_numeric_with_an_iterator_nodes_is_left_to_networkx():
    # NetworkX reads `nodes` twice; the attribute names read it once and are served.
    G = assign(nx.karate_club_graph(), "ints")
    reason = Dispatcher.can_run("numeric_assortativity_coefficient", (G, "a"), {"nodes": iter([])})
    assert "twice" in reason
    want = nx.numeric_assortativity_coefficient(G, "a", nodes=iter([0, 1, 2]), backend="networkx")
    got = automatic("numeric_assortativity_coefficient", G, attribute="a", nodes=iter([0, 1, 2]))
    assert repr(got) == repr(want)
    for name in NAMES[:-1]:
        assert Dispatcher.can_run(name, (G, "a"), {"nodes": iter([])}) is True


@pytest.mark.parametrize("attribute", [1, ("a", 1), True, 2.5])
def test_attribute_names_other_than_strings(attribute):
    G = nx.karate_club_graph()
    for node in G:
        G.nodes[node][attribute] = node % 3
    for name in NAMES:
        assert check(name, G, attribute)


def test_views():
    G = assign(nx.karate_club_graph(), "strings", missing=True)
    D = assign(nx.gn_graph(30, seed=2), "ints that want one slot", missing=True)
    for view in [
        nx.subgraph_view(G, filter_node=lambda node: node % 3 != 0),
        nx.subgraph_view(G, filter_edge=lambda u, v: (u + v) % 4 != 0),
        G.subgraph([5, 1, 7, 3, 0, 33, 32]),
        D.reverse(copy=False),
        nx.subgraph_view(D, filter_node=lambda node: node != 0),
    ]:
        for name, kwargs in calls(view):
            assert check(name, view, "a", **kwargs), (name, kwargs)


def test_direct_calls():
    G = assign(nx.karate_club_graph(), "strings", missing=True)
    for name in NAMES[:-1]:
        want = run(getattr(nx, name), G, {"attribute": "a"}, "networkx")
        got = getattr(nxapi, name)(G, "a")
        got = ("value", list(got) if isinstance(got, Iterator) else got)
        assert_valid(name, G, {"attribute": "a"}, got, want)
    G = assign(nx.karate_club_graph(), "floats")
    want = nx.numeric_assortativity_coefficient(G, "a", backend="networkx")
    assert nxapi.numeric_assortativity_coefficient(G, "a") == pytest.approx(want, rel=REL)
    # This backend's own graph carries no node attributes.
    for name in NAMES:
        with pytest.raises(NotImplementedError, match="does not carry it"):
            getattr(nxapi, name)(ga.Graph.from_networkx(G), "a")


def convert(G, name="attribute_assortativity_coefficient", attribute="a", **kwargs):
    return Dispatcher.convert_from_nx(G, node_attrs={attribute: None}, name=name, **kwargs)


@pytest.mark.parametrize("graph", list(GRAPHS))
def test_the_conversion_holds_the_matrix_from_networkx_does(graph):
    # A conversion cached for these names serves the names that read no node attribute.
    G = assign(GRAPHS[graph](), "strings", missing=True)
    for H in [G, nx.subgraph_view(G, filter_node=lambda node: node != 0)]:
        got = convert(H)
        want = type(got).from_networkx(H)
        assert got._key_to_id == want._key_to_id
        assert got._weight is want._weight is None
        assert got._A.dtype == want._A.dtype
        assert got._A.isequal(want._A, check_dtype=True)
        assert got._A.ss.is_iso == want._A.ss.is_iso


def test_the_conversion_carries_the_values():
    G = nx.Graph([(3, 1), (1, 0), (0, 2), (1, 2)])
    nx.set_node_attributes(G, {3: "x", 0: 1.0, 2: 1}, "a")
    g = convert(G)
    record = g._node_attributes["a"]
    assert record.values == ["x", 1.0]  # 1 is 1.0's key; node 1 holds none
    assert type(record.values[1]) is float
    assert record.codes.to_dense(fill_value=-1).tolist() == [0, -1, 1, 1]
    assert record.objects[3] == 1
    assert type(record.objects[3]) is int
    assert pickle.loads(pickle.dumps(g))._node_attributes["a"].values == ["x", 1.0]  # noqa: S301


def test_a_conversion_for_these_names_serves_the_others():
    G = assign(nx.karate_club_graph(), "strings", missing=True)
    assign(G, "ints", attr="x")
    plain = nx.karate_club_graph()
    automatic("numeric_assortativity_coefficient", G, attribute="x")
    automatic("attribute_assortativity_coefficient", G, attribute="a")
    cache = G.__networkx_cache__["backends"]["graphblas"]
    assert set(cache) == {(False, frozenset({("x", None)})), (False, frozenset({("a", None)}))}
    for name in ["betweenness_centrality", "degree_assortativity_coefficient", "triangles"]:
        assert automatic(name, G) == automatic(name, plain)
    assert len(cache) == 2  # served from one of the two


@pytest.mark.parametrize(
    ("node_attrs", "kwargs", "match"),
    [
        ({"a": None}, {"name": "pagerank"}, "only for the names that read them here"),
        ({"a": None}, {"name": None}, "only for the names that read them here"),
        ({"a": None, "b": None}, {}, "one node attribute"),
        ({"a": 0}, {}, "with no default"),
        ({"a": None}, {"edge_attrs": {"weight": 1}}, "edge data"),
        ({"a": None}, {"preserve_edge_attrs": True}, "edge data"),
    ],
)
def test_other_conversions_with_node_attributes_are_refused(node_attrs, kwargs, match):
    G = assign(nx.path_graph(3), "ints")
    kwargs = {"name": "attribute_assortativity_coefficient", **kwargs}
    with pytest.raises(NotImplementedError, match=match):
        Dispatcher.convert_from_nx(G, node_attrs=node_attrs, **kwargs)


def test_every_name_of_the_mixing_modules_that_reads_values_is_marked():
    for name in NAMES:
        assert getattr(Dispatcher, name)._reads_node_attribute
    for name in [
        "degree_assortativity_coefficient",
        "degree_mixing_dict",
        "degree_mixing_matrix",
        "node_degree_xy",
        "pagerank",
    ]:
        assert not getattr(getattr(Dispatcher, name), "_reads_node_attribute", False)
