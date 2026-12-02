"""The degree assortativity names against NetworkX's own answers.

Floats agree within a relative 1e-12 (the assortativity coefficient, which NetworkX reduces
from a dense matrix with some cancellation, within an absolute 1e-12 too, and against Pearson's
r of the pairs taken in rationals); counts, keys, degree pairs and exceptions exactly. The order
of keys, rows and pairs is this backend's own.
"""

import itertools
import math
from collections import Counter
from collections.abc import Iterator
from fractions import Fraction

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms import nxapi
from graphblas_algorithms.interface import Dispatcher

from ._overflow import declined

pytestmark = [
    pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs"),
    pytest.mark.filterwarnings("ignore::RuntimeWarning"),  # numpy's nan from 0 / 0, as there
    pytest.mark.filterwarnings("ignore:An input array is constant"),
]


def weighted(G, values, attr="weight"):
    for (u, v), w in zip(G.edges, itertools.cycle(values), strict=False):
        G.edges[u, v][attr] = w
    return G


def plus(G, *, nodes=(), edges=()):
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    return G


def some_without(G):
    # NetworkX reads a missing attribute as 1.
    G.edges[0, 1]["weight"] = 3
    G.edges[1, 2]["weight"] = 2
    return G


def barrat():
    # NetworkX's test_degree_barrat graph.
    G = nx.star_graph(5)
    G.add_edges_from([(5, 6), (5, 7), (5, 8), (5, 9)])
    G[0][5]["weight"] = 5
    return G


UNDIRECTED = {
    "null": nx.Graph,
    "one node": lambda: nx.empty_graph(1),
    "one self-loop": lambda: nx.Graph([(0, 0)]),
    "one self-loop, float": lambda: weighted(nx.Graph([(0, 0)]), [0.375]),
    "full, float": lambda: weighted(nx.complete_graph(3), [0.5, 0.75, 1.5]),
    "two isolated": lambda: nx.empty_graph(2),
    "one edge": lambda: nx.path_graph(2),
    "path": lambda: nx.path_graph(6),
    "star": lambda: nx.star_graph(5),
    "cycle": lambda: nx.cycle_graph(6),
    "K4": lambda: nx.complete_graph(4),
    "double star": lambda: plus(
        nx.disjoint_union(nx.star_graph(4), nx.star_graph(4)), edges=[(4, 5)]
    ),
    "karate": nx.karate_club_graph,
    "self-loops": lambda: nx.Graph([(0, 0), (0, 1), (1, 1), (1, 2), (2, 3), (3, 3), (3, 4)]),
    "self-loops only": lambda: nx.Graph([(1, 1), (2, 2), (3, 3)]),
    "disconnected, isolated": lambda: plus(nx.path_graph(4), nodes=[9], edges=[(5, 6), (6, 7)]),
    "mixed keys": lambda: nx.Graph([("a", 1), (1, (2, 3)), ((2, 3), "a"), ("a", 2.5), (2.5, "b")]),
    "node order unlike key order": lambda: nx.Graph(
        [(5, 3), (3, 9), (9, 1), (1, 5), (1, 3), (7, 9)]
    ),
    "ints": lambda: weighted(nx.path_graph(6), [2, 7, 1, 8]),
    "halves": lambda: weighted(nx.cycle_graph(7), [0.5, 1.5, 2.0, 0.25]),
    "some edges without": lambda: some_without(nx.path_graph(6)),
    "bools": lambda: weighted(nx.path_graph(5), [True, False, True]),
    "zero weights": lambda: weighted(nx.star_graph(3), [0, 0, 1]),
    "barrat": barrat,
}
DIRECTED = {
    "null directed": nx.DiGraph,
    "one arc": lambda: nx.DiGraph([(1, 2)]),
    "directed self-loop": lambda: nx.DiGraph([(0, 0), (0, 1)]),
    "directed path": lambda: nx.path_graph(5, create_using=nx.DiGraph),
    "directed cycle": lambda: nx.cycle_graph(5, create_using=nx.DiGraph),
    "D": lambda: nx.DiGraph([(0, 2), (0, 3), (1, 3), (2, 3)]),
    "D2": lambda: nx.DiGraph([(0, 3), (1, 0), (1, 2), (2, 4), (4, 1), (4, 3), (4, 2)]),
    "out-star": lambda: nx.DiGraph([(0, i) for i in range(1, 6)]),
    "functional": lambda: nx.DiGraph([(1, 0), (2, 0), (3, 1), (4, 1), (5, 2), (6, 0)]),
    "both ways, isolated": lambda: plus(
        nx.DiGraph([(0, 1), (1, 0), (1, 2), (2, 1), (2, 3)]), nodes=[7]
    ),
    "directed ints": lambda: weighted(
        nx.DiGraph([(0, 1), (1, 2), (2, 0), (0, 2), (3, 0)]), [3, 1, 4]
    ),
    "one directed self-loop, float": lambda: weighted(nx.DiGraph([(0, 0)]), [0.375]),
    "directed halves": lambda: weighted(
        nx.DiGraph([(0, 1), (1, 2), (2, 0), (0, 2), (3, 0), (3, 3)]), [0.5, 1.5, 2.5]
    ),
}
GRAPHS = {**UNDIRECTED, **DIRECTED}
XY = [("out", "in"), ("in", "out"), ("in", "in"), ("out", "out")]
SOURCES = ["in", "out", "in+out"]


def outcome(func, G, kwargs, backend):
    """What a call gives; `backend` "automatic" puts this backend first in the priority."""
    if backend == "automatic":
        return outcome(lambda G, backend, **kw: automatic(func.__name__, G, **kw), G, kwargs, None)
    try:
        rv = func(G, backend=backend, **kwargs)
        if isinstance(rv, Iterator):
            rv = list(rv)  # NetworkX's generator raises as it is read
    except NotImplementedError:
        raise
    except Exception as exc:
        return "raised", type(exc), str(exc)
    return "value", rv


REL = 1e-12
COEFFICIENTS = ["degree_assortativity_coefficient", "degree_pearson_correlation_coefficient"]


def assert_same(got, want, *, rel=REL, types=True):
    """Equal and of one type throughout; floats within `rel`, keys and pairs in any order.

    With `types` False, a number may be an equal number of another type: an int degree may
    come back as a float where some weights are floats and others ints.
    """
    if want[0] == "raised" or got[0] == "raised":
        assert got == want
        return
    got, want = got[1], want[1]
    if types or not isinstance(want, int | float):
        assert type(got) is type(want)
    if isinstance(want, dict):
        assert set(got) == set(want)  # the same keys, in this backend's order
        for key in want:
            if types:
                assert type(key) is type(next(k for k in got if k == key))
            assert_same(("value", got[key]), ("value", want[key]), rel=rel, types=types)
    elif isinstance(want, list):  # pairs of degrees, one per edge, in this backend's order
        assert Counter(got) == Counter(want)
        if types:
            assert Counter(tuple(map(type, p)) for p in got) == Counter(
                tuple(map(type, p)) for p in want
            )
    elif isinstance(want, np.ndarray):
        assert got.dtype == want.dtype
        assert got.shape == want.shape
        np.testing.assert_allclose(got, want, rtol=rel, atol=0, equal_nan=True)
    elif isinstance(want, float) and math.isnan(want):
        assert math.isnan(got)
    elif isinstance(want, float):
        assert got == pytest.approx(want, rel=rel, abs=1e-15)
    else:
        assert got == want


def automatic(name, G, **kwargs):
    """`name` with this backend first in NetworkX's priority: what a decline falls back to."""
    config = nx.config.backend_priority
    before = list(config.algos)
    config.algos = ["graphblas"]
    try:
        return getattr(nx, name)(G, **kwargs)
    finally:
        config.algos = before


def left_to_networkx(name, G, **kwargs):
    """A call whose 64-bit sums could wrap: NetworkX answers it under the priority.

    With `backend="graphblas"` NetworkX raises from this backend's IntegerOverflowError.
    """
    func = getattr(nx, name)
    want = outcome(func, G, kwargs, "networkx")
    assert want[0] == "value"
    assert_same(outcome(func, G, kwargs, "automatic"), want)
    with declined("2\\*\\*63"):
        func(G, backend="graphblas", **kwargs)


def same_as_networkx(name, G, rel=REL, types=True, **kwargs):
    func = getattr(nx, name)
    want = outcome(func, G, kwargs, "networkx")
    got = outcome(func, G, kwargs, "graphblas")
    assert_same(got, want, rel=rel, types=types)
    return got


def pearson(pairs):
    """Pearson's r of the pairs, its sums taken in rationals; nan where a side is constant."""
    n = len(pairs)
    if n == 0:
        return math.nan
    mx = sum(Fraction(x) for x, _ in pairs) / n
    my = sum(Fraction(y) for _, y in pairs) / n
    sxx = sum((x - mx) ** 2 for x, _ in pairs)
    syy = sum((y - my) ** 2 for _, y in pairs)
    if sxx == 0 or syy == 0:
        return math.nan
    return float(sum((x - mx) * (y - my) for x, y in pairs)) / math.sqrt(float(sxx * syy))


def coefficient_as_networkx(name, G, **kwargs):
    """A coefficient within a relative and an absolute 1e-12 of Pearson's r of NetworkX's pairs.

    And of NetworkX's own, except in two cases. Where every x-degree, or every y-degree, is the
    same, it is nan, and NetworkX's is nan too or, where its 0 / 0 has rounded, an infinity (on
    "functional"). Where integer degrees pass 2**31, NetworkX's assortativity coefficient
    squares them in int64, which wraps.
    """
    func = getattr(nx, name)
    want = outcome(func, G, kwargs, "networkx")
    got = outcome(func, G, kwargs, "graphblas")
    if want[0] == "raised" or got[0] == "raised":
        assert got == want
        return
    got, want = got[1], want[1]
    assert type(got) is float
    pairs = list(nx.node_degree_xy(G, **kwargs))
    exact = pearson(pairs)
    if math.isnan(exact):
        assert math.isnan(got)
        assert not math.isfinite(want)
        return
    assert got == pytest.approx(exact, rel=REL, abs=1e-12)
    if max(abs(d) for pair in pairs for d in pair) < 2**31:
        assert got == pytest.approx(want, rel=REL, abs=1e-12)


def sorted_mapping(G, **kwargs):
    """The degrees `degree_mixing_matrix` numbers without a mapping, in increasing order."""
    return {d: i for i, d in enumerate(sorted(nx.degree_mixing_dict(G, **kwargs)))}


def coefficient_cases():
    for graph, build in GRAPHS.items():
        for weight in [None, "weight"]:
            if build().is_directed():
                for x, y in XY:
                    yield graph, {"weight": weight, "x": x, "y": y}
            else:
                yield graph, {"weight": weight}


@pytest.mark.parametrize(("graph", "kwargs"), list(coefficient_cases()))
def test_degree_assortativity_coefficient(graph, kwargs):
    # Pearson's r from the counts in closed form, where NetworkX reduces a dense matrix.
    coefficient_as_networkx("degree_assortativity_coefficient", GRAPHS[graph](), **kwargs)


@pytest.mark.parametrize(("graph", "kwargs"), list(coefficient_cases()))
def test_degree_pearson_correlation_coefficient(graph, kwargs):
    # SciPy's pearsonr over the same pairs in another order.
    coefficient_as_networkx("degree_pearson_correlation_coefficient", GRAPHS[graph](), **kwargs)


@pytest.mark.parametrize(("graph", "kwargs"), list(coefficient_cases()))
def test_node_degree_xy(graph, kwargs):
    # One pair per edge, compared as a multiset: NetworkX yields them along its adjacency.
    same_as_networkx("node_degree_xy", GRAPHS[graph](), **kwargs)


def test_node_degree_xy_reads_nodes_at_the_first_pair():
    # A generator, as NetworkX's: `nodes` is read, and what it raises raised, when the first
    # pair is asked for.
    G = nx.karate_club_graph()
    for backend in ["networkx", "graphblas"]:
        pairs = nx.node_degree_xy(G, nodes=99, backend=backend)
        with pytest.raises(TypeError, match="not iterable"):
            next(pairs)
        nodes = iter([0, 1, 2, 33])
        pairs = nx.node_degree_xy(G, nodes=nodes, backend=backend)
        assert next(nodes) == 0
        assert sorted(pairs) == sorted(nx.node_degree_xy(G, nodes=[1, 2, 33]))


@pytest.mark.parametrize(("graph", "kwargs"), list(coefficient_cases()))
@pytest.mark.parametrize("normalized", [False, True])
def test_degree_mixing_dict(graph, kwargs, normalized):
    same_as_networkx("degree_mixing_dict", GRAPHS[graph](), normalized=normalized, **kwargs)


@pytest.mark.parametrize(("graph", "kwargs"), list(coefficient_cases()))
@pytest.mark.parametrize("normalized", [False, True])
def test_degree_mixing_matrix(graph, kwargs, normalized):
    G = GRAPHS[graph]()
    mapping = sorted_mapping(G, **kwargs)
    # Without a mapping the degrees are numbered in increasing order.
    want = nx.degree_mixing_matrix(G, mapping=mapping, normalized=normalized, **kwargs)
    got = nx.degree_mixing_matrix(G, normalized=normalized, backend="graphblas", **kwargs)
    assert_same(("value", got), ("value", want))
    # With a mapping the order is the caller's.
    mapping = {key: i for i, key in enumerate(sorted(mapping, reverse=True))}
    same_as_networkx("degree_mixing_matrix", G, mapping=mapping, normalized=normalized, **kwargs)


def test_degree_mixing_matrix_mappings():
    G = nx.karate_club_graph()
    degrees = sorted({d for _, d in G.degree})
    for mapping in [
        {d: d for d in range(max(degrees) + 1)},  # NetworkX's docstring example, rows of zeros
        {d: i for i, d in enumerate(degrees[:4])},  # degrees left out
        {d: i for i, d in enumerate([*degrees, 100, -1, "x"])},  # keys no node has
        {2.0: 0, 3.0: 1, 16: 2},  # floats equal to integer degrees
        dict.fromkeys(degrees, 0),  # every degree on one index
        {1: 0, 2: 5},  # an index past the end
        {1: -1, 2: 0},  # a negative index
        {1: True, 2: False},  # bool indices
        {},
    ]:
        for normalized in [False, True]:
            same_as_networkx("degree_mixing_matrix", G, mapping=mapping, normalized=normalized)


def _two_hubs(first):
    """Node 0 joins hubs 1 (degree 9) and 2 (degree 17), `first` added first."""
    G = nx.Graph()
    G.add_nodes_from(range(27))
    G.add_edges_from([(0, first), (0, 3 - first)])
    G.add_edges_from((1, leaf) for leaf in range(3, 11))
    G.add_edges_from((2, leaf) for leaf in range(11, 27))
    return G


@pytest.mark.parametrize(
    "build",
    [
        lambda: _two_hubs(1),
        lambda: _two_hubs(2),
        nx.les_miserables_graph,
        lambda: nx.barabasi_albert_graph(2000, 8, seed=1),
    ],
    ids=["two hubs", "two hubs, other adjacency", "les_miserables", "BA(2000, 8)"],
)
def test_degree_mixing_matrix_is_served_whatever_networkxs_set_order(build):
    # NetworkX numbers these degrees in an order that depends on its adjacency order (two of
    # them want one hash slot); here they are numbered in increasing order.
    G = build()
    assert Dispatcher.can_run("degree_mixing_matrix", (G,), {}) is True
    got = nxapi.degree_mixing_matrix(G)
    assert np.array_equal(got, nx.degree_mixing_matrix(G, mapping=sorted_mapping(G)))
    with_networkx_numbering = nx.degree_mixing_matrix(G)
    assert np.isclose(np.sort(got, axis=None), np.sort(with_networkx_numbering, axis=None)).all()
    assert automatic("degree_mixing_matrix", G).tolist() == got.tolist()


def test_degree_mixing_matrix_reads_an_iterator_once():
    G = nx.karate_club_graph()
    nodes = [0, 1, 2, 3, 33, 32]
    want = nx.degree_mixing_matrix(G, nodes=nodes, mapping=sorted_mapping(G, nodes=nodes))
    assert np.array_equal(nx.degree_mixing_matrix(G, nodes=iter(nodes), backend="graphblas"), want)


@pytest.mark.parametrize("graph", list(GRAPHS))
@pytest.mark.parametrize("weight", [None, "weight"])
def test_average_neighbor_degree(graph, weight):
    G = GRAPHS[graph]()
    if G.is_directed():
        for source, target in itertools.product(SOURCES, SOURCES):
            same_as_networkx(
                "average_neighbor_degree", G, source=source, target=target, weight=weight
            )
    else:
        same_as_networkx("average_neighbor_degree", G, weight=weight)


@pytest.mark.parametrize("graph", list(GRAPHS))
@pytest.mark.parametrize("weight", [None, "weight"])
def test_average_degree_connectivity(graph, weight):
    G = GRAPHS[graph]()
    if G.is_directed():
        for source, target in itertools.product(SOURCES, SOURCES):
            same_as_networkx(
                "average_degree_connectivity", G, source=source, target=target, weight=weight
            )
    else:
        same_as_networkx("average_degree_connectivity", G, weight=weight)


@pytest.mark.parametrize("name", ["average_neighbor_degree", "average_degree_connectivity"])
@pytest.mark.parametrize("directed", [False, True])
def test_invalid_source_and_target(name, directed):
    G = GRAPHS["D2" if directed else "path"]()
    for kwargs in [{"source": "bogus"}, {"target": "bogus"}, {"source": "in"}, {"target": "out"}]:
        same_as_networkx(name, G, **kwargs)


NODES = [
    [1, 2, 4],
    [0, 1, -1],  # a node the graph lacks
    [3, 1, 3, 0],  # a node twice
    (),
    "ab",  # a string is its characters
    {0: "x", 2: "y"},
    [[1]],  # unhashable
    99,  # neither a node nor a sequence
]


@pytest.mark.parametrize("nodes", NODES, ids=repr)
@pytest.mark.parametrize("graph", ["karate", "D2", "mixed keys", "self-loops"])
def test_nodes(nodes, graph):
    G = GRAPHS[graph]()
    xy = {"x": "in", "y": "out"} if G.is_directed() else {}
    same_as_networkx("degree_assortativity_coefficient", G, nodes=nodes, **xy)
    mapping = {d: d for d in range(40)}
    same_as_networkx("degree_mixing_matrix", G, nodes=nodes, mapping=mapping, **xy)
    same_as_networkx("degree_mixing_dict", G, nodes=nodes, **xy)
    same_as_networkx("node_degree_xy", G, nodes=nodes, **xy)
    same_as_networkx("degree_pearson_correlation_coefficient", G, nodes=nodes, **xy)
    same_as_networkx("average_neighbor_degree", G, nodes=nodes)
    same_as_networkx("average_degree_connectivity", G, nodes=nodes)


def test_average_degree_connectivity_of_one_node():
    G = GRAPHS["karate"]()
    for node in [0, 33, 11]:
        same_as_networkx("average_degree_connectivity", G, nodes=node)
    same_as_networkx("average_degree_connectivity", nx.Graph([("ab", "c")]), nodes="ab")


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("degree_assortativity_coefficient", {"nodes": 0}),
        ("degree_assortativity_coefficient", {"nodes": iter([0, 1, 2])}),
        ("degree_assortativity_coefficient", {"x": "in+out"}),
        ("degree_pearson_correlation_coefficient", {"y": "bogus"}),
        ("degree_mixing_matrix", {"x": ["in"]}),
        ("degree_mixing_matrix", {"y": None}),
        ("degree_mixing_dict", {"x": "in+out"}),
        ("node_degree_xy", {"y": "bogus"}),
        ("average_neighbor_degree", {"nodes": 0}),
    ],
)
def test_declines_what_networkx_raises_or_reads_twice(name, kwargs):
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0), (0, 3)])
    reason = Dispatcher.can_run(name, (G,), dict(kwargs))
    assert isinstance(reason, str)
    with pytest.raises(NotImplementedError) as direct:
        getattr(nxapi, name)(G, **kwargs)
    assert str(direct.value) == reason
    # Through the dispatcher NetworkX answers, or raises its own error.
    if isinstance(kwargs.get("nodes"), type(iter([]))):
        want = outcome(getattr(nx, name), G, {**kwargs, "nodes": iter([0, 1, 2])}, "networkx")
        kwargs = {**kwargs, "nodes": iter([0, 1, 2])}
    else:
        want = outcome(getattr(nx, name), G, kwargs, "networkx")
    assert_same(outcome(getattr(nx, name), G, kwargs, "automatic"), want)


def test_undirected_ignores_x_and_y():
    G = GRAPHS["karate"]()
    for name in ["degree_assortativity_coefficient", "degree_pearson_correlation_coefficient"]:
        assert Dispatcher.can_run(name, (G,), {"x": "bogus", "y": None}) is True
        same_as_networkx(name, G, x="bogus", y=None)


INEXACT = {
    "floats": lambda: weighted(nx.karate_club_graph(), [0.1, 0.7, 1.3, 0.2, 2.9]),
    "directed floats": lambda: weighted(
        nx.gnp_random_graph(30, 0.2, seed=3, directed=True), [0.1, 0.3]
    ),
}


@pytest.mark.parametrize("graph", list(INEXACT))
def test_inexact_float_weights(graph):
    G = INEXACT[graph]()
    xy = {"x": "in", "y": "out"} if G.is_directed() else {}
    # Floats of the weighted degrees: served, within a tolerance of NetworkX's.
    for name in COEFFICIENTS:
        assert Dispatcher.can_run(name, (G,), {"weight": "weight"}) is True
        coefficient_as_networkx(name, G, weight="weight", **xy)
    # The weighted degrees as keys: which of them are equal decides the keys and the counts,
    # so these are left to NetworkX, whose sums round otherwise. NetworkX's mixing dict takes
    # its keys from `node_degree_xy`, so that is left to it too.
    for name in ["degree_mixing_matrix", "degree_mixing_dict", "node_degree_xy"]:
        with pytest.raises(NotImplementedError, match="round differently"):
            getattr(nxapi, name)(G, weight="weight", **xy)  # node_degree_xy too, when called
        want = outcome(getattr(nx, name), G, {"weight": "weight", **xy}, "networkx")
        assert_same(outcome(getattr(nx, name), G, {"weight": "weight", **xy}, "automatic"), want)
    # Ratios of sums.
    for source in SOURCES if G.is_directed() else ["out"]:
        same_as_networkx("average_neighbor_degree", G, weight="weight", source=source)
    for source in SOURCES if G.is_directed() else ["in+out"]:
        same_as_networkx("average_degree_connectivity", G, weight="weight", source=source)


def test_dyadic_float_weights():
    # Weights whose sums FP64 holds exactly: the degrees as keys are served too.
    G = weighted(nx.karate_club_graph(), [0.5, 0.25, 3.0, 1.125])
    coefficient_as_networkx("degree_assortativity_coefficient", G, weight="weight")
    same_as_networkx("degree_mixing_matrix", G, weight="weight", mapping={})
    same_as_networkx("degree_mixing_dict", G, weight="weight")
    same_as_networkx("node_degree_xy", G, weight="weight")
    same_as_networkx("average_neighbor_degree", G, weight="weight")
    same_as_networkx("average_degree_connectivity", G, weight="weight")
    same_as_networkx("degree_pearson_correlation_coefficient", G, weight="weight")


def test_big_integer_weights():
    # Sums past 2**53 are integers here as in NetworkX; their quotients agree within rounding.
    G = weighted(nx.path_graph(5), [2**55 + 1, 3, 2**54 + 7, 5])
    for name in ["average_neighbor_degree", "average_degree_connectivity"]:
        same_as_networkx(name, G, weight="weight")
    keys = sorted({d for _, d in G.degree(weight="weight")})
    mapping = {d: i for i, d in enumerate(keys)}
    same_as_networkx("degree_mixing_matrix", G, weight="weight", mapping=mapping)
    same_as_networkx("degree_mixing_dict", G, weight="weight")
    same_as_networkx("node_degree_xy", G, weight="weight")
    # NetworkX squares these degrees in int64 for this one, so it is checked against the pairs.
    coefficient_as_networkx("degree_assortativity_coefficient", G, weight="weight")
    coefficient_as_networkx("degree_pearson_correlation_coefficient", G, weight="weight")
    # Left to NetworkX rather than let a 64-bit sum wrap.
    G = weighted(nx.path_graph(5), [2**62])
    for name in ["average_neighbor_degree", "degree_mixing_matrix", "node_degree_xy"]:
        left_to_networkx(name, G, weight="weight")


def _every_name(G, **kwargs):
    """Each name on `G`, compared with NetworkX (the mixing matrix by an explicit mapping)."""
    xy = {"x": "in", "y": "out"} if G.is_directed() else {}
    keys = sorted(nx.degree_mixing_dict(G, weight="weight", **xy))
    mapping = {d: i for i, d in enumerate(keys)}
    same_as_networkx("degree_mixing_matrix", G, weight="weight", mapping=mapping, **xy)
    same_as_networkx("degree_mixing_dict", G, weight="weight", **xy)
    same_as_networkx("node_degree_xy", G, weight="weight", **xy)
    coefficient_as_networkx("degree_assortativity_coefficient", G, weight="weight", **xy)
    coefficient_as_networkx("degree_pearson_correlation_coefficient", G, weight="weight", **xy)
    sources = SOURCES if G.is_directed() else [None]
    for source, target in itertools.product(sources, sources):
        st = {} if source is None else {"source": source, "target": target}
        same_as_networkx("average_neighbor_degree", G, weight="weight", **st, **kwargs)
        same_as_networkx("average_degree_connectivity", G, weight="weight", **st, **kwargs)


@pytest.mark.parametrize("directed", [False, True])
def test_integer_weights_are_bounded_node_by_node(directed):
    # Over the graph the weights sum past 2**63, but no node's sums come near it.
    G = weighted(
        nx.path_graph(9, create_using=nx.DiGraph if directed else nx.Graph),
        [2**61 + 3, 2**60 + 1],
    )
    _every_name(G)
    # A node named over and over adds up past 2**63, in Python integers as there.
    G = weighted(nx.path_graph(3, create_using=nx.DiGraph if directed else nx.Graph), [2**61])
    _every_name(G, nodes=[1] * 5)


@pytest.mark.parametrize(
    ("graph", "names"),
    [
        # The hub's degree is 2**63.
        (weighted(nx.star_graph(4), [2**61]), ["degree_mixing_matrix", "average_neighbor_degree"]),
        # A self-loop counts twice: 2**63 again.
        (weighted(nx.Graph([(0, 0), (0, 1)]), [2**62, 1]), ["degree_mixing_matrix"]),
        # A leaf's sum of weight times degree is 2**61 * 4.
        (weighted(nx.star_graph(4), [2**61 - 1]), ["average_degree_connectivity"]),
    ],
)
def test_a_sum_that_could_reach_2_63_is_left_to_networkx(graph, names):
    for name in names:
        left_to_networkx(name, graph, weight="weight")
    # On a directed graph a self-loop is one out-edge: 2**62 + 1.
    if graph.number_of_edges() == 2:
        D = weighted(nx.DiGraph([(0, 0), (0, 1)]), [2**62, 1])
        same_as_networkx("average_neighbor_degree", D, weight="weight", target="in")
        # 2**62 times out-degree 2
        left_to_networkx("average_neighbor_degree", D, weight="weight")


def test_in_and_out_neighbors_are_bounded_together():
    # Node 0's weighted degree is 2**61, and each of its two neighbors has out-degree 4, so
    # its sum over both is 2**63 though either alone is 2**62.
    D = nx.DiGraph()
    D.add_edge(2, 0, weight=2**60)
    D.add_edge(0, 1, weight=2**60)
    D.add_weighted_edges_from([(1, leaf, 1) for leaf in "abcd"] + [(2, leaf, 1) for leaf in "xyz"])
    left_to_networkx("average_neighbor_degree", D, source="in+out", target="out", weight="weight")
    same_as_networkx("average_neighbor_degree", D, source="out", target="out", weight="weight")


def test_the_closed_form_scales_tiny_weights(monkeypatch):
    """Past the pair-array bound, weights near 2**-500 must not square to zero."""
    from graphblas_algorithms.nxapi.assortativity import correlation

    monkeypatch.setattr(correlation, "_PAIR_ARRAYS", 0)
    G = nx.karate_club_graph()
    for (u, v), k in zip(G.edges, itertools.cycle([1, 3, 2, 5]), strict=False):
        G.edges[u, v]["weight"] = k * 2.0**-500
    want = nx.degree_pearson_correlation_coefficient(G, weight="weight")
    got = nxapi.degree_pearson_correlation_coefficient(G, weight="weight")
    assert math.isclose(got, want, rel_tol=1e-12)


def test_complex_weights_are_left_to_networkx():
    G = weighted(nx.path_graph(4), [1j, 2])
    for name in ["average_neighbor_degree", "degree_mixing_matrix"]:
        with pytest.raises(NotImplementedError, match="complex"):
            getattr(nxapi, name)(G, weight="weight")


def test_pearson_with_fewer_than_two_pairs():
    # NetworkX 3.7 answers nan; 3.6 lets SciPy (or the unpacking of no pairs) raise.
    for G in [nx.empty_graph(2), nx.DiGraph([(1, 2)]), nx.Graph([(1, 1)]), nx.Graph()]:
        same_as_networkx("degree_pearson_correlation_coefficient", G)


def test_pearson_warns_on_constant_input():
    import scipy as sp

    with pytest.warns(sp.stats.ConstantInputWarning):
        r = nx.degree_pearson_correlation_coefficient(
            GRAPHS["self-loops only"](), backend="graphblas"
        )
    assert math.isnan(r)


def test_from_counts(monkeypatch):
    """Past the pair-array bound the Pearson coefficient comes from the counts too."""
    from graphblas_algorithms.nxapi.assortativity import correlation

    monkeypatch.setattr(correlation, "_PAIR_ARRAYS", 0)
    for graph in ["karate", "D2", "double star", "ints", "directed halves", "path"]:
        G = GRAPHS[graph]()
        for name in ["degree_assortativity_coefficient", "degree_pearson_correlation_coefficient"]:
            want = getattr(nx, name)(G, weight="weight")
            got = getattr(nxapi, name)(G, weight="weight")
            assert type(got) is float
            assert math.isclose(got, want, rel_tol=1e-12, abs_tol=1e-15)
    import scipy as sp

    with pytest.warns(sp.stats.ConstantInputWarning):
        assert math.isnan(nxapi.degree_pearson_correlation_coefficient(GRAPHS["cycle"]()))
    assert math.isnan(nxapi.degree_assortativity_coefficient(GRAPHS["functional"]()))
    for G in [nx.Graph([(1, 1)]), nx.empty_graph(3)]:
        same_as_networkx("degree_pearson_correlation_coefficient", G)


def test_random_graphs():
    rng = np.random.default_rng(7)
    for seed in range(12):
        directed = seed % 2 == 1
        G = nx.gnm_random_graph(40 + seed, 90 + 7 * seed, seed=seed, directed=directed)
        G.add_edges_from((v, v) for v in rng.choice(len(G), 3, replace=False).tolist())
        G.add_nodes_from(range(200, 203))
        choices = [1, 2, 3, 0.5, 4.25]
        weighted(G, [choices[i] for i in rng.integers(len(choices), size=G.number_of_edges())])
        weighted(G, rng.uniform(0.1, 3.0, G.number_of_edges()).tolist(), attr="float")
        xy = {"x": "in", "y": "out"} if directed else {}
        for weight in [None, "weight", "float"]:
            for name in COEFFICIENTS:
                coefficient_as_networkx(name, G, weight=weight, **xy)
            same_as_networkx("average_neighbor_degree", G, weight=weight)
            same_as_networkx("average_degree_connectivity", G, weight=weight)
            if weight == "float":
                continue  # the degrees as keys: left to NetworkX (test_inexact_float_weights)
            # "weight" mixes ints and floats, so NetworkX's degree is an int for some nodes.
            types = weight is None
            same_as_networkx("node_degree_xy", G, weight=weight, types=types, **xy)
            mapping = sorted_mapping(G, weight=weight, **xy)
            same_as_networkx("degree_mixing_matrix", G, weight=weight, mapping=mapping, **xy)
            same_as_networkx("degree_mixing_dict", G, weight=weight, types=types, **xy)
            got = nx.degree_mixing_matrix(G, weight=weight, backend="graphblas", **xy)
            want = nx.degree_mixing_matrix(G, weight=weight, mapping=mapping, **xy)
            assert np.array_equal(got, want)
