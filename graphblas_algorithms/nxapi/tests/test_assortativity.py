"""The degree assortativity names against NetworkX's own answers."""

import itertools
import math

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
        return "value", func(G, backend=backend, **kwargs)
    except NotImplementedError:
        raise
    except Exception as exc:
        return "raised", type(exc), str(exc)


def assert_same(got, want, *, rel=0.0):
    """Equal and of one type throughout; floats within `rel` (bit for bit when 0)."""
    if want[0] == "raised" or got[0] == "raised":
        assert got == want
        return
    got, want = got[1], want[1]
    assert type(got) is type(want)
    if isinstance(want, dict):
        assert list(got) == list(want)  # the same keys, in the same order
        for key in want:
            assert type(key) is type(next(k for k in got if k == key))
            assert_same(("value", got[key]), ("value", want[key]), rel=rel)
    elif isinstance(want, np.ndarray):
        assert got.dtype == want.dtype
        assert got.shape == want.shape
        np.testing.assert_allclose(got, want, rtol=rel, atol=0, equal_nan=True)
    elif isinstance(want, float) and math.isnan(want):
        assert math.isnan(got)
    elif isinstance(want, float) and rel:
        assert math.isclose(got, want, rel_tol=rel, abs_tol=1e-15)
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


def same_as_networkx(name, G, rel=0.0, **kwargs):
    func = getattr(nx, name)
    want = outcome(func, G, kwargs, "networkx")
    got = outcome(func, G, kwargs, "graphblas")
    assert_same(got, want, rel=rel)
    return got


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
    # The same matrix and NetworkX's own reduction of it: the same float, bit for bit.
    same_as_networkx("degree_assortativity_coefficient", GRAPHS[graph](), **kwargs)


@pytest.mark.parametrize(("graph", "kwargs"), list(coefficient_cases()))
def test_degree_pearson_correlation_coefficient(graph, kwargs):
    # SciPy's pearsonr over the same pairs in another order.
    same_as_networkx("degree_pearson_correlation_coefficient", GRAPHS[graph](), rel=1e-12, **kwargs)


def test_the_names_whose_order_a_matrix_cannot_give_are_not_served():
    # NetworkX's `node_degree_xy` yields pairs, and `degree_mixing_dict` takes keys, in the
    # order it walks each node's adjacency, which a matrix does not keep.
    assert not hasattr(Dispatcher, "node_degree_xy")
    assert not hasattr(Dispatcher, "degree_mixing_dict")
    G1, G2 = _two_hubs(1), _two_hubs(2)
    assert nx.degree_mixing_dict(G1) == nx.degree_mixing_dict(G2)
    assert list(nx.degree_mixing_dict(G1)) != list(nx.degree_mixing_dict(G2))


def _order_is_fixed(keys):
    """Whether every filling of a Python set with `keys` iterates them alike (NetworkX's test)."""
    orders = set()
    perms = (
        itertools.permutations(keys)
        if len(keys) <= 6
        else (
            [keys[i] for i in np.random.default_rng(seed).permutation(len(keys))]
            for seed in range(300)
        )
    )
    for perm in perms:
        orders.add(tuple(set(perm)))
        if len(orders) > 1:
            return False
    return True


@pytest.mark.parametrize(("graph", "kwargs"), list(coefficient_cases()))
@pytest.mark.parametrize("normalized", [False, True])
def test_degree_mixing_matrix(graph, kwargs, normalized):
    G = GRAPHS[graph]()
    kwargs = {**kwargs, "normalized": normalized}
    keys = list(nx.degree_mixing_dict(G, **{k: v for k, v in kwargs.items() if k != "normalized"}))
    if _order_is_fixed(keys):
        same_as_networkx("degree_mixing_matrix", G, **kwargs)
    else:
        with pytest.raises(NotImplementedError, match="depends on the graph's adjacency order"):
            nxapi.degree_mixing_matrix(G, **kwargs)
    # With a mapping the order is the caller's.
    mapping = {key: i for i, key in enumerate(sorted(keys, reverse=True))}
    same_as_networkx("degree_mixing_matrix", G, mapping=mapping, **kwargs)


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


def test_degree_mixing_matrix_declines_where_networkxs_order_depends_on_adjacency():
    # The same nodes in the same order and the same edges, so the same matrix here. NetworkX
    # meets degree 9 before 17 in one and after it in the other, and 9 and 17 want one slot.
    G1, G2 = _two_hubs(1), _two_hubs(2)
    assert list(G1) == list(G2)
    assert sorted(map(sorted, G1.edges)) == sorted(map(sorted, G2.edges))
    assert not np.array_equal(nx.degree_mixing_matrix(G1), nx.degree_mixing_matrix(G2))
    for G in [G1, G2]:
        assert Dispatcher.can_run("degree_mixing_matrix", (G,), {}) is True
        with pytest.raises(NotImplementedError, match="depends on the graph's adjacency order"):
            nxapi.degree_mixing_matrix(G)
        assert np.array_equal(automatic("degree_mixing_matrix", G), nx.degree_mixing_matrix(G))
        same_as_networkx("degree_mixing_matrix", G, mapping={1: 0, 2: 1, 9: 2, 17: 3})
    # Karate's degrees are in an order no filling changes.
    same_as_networkx("degree_mixing_matrix", nx.karate_club_graph())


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
    same_as_networkx("degree_pearson_correlation_coefficient", G, rel=1e-12, nodes=nodes, **xy)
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
        ("degree_mixing_matrix", {"nodes": iter([0, 1, 2])}),
        ("degree_mixing_matrix", {"y": None}),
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
        same_as_networkx(name, G, rel=1e-12, x="bogus", y=None)


INEXACT = {
    "floats": lambda: weighted(nx.karate_club_graph(), [0.1, 0.7, 1.3, 0.2, 2.9]),
    "directed floats": lambda: weighted(
        nx.gnp_random_graph(30, 0.2, seed=3, directed=True), [0.1, 0.3]
    ),
}


@pytest.mark.parametrize("graph", list(INEXACT))
def test_inexact_float_weights(graph):
    G = INEXACT[graph]()
    # Degrees as keys: left to NetworkX, whose sums round otherwise.
    for name in [
        "degree_assortativity_coefficient",
        "degree_pearson_correlation_coefficient",
        "degree_mixing_matrix",
    ]:
        with pytest.raises(NotImplementedError, match="round differently"):
            getattr(nxapi, name)(G, weight="weight")
        want = outcome(getattr(nx, name), G, {"weight": "weight"}, "networkx")
        assert_same(outcome(getattr(nx, name), G, {"weight": "weight"}, "automatic"), want)
    # Ratios of sums: the same to rounding.
    for source in SOURCES if G.is_directed() else ["out"]:
        same_as_networkx("average_neighbor_degree", G, rel=1e-12, weight="weight", source=source)
    for source in SOURCES if G.is_directed() else ["in+out"]:
        same_as_networkx(
            "average_degree_connectivity", G, rel=1e-12, weight="weight", source=source
        )


def test_exact_float_weights_are_bit_for_bit():
    # Dyadic weights whose sums FP64 holds: every name serves them exactly.
    G = weighted(nx.karate_club_graph(), [0.5, 0.25, 3.0, 1.125])
    same_as_networkx("degree_assortativity_coefficient", G, weight="weight")
    same_as_networkx("degree_mixing_matrix", G, weight="weight", mapping={})
    same_as_networkx("average_neighbor_degree", G, weight="weight")
    same_as_networkx("average_degree_connectivity", G, weight="weight")
    same_as_networkx("degree_pearson_correlation_coefficient", G, rel=1e-12, weight="weight")


def test_big_integer_weights():
    # Sums past 2**53 are integers here as in NetworkX; quotients of them are rounded once.
    G = weighted(nx.path_graph(5), [2**55 + 1, 3, 2**54 + 7, 5])
    for name in ["average_neighbor_degree", "average_degree_connectivity"]:
        same_as_networkx(name, G, weight="weight")
    keys = sorted({d for _, d in G.degree(weight="weight")})
    for name, kwargs in [
        ("degree_mixing_matrix", {"mapping": {d: i for i, d in enumerate(keys)}}),
        ("degree_assortativity_coefficient", {}),
    ]:
        same_as_networkx(name, G, weight="weight", **kwargs)
    # Left to NetworkX rather than let a 64-bit sum wrap.
    G = weighted(nx.path_graph(5), [2**62])
    for name in ["average_neighbor_degree", "degree_mixing_matrix"]:
        left_to_networkx(name, G, weight="weight")


def _every_name(G, **kwargs):
    """Each name on `G`, compared with NetworkX (the mixing matrix by an explicit mapping)."""
    xy = {"x": "in", "y": "out"} if G.is_directed() else {}
    keys = sorted(nx.degree_mixing_dict(G, weight="weight", **xy))
    mapping = {d: i for i, d in enumerate(keys)}
    same_as_networkx("degree_mixing_matrix", G, weight="weight", mapping=mapping, **xy)
    same_as_networkx("degree_assortativity_coefficient", G, weight="weight", **xy)
    same_as_networkx("degree_pearson_correlation_coefficient", G, rel=1e-12, weight="weight", **xy)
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
    """Past the dense and pair-array bounds the coefficients come from the counts."""
    from graphblas_algorithms.nxapi.assortativity import correlation

    monkeypatch.setattr(correlation, "_DENSE_DEGREES", 0)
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
        xy = {"x": "in", "y": "out"} if directed else {}
        for weight in [None, "weight"]:
            same_as_networkx("degree_assortativity_coefficient", G, weight=weight, **xy)
            same_as_networkx(
                "degree_pearson_correlation_coefficient", G, rel=1e-12, weight=weight, **xy
            )
            same_as_networkx("average_neighbor_degree", G, weight=weight)
            same_as_networkx("average_degree_connectivity", G, weight=weight)
            keys = sorted(nx.degree_mixing_dict(G, weight=weight, **xy))
            mapping = {d: i for i, d in enumerate(keys)}
            same_as_networkx("degree_mixing_matrix", G, weight=weight, mapping=mapping, **xy)
