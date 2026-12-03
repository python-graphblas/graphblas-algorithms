"""Tests for the NetworkX backend protocol methods in `graphblas_algorithms.interface`."""

import re
import warnings
from decimal import Decimal
from fractions import Fraction

import networkx as nx
import numpy as np
import pytest
from networkx.utils.backends import _registered_algorithms

from graphblas_algorithms.classes import DiGraph, Graph
from graphblas_algorithms.interface import Dispatcher, _declared, _materialize_virtual_adjacency
from graphblas_algorithms.tests._dispatched import dispatcher_functions


class VirtualAdjacency(nx.Graph):
    """A graph that reports a different adjacency from the one it stores.

    The shape of NetworkX's own `_AntiGraph` (the k-components approximation fixture):
    `_adj` holds one graph and the public accessors report its complement. Written out
    here rather than imported so the test states the shape it is about.
    """

    def __getitem__(self, n):
        return {v: {} for v in self._adj if v != n and v not in self._adj[n]}

    def adjacency(self):
        for n in self._adj:
            yield (n, set(self._adj) - set(self._adj[n]) - {n})


def test_multigraph_conversion_is_refused_rather_than_collapsed():
    """`gb.io.from_networkx` adds parallel edges together, so refuse before it can."""
    M = nx.MultiDiGraph()
    M.add_weighted_edges_from([(0, 1, 3.0), (0, 1, 4.0)])
    with pytest.raises(NotImplementedError, match="multigraph"):
        Dispatcher.convert_from_nx(M)


@pytest.mark.parametrize(
    "value",
    [
        3,
        2.5,
        True,
        1 + 2j,
        np.int64(3),
        np.int32(3),
        np.uint8(3),
        np.float64(2.5),
        np.float32(2.5),
        np.bool_(True),
        np.complex128(1 + 2j),
        0,
        0.0,
        False,
        2**63 - 1,
        -(2**63),
    ],
)
def test_every_value_a_matrix_can_hold_still_converts(value):
    """The refusal must not turn away a value the conversion handles.

    numpy integers are the case that matters: `np.int64` does not subclass `int`, and they
    are what `from_pandas_edgelist` produces, so a graph built that way must convert.
    """
    G = nx.Graph([(0, 1, {"cost": value})])
    converted = Dispatcher.convert_from_nx(G, preserve_edge_attrs=True)
    assert converted._A.nvals == 2
    assert converted._A[0, 1].value == value


@pytest.mark.parametrize("value", ["red", None, [1, 2], Decimal("2.5"), Fraction(1, 2)])
def test_a_value_a_matrix_cannot_hold_is_refused(value):
    """Refused before scipy raises ValueError, which NetworkX does not fall back on."""
    G = nx.Graph([(0, 1, {"cost": value})])
    with pytest.raises(NotImplementedError, match="not numeric"):
        Dispatcher.convert_from_nx(G, preserve_edge_attrs=True)


def weighted_triangle(value):
    return nx.Graph([(0, 1, {"weight": value}), (1, 2, {"weight": 1}), (0, 2, {"weight": 2})])


@pytest.mark.parametrize("value", [2**63, -(2**63) - 1, 2**64])
def test_an_int_outside_int64_is_refused_and_declined_for_a_rebuild(value):
    """Scipy raises ValueError for some of them and turns 2**63 into a float."""
    G = weighted_triangle(value)
    with pytest.raises(NotImplementedError, match="outside int64"):
        Dispatcher.convert_from_nx(G, preserve_edge_attrs=True, name="k_truss")
    assert isinstance(Dispatcher.can_run("k_truss", (G, 2), {}), str)


@pytest.mark.parametrize("value", [2**63, -(2**63) - 1, 2**64])
@pytest.mark.parametrize("name", ["k_truss", "union"])
def test_networkx_answers_a_rebuild_of_an_int_outside_int64(name, value, backend_priority):
    args = (weighted_triangle(value), 2) if name == "k_truss" else (weighted_triangle(value),)
    if name == "union":
        args += (nx.Graph([(5, 6, {"weight": 3})]),)
    expected = _registered_algorithms[name](*args, backend="networkx")
    with backend_priority("generators"):
        got = Dispatcher.convert_to_nx(_registered_algorithms[name](*args))
    # repr, since float(2**63) == 2**63
    assert sorted(map(repr, got.edges(data=True))) == sorted(map(repr, expected.edges(data=True)))


# Pairs of weights whose one matrix dtype (what numpy infers for them all) is a float or complex
# that would hold ints NetworkX keeps exact: an int past 2**53 beside a float, some coming back
# as other numbers and some equal but as floats, or values that are all ints.
HELD_AS_FLOATS = {
    "int past 2**53 beside a float": (2**53 + 1, 1.5),
    "negative int past 2**53 beside a float": (-(2**53) - 1, 1.5),
    "int past 2**53 beside a complex": (2**53 + 1, 1j),
    "np.int64 past 2**53 beside np.float64": (np.int64(2**53 + 1), np.float64(1.5)),
    "np.int64 past 2**53 beside np.float32": (np.int64(2**53 + 1), np.float32(1.5)),
    "np.uint64 past 2**63 beside an int": (np.uint64(2**63 + 1), 2),
    "np.uint64 beside a negative np.int64": (np.uint64(2**53 + 1), np.int64(-1)),
    "int past 2**53 beside np.uint64": (2**62 + 1, np.uint64(5)),
    "int past 2**53 beside nan": (2**53 + 1, float("nan")),
    "np.uint64 at 2**63 beside an int": (np.uint64(2**63), 2),
    "int past 2**53, exact as a float, beside a float": (2**62, 0.5),
    "small np.uint64 beside an int": (np.uint64(5), -2),
}
# Both refusals: an int past 2**53 beside a float, and values that are all ints.
AS_FLOATS = r"would hold (those ints )?as floats"
# Pairs whose values come back equal, if not of the same type.
CHANGES_TYPE_ONLY = {
    "int beside a float": (1, 1.5),
    "True beside an int": (True, 2),
    "2**53 beside a float": (2**53, 1.5),
    "int past 2**53 beside an int": (2**53 + 1, 2),
    "np.uint64 beside np.uint64": (np.uint64(2**64 - 1), np.uint64(5)),
}


def weighted_triangle_of(pair):
    return nx.Graph(
        [(0, 1, {"weight": pair[0]}), (1, 2, {"weight": pair[1]}), (0, 2, {"weight": pair[1]})]
    )


@pytest.mark.parametrize("pair", HELD_AS_FLOATS.values(), ids=HELD_AS_FLOATS)
def test_a_rebuild_that_would_hold_ints_as_floats_is_declined(pair):
    G = weighted_triangle_of(pair)
    with pytest.raises(NotImplementedError, match=AS_FLOATS):
        Dispatcher.convert_from_nx(G, preserve_edge_attrs=True, name="k_truss")
    assert re.search(AS_FLOATS, Dispatcher.can_run("k_truss", (G, 2), {}))


@pytest.mark.parametrize("pair", HELD_AS_FLOATS.values(), ids=HELD_AS_FLOATS)
def test_networkx_answers_a_rebuild_that_would_hold_ints_as_floats(pair, backend_priority):
    G = weighted_triangle_of(pair)
    expected = nx.k_truss(G, 2, backend="networkx")
    with backend_priority("generators"):
        got = Dispatcher.convert_to_nx(nx.k_truss(G, 2))
    assert sorted(map(repr, got.edges(data=True))) == sorted(map(repr, expected.edges(data=True)))


@pytest.mark.parametrize("pair", CHANGES_TYPE_ONLY.values(), ids=CHANGES_TYPE_ONLY)
def test_a_rebuild_that_changes_only_a_value_s_type_is_served(pair):
    G = weighted_triangle_of(pair)
    assert Dispatcher.can_run("k_truss", (G, 2), {}) is True
    got = Dispatcher.convert_to_nx(nx.k_truss(G, 2, backend="graphblas"))
    expected = nx.k_truss(G, 2, backend="networkx")
    assert got.number_of_edges() == expected.number_of_edges() == 3
    for u, v, value in expected.edges(data="weight"):
        given = value.item() if isinstance(value, np.generic) else value
        assert got[u][v]["weight"] == given  # Python compares an int and a float exactly


# A call that only reads the weights: NetworkX adds and compares ints as Python ints, exactly,
# where a float matrix rounds. Each reader below answers a + b for the pair (a, b).
READ_AS_FLOATS = {
    "uint64-range int beside a negative int": (2**63 + 1, -1),
    "2**63 beside 1": (2**63, 1),
    "int past 2**53 beside a float": (2**53 + 1, 0.5),
    "np.uint64 at 2**63 beside an int": (np.uint64(2**63), 2),
    "int below 2**53 beside an np.uint64": (2**53 - 1, np.uint64(4)),
}
READ_SERVED = {
    "int beside a float": (1, 1.5),
    "2**53 beside a float": (2**53, 1.5),
    "True beside an int": (True, 2),
    "int past 2**53 beside an int": (2**53 + 1, 2),
}
READERS = {
    "cut_size": lambda f, G, **kw: f(G, [0], [1, 3], weight="weight", **kw),
    "volume": lambda f, G, **kw: f(G, [0], weight="weight", **kw),
    "bellman_ford_path_length": lambda f, G, **kw: f(G, 0, 2, weight="weight", **kw),
}


# Names whose answers are floats: served on these weights, within a float's rounding.
FLOAT_READERS = {
    "pagerank": lambda f, G, **kw: f(G, weight="weight", **kw),
    "closeness_centrality": lambda f, G, **kw: f(G, distance="weight", **kw),
    "conductance": lambda f, G, **kw: f(G, [0], [1, 3], weight="weight", **kw),
}


def read_graph_of(pair):
    a, b = pair
    return nx.DiGraph([(0, 1, {"weight": a}), (1, 2, {"weight": b}), (0, 3, {"weight": b})])


@pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")
@pytest.mark.parametrize("pair", READ_AS_FLOATS.values(), ids=READ_AS_FLOATS)
@pytest.mark.parametrize("name", sorted(READERS))
def test_a_read_that_would_hold_ints_as_floats_is_left_to_networkx(name, pair, backend_priority):
    """The conversion is kept and marked, and the call declines before it reads an argument."""
    G = Dispatcher.convert_from_nx(read_graph_of(pair), edge_attrs={"weight": 1}, name=name)
    assert re.search(AS_FLOATS, G._ints_as_floats)
    with pytest.raises(NotImplementedError, match=AS_FLOATS):
        READERS[name](getattr(Dispatcher, name), G)
    func = getattr(nx, name)
    want = READERS[name](func, read_graph_of(pair), backend="networkx")
    G = read_graph_of(pair)
    with backend_priority("algos"):
        assert repr(READERS[name](func, G)) == repr(want)  # NetworkX's, exact
        # A second call is given NetworkX's cached conversion, declines again, and NetworkX
        # answers again.
        assert repr(READERS[name](func, G)) == repr(want)


@pytest.mark.parametrize("pair", [(2**53 + 1, 1j), (np.int64(2**53 + 1), np.complex64(1j))])
def test_a_read_that_would_hold_an_int_past_2_53_as_a_complex_is_declined(pair):
    G = Dispatcher.convert_from_nx(read_graph_of(pair), edge_attrs={"weight": 1}, name="volume")
    with pytest.raises(NotImplementedError, match=AS_FLOATS):
        Dispatcher.volume(G, [0], weight="weight")


@pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")
@pytest.mark.parametrize("pair", READ_AS_FLOATS.values(), ids=READ_AS_FLOATS)
def test_edge_data_given_back_from_ints_held_as_floats_is_left_to_networkx(pair, backend_priority):
    want = list(nx.edge_boundary(read_graph_of(pair), [0], data="weight", backend="networkx"))
    with pytest.raises(NotImplementedError):
        list(nx.edge_boundary(read_graph_of(pair), [0], data="weight", backend="graphblas"))
    with backend_priority("algos"):
        got = list(nx.edge_boundary(read_graph_of(pair), [0], data="weight"))
    assert repr(got) == repr(want)


# Of one sign, so that their sums, rounded, do not cancel.
READ_AS_FLOATS_OF_ONE_SIGN = {
    key: pair for key, pair in READ_AS_FLOATS.items() if min(pair) >= 0 or max(pair) <= 0
}


@pytest.mark.parametrize(
    "pair", READ_AS_FLOATS_OF_ONE_SIGN.values(), ids=READ_AS_FLOATS_OF_ONE_SIGN
)
@pytest.mark.parametrize("name", sorted(FLOAT_READERS))
def test_a_float_answer_is_served_on_ints_held_as_floats(name, pair):
    func = getattr(nx, name)
    want = FLOAT_READERS[name](func, read_graph_of(pair), backend="networkx")
    got = FLOAT_READERS[name](func, read_graph_of(pair), backend="graphblas")
    if isinstance(want, dict):
        assert got.keys() == want.keys()
    assert got == pytest.approx(want, rel=1e-12)


@pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")
@pytest.mark.parametrize("first", ["exact", "float"])
def test_names_share_the_cached_conversion_of_ints_held_as_floats(first, backend_priority):
    """Either name may come first: the exact one declines on the cache, the float one is served."""
    pair = READ_AS_FLOATS["int past 2**53 beside a float"]
    G = read_graph_of(pair)
    exact = READERS["bellman_ford_path_length"]
    floats = FLOAT_READERS["pagerank"]
    want_exact = exact(nx.bellman_ford_path_length, read_graph_of(pair), backend="networkx")
    want_float = floats(nx.pagerank, read_graph_of(pair), backend="networkx")
    calls = [
        lambda: exact(nx.bellman_ford_path_length, G) == want_exact,
        lambda: floats(nx.pagerank, G, backend="graphblas") == pytest.approx(want_float),
    ]
    with backend_priority("algos"):
        for call in calls if first == "exact" else calls[::-1]:
            assert call()
        assert calls[0]()


S, T = [0, 1, 2], [3, 4, 5, 6]
# Every name in `_FLOAT_ANSWERS`, called on the graphs below.
FLOAT_ANSWERS = {
    "adjacency_matrix": lambda G, **kw: nx.adjacency_matrix(G, **kw).toarray(),
    "average_clustering": lambda G, **kw: nx.average_clustering(G, weight="weight", **kw),
    "average_neighbor_degree": lambda G, **kw: nx.average_neighbor_degree(G, weight="weight", **kw),
    "average_shortest_path_length": lambda G, **kw: nx.average_shortest_path_length(
        G, weight="weight", method="bellman-ford", **kw
    ),
    "closeness_centrality": lambda G, **kw: nx.closeness_centrality(G, distance="weight", **kw),
    "clustering": lambda G, **kw: nx.clustering(G, weight="weight", **kw),
    "conductance": lambda G, **kw: nx.conductance(G, S, T, weight="weight", **kw),
    "degree_assortativity_coefficient": lambda G, **kw: nx.degree_assortativity_coefficient(
        G, weight="weight", **kw
    ),
    "degree_pearson_correlation_coefficient": (
        lambda G, **kw: nx.degree_pearson_correlation_coefficient(G, weight="weight", **kw)
    ),
    "directed_modularity_matrix": lambda G, **kw: nx.directed_modularity_matrix(
        G, weight="weight", **kw
    ),
    "edge_expansion": lambda G, **kw: nx.edge_expansion(G, S, T, weight="weight", **kw),
    "eigenvector_centrality": lambda G, **kw: nx.eigenvector_centrality(
        G, weight="weight", max_iter=5000, tol=1e-13, **kw
    ),
    "google_matrix": lambda G, **kw: nx.google_matrix(G, weight="weight", **kw),
    "group_closeness_centrality": lambda G, **kw: nx.group_closeness_centrality(
        G, S, weight="weight", **kw
    ),
    "harmonic_centrality": lambda G, **kw: nx.harmonic_centrality(G, distance="weight", **kw),
    "harmonic_diameter": lambda G, **kw: nx.harmonic_diameter(G, weight="weight", **kw),
    "hits": lambda G, **kw: nx.hits(G, max_iter=5000, tol=1e-13, **kw),
    "katz_centrality": lambda G, **kw: nx.katz_centrality(
        G, alpha=1e-20, weight="weight", max_iter=5000, **kw
    ),
    "laplacian_matrix": lambda G, **kw: nx.laplacian_matrix(G, weight="weight", **kw).toarray(),
    "mixing_expansion": lambda G, **kw: nx.mixing_expansion(G, S, T, weight="weight", **kw),
    "modularity": lambda G, **kw: nx.community.modularity(G, [S, T], weight="weight", **kw),
    "modularity_matrix": lambda G, **kw: nx.modularity_matrix(G, weight="weight", **kw),
    "normalized_cut_size": lambda G, **kw: nx.normalized_cut_size(G, S, T, weight="weight", **kw),
    "normalized_laplacian_matrix": lambda G, **kw: nx.normalized_laplacian_matrix(
        G, weight="weight", **kw
    ).toarray(),
    "overlapping_modularity": lambda G, **kw: nx.community.overlapping_modularity(
        G, [S, [*T, 0]], weight="weight", **kw
    ),
    "pagerank": lambda G, **kw: nx.pagerank(G, weight="weight", tol=1e-14, max_iter=5000, **kw),
    "tournament_matrix": lambda G, **kw: nx.tournament.tournament_matrix(G, **kw).toarray(),
}
# Names that leave weighted calls to NetworkX for reasons of their own, in `can_run`, before the
# sign is asked.
CAN_RUN_DECLINES = {"group_closeness_centrality": "unweighted here"}
# NetworkX's degree_assortativity_coefficient squares integer degrees in int64, which wraps past
# 2**31, as these are; here it is Pearson's r of the degree pairs, as NetworkX's
# degree_pearson_correlation_coefficient gives it.
SAME_ANSWER_AS = {"degree_assortativity_coefficient": "degree_pearson_correlation_coefficient"}
# Declined, NetworkX's degree_pearson_correlation_coefficient reads this backend's node_degree_xy,
# whose pairs come in another order, so its pearsonr may differ in the last bits.
PAIRS_IN_ANOTHER_ORDER = {"degree_pearson_correlation_coefficient"}
# Where negative weights mean something to NetworkX other than a shortest path or a degree's
# square root: sums and the matrices.
NEGATIVE_WEIGHTS_READ_AS_SUMS = {
    "adjacency_matrix",
    "average_neighbor_degree",
    "conductance",
    "directed_modularity_matrix",
    "edge_expansion",
    "laplacian_matrix",
    "mixing_expansion",
    "modularity",
    "modularity_matrix",
    "normalized_cut_size",
    "overlapping_modularity",
    "tournament_matrix",
}


def weighted_cycle(weights, *, directed):
    """A 7-cycle with two chords, weighed in turn by `weights`."""
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(range(7))
    pairs = [(i, (i + 1) % 7) for i in range(7)] + [(0, 3), (2, 5), (4, 1)]
    for k, (u, v) in enumerate(pairs):
        G.add_edge(u, v, weight=weights[k % len(weights)])
    return G


def cancelling(*, directed, kind):
    """Ints of both signs whose float sums cancel where NetworkX's exact sums do not.

    "held as floats" and "ints": the cut from S to T weighs exactly 4, from 2**60 + 4, which a
    float holds as 2**60, and -2**60, so a float sum makes it 0. Two other weights are floats
    in the first, so that the matrix holds the ints as floats; in the second it holds ints,
    which the names with float answers add as floats. "small ints": every weight is within
    2**53, but the degrees of 3 and 4 sum to 2**53 + 5, which a float holds as 2**53 + 4.
    """
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(range(7))
    if kind == "small ints":
        G.add_edges_from([(0, 1), (1, 2), (3, 4), (4, 5), (5, 6)], weight=1)
        big, cancel = 2**52 + 1, -(2**52)
        G.add_weighted_edges_from(
            [(0, 3, big), (1, 4, big), (2, 5, big), (0, 6, cancel), (1, 6, cancel), (2, 6, cancel)]
        )
        return G
    ints = kind == "ints"
    G.add_weighted_edges_from(
        [
            (0, 1, 1 if ints else 0.5),
            (1, 2, 3),
            (2, 3, 2**60 + 4),
            (1, 4, -(2**60)),
            (3, 4, 5 if ints else 1.5),
            (4, 5, 2**60 + 1),
            (5, 6, -(2**60)),
            (6, 3, 2),
            (2, 0, -1),
        ]
    )
    return G


CANCELLING = ["held as floats", "ints", "small ints"]
# Weights whose float sums cannot cancel, so that the names with float answers serve them.
SERVED = {
    "positive held as floats": [2**53 + 1, 1.5, 2**60 + 3, 2.5, 7, 2**55 + 1, 3.0],
    "negative held as floats": [-(2**53) - 1, -1.5, -(2**60) - 3, -2.5, 0, -(2**55) - 1, -3.0],
    "positive ints": [2**53 + 1, 3, 2**60 + 3, 5, 7, 2**55 + 1, 2],
    "negative ints": [-(2**53) - 1, -3, -(2**60) - 3, -5, 0, -(2**55) - 1, -2],
    "small ints of both signs": [2**40 + 1, -3, 5, -(2**40), 7, 1, -2],
}


def outcome(call):
    """A comparable record of what `call()` gives: its value with full precision, or its error."""
    try:
        value = call()
    except NotImplementedError:
        raise
    except Exception as exc:
        return "raised", type(exc), str(exc)
    if isinstance(value, np.ndarray):
        value = value.tolist()
    elif isinstance(value, tuple):
        value = [dict(part) for part in value]
    return "value", repr(value)


def answer(call):
    """`call()`'s value, or the error it raises but NotImplementedError."""
    try:
        return call()
    except NotImplementedError:
        raise
    except Exception as exc:
        return exc


def known(name, G):
    if name not in _registered_algorithms:
        pytest.skip(f"{name} is not dispatched by this NetworkX")
    want = outcome(lambda: FLOAT_ANSWERS[name](G, backend="networkx"))
    if want[0] == "raised" and want[1] is nx.NetworkXNotImplemented:
        pytest.skip(f"{name} is not for this kind of graph")
    return want


def causes(exc):
    while exc is not None:
        yield str(exc)
        exc = exc.__cause__ or exc.__context__


def assert_declined(name, G, reason):
    """The call declines: in `can_run` for the names that decline weights there, else at call."""
    if name in CAN_RUN_DECLINES:
        call = FLOAT_ANSWERS[name]
        assert CAN_RUN_DECLINES[name] in Dispatcher.can_run(name, (G, S), {"weight": "weight"})
        with pytest.raises(NotImplementedError):
            call(G, backend="graphblas")
        return
    with pytest.raises(NotImplementedError) as declined:
        FLOAT_ANSWERS[name](G, backend="graphblas")
    assert any(reason in message for message in causes(declined.value))


def exact_copy(G):
    """`G` with every weight a Fraction, so that NetworkX's sums and comparisons are exact."""
    H = G.__class__()
    H.add_nodes_from(G)
    H.add_weighted_edges_from((u, v, Fraction(w)) for u, v, w in G.edges(data="weight"))
    return H


@pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")
@pytest.mark.parametrize("kind", CANCELLING)
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("name", sorted(FLOAT_ANSWERS))
def test_a_float_answer_on_weights_whose_float_sums_cancel_is_left_to_networkx(
    name, directed, kind, backend_priority
):
    """Their float sums cancel to anything, so the call declines and NetworkX answers, exactly."""
    G = cancelling(directed=directed, kind=kind)
    want = known(name, G)
    H = Dispatcher.convert_from_nx(G, edge_attrs={"weight": 1}, name=name)
    held_as_floats = kind == "held as floats"
    assert re.search(AS_FLOATS if held_as_floats else "sum past 2[*][*]52", H._float_sums_cancel)
    assert hasattr(H, "_ints_as_floats") is held_as_floats
    assert_declined(name, G, "weights of both signs")
    if outcome(lambda: FLOAT_ANSWERS[name](G, backend="networkx")) != want:
        pytest.skip(f"NetworkX's {name} gives another answer each call (scipy's svds before 3.7)")
    with backend_priority("algos"):
        for _ in range(2):  # the second from the cached conversion
            got = outcome(lambda: FLOAT_ANSWERS[name](G))
            if name in PAIRS_IN_ANOTHER_ORDER and got[0] == want[0] == "value":
                assert float(got[1]) == pytest.approx(float(want[1]), rel=1e-12)
            else:
                assert got == want


@pytest.mark.parametrize("kind", ["held as floats", "ints"])
def test_cancelling_weights_change_the_answer(kind):
    """Why: NetworkX's exact sums against float sums of the same weights."""
    G = cancelling(directed=False, kind=kind)
    assert nx.cut_size(G, S, T, weight="weight", backend="networkx") == 4
    assert nx.edge_expansion(G, S, T, weight="weight", backend="networkx") == 4 / 3
    F = nx.Graph()
    F.add_weighted_edges_from((u, v, float(w)) for u, v, w in G.edges(data="weight"))
    assert nx.edge_expansion(F, S, T, weight="weight", backend="networkx") == 0.0


def close(got, want, rel):
    """`got` within `rel` of `want`, relative to the largest of `want`'s values."""
    if isinstance(want, dict):
        assert got.keys() == want.keys()
        got, want = list(got.values()), list(want.values())
    elif isinstance(want, tuple):
        for g, w in zip(got, want, strict=True):
            close(g, w, rel)
        return
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    assert got.shape == want.shape
    scale = np.max(np.abs(want), initial=0.0) or 1.0
    np.testing.assert_allclose(got, want, rtol=0, atol=rel * scale)


@pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")
@pytest.mark.parametrize("weights", SERVED.values(), ids=SERVED)
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("name", sorted(FLOAT_ANSWERS))
def test_a_float_answer_on_weights_whose_float_sums_cannot_cancel_is_served(
    name, directed, weights
):
    """Their sums round by a few parts in 2**53: within 1e-9, `hits` iterating to a tolerance."""
    if min(weights) < 0 and name not in NEGATIVE_WEIGHTS_READ_AS_SUMS:
        pytest.skip("a negative length or degree is another matter")
    G = weighted_cycle(weights, directed=directed)
    known(name, G)
    H = Dispatcher.convert_from_nx(G, edge_attrs={"weight": 1}, name=name)
    held_as_floats = any(isinstance(w, float) for w in weights)
    if held_as_floats:
        assert re.search(AS_FLOATS, H._ints_as_floats)
    else:
        assert not hasattr(H, "_ints_as_floats")
    assert not hasattr(H, "_float_sums_cancel")
    if name in CAN_RUN_DECLINES:
        assert_declined(name, G, None)
        return
    reference = FLOAT_ANSWERS[SAME_ANSWER_AS.get(name, name)]
    want = answer(lambda: reference(G, backend="networkx"))
    if isinstance(want, Exception):
        # NetworkX's Bellman-Ford and Dijkstra can fail on ints past 2**53 beside floats, which
        # they add and compare as both; with every weight a Fraction they do not.
        want = answer(lambda: reference(exact_copy(G), backend="networkx"))
    again = answer(lambda: reference(G, backend="networkx"))
    if not isinstance(want, Exception) and not isinstance(again, Exception):
        try:
            close(again, want, 1e-9)
        except AssertionError:
            pytest.skip(
                f"NetworkX's {name} gives another answer each call (scipy's svds before 3.7)"
            )
    got = answer(lambda: FLOAT_ANSWERS[name](G, backend="graphblas"))
    if isinstance(want, Exception):
        # The power iterations do not converge on these, here or in NetworkX.
        assert type(got).__name__ == type(want).__name__
    else:
        close(got, want, 1e-9)


def weighted_path(weights, *, directed):
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_weighted_edges_from((i, i + 1, w) for i, w in enumerate(weights))
    return G


RECORDED = {
    "held-as-floats-nonnegative": ([2**60, 0.5, 0], True, False),
    "held-as-floats-nonpositive": ([-(2**60), -0.5, 0], True, False),
    "held-as-floats-both-signs": ([2**60, -0.5], True, True),
    "small-held-as-floats-both-signs": ([np.uint64(3), -2], True, True),
    "held-as-complex": ([2**60, 1j], True, True),  # a complex value has no sign
    "floats-past-2-53-both-signs": ([2.0**60, -0.5], True, False),  # NetworkX adds floats
    "ints-nonnegative": ([2**60, 1, 0], True, False),
    "ints-nonpositive": ([-(2**60), -1, 0], True, False),
    "one-int-past-2-53": ([2**53 + 1, -1], True, True),
    "one-int-below-minus-2-53": ([1, -(2**53) - 1], True, True),
    "ints-summing-to-2-52": ([2**51, -(2**51)], True, False),
    "ints-summing-past-2-52": ([2**51 + 1, -(2**51)], True, True),
    "undirected-each-edge-held-twice": ([2**50 + 1, -(2**50)], False, True),
    "many-small-ints": ([2**52 + 1] * 3 + [-(2**52)] * 3, True, True),
}


@pytest.mark.parametrize(("weights", "directed", "cancel"), RECORDED.values(), ids=RECORDED)
def test_the_conversion_records_whether_float_sums_of_the_weights_can_cancel(
    weights, directed, cancel
):
    """Ints held as floats of both signs, or ints of both signs whose sizes sum past 2**52."""
    import pickle

    G = weighted_path(weights, directed=directed)
    H = Dispatcher.convert_from_nx(G, edge_attrs={"weight": 1}, name="pagerank")
    assert hasattr(H, "_float_sums_cancel") is cancel
    assert hasattr(pickle.loads(pickle.dumps(H)), "_float_sums_cancel") is cancel  # noqa: S301


@pytest.mark.parametrize("pair", READ_SERVED.values(), ids=READ_SERVED)
@pytest.mark.parametrize("name", sorted(READERS))
def test_a_read_whose_ints_stay_exact_is_served(name, pair):
    """Ints that fit 53 bits are exact as floats; ints beside ints stay ints."""
    func = getattr(nx, name)
    want = READERS[name](func, read_graph_of(pair), backend="networkx")
    got = READERS[name](func, read_graph_of(pair), backend="graphblas")
    assert type(got) is type(want)
    assert got == want


# GraphBLAS has no type for these; a long double that is a double on this platform is not one.
FOREIGN = {"timedelta64": np.timedelta64(5, "s"), "datetime64": np.datetime64("2020-01-01")}
FOREIGN.update(
    (t.__name__, t(1.5))
    for t in (np.longdouble, np.clongdouble)
    if t not in (np.float64, np.complex128)
)
FOREIGN_PAIRS = {f"{name} alone": (v, v) for name, v in FOREIGN.items()}
FOREIGN_PAIRS.update(
    (f"int past 2**53 beside {name}", (2**53 + 1, v)) for name, v in FOREIGN.items()
)


@pytest.mark.parametrize("pair", FOREIGN_PAIRS.values(), ids=FOREIGN_PAIRS)
def test_a_numpy_time_or_a_long_double_is_declined_for_a_rebuild(pair, backend_priority):
    """`int()` of a `timedelta64`, which subclasses `np.integer`, raises TypeError."""
    G = weighted_triangle_of(pair)
    assert "not numeric" in Dispatcher.can_run("k_truss", (G, 2), {})
    expected = nx.k_truss(G, 2, backend="networkx")
    with backend_priority("generators"):
        got = Dispatcher.convert_to_nx(nx.k_truss(G, 2))
    assert sorted(map(repr, got.edges(data=True))) == sorted(map(repr, expected.edges(data=True)))


def test_a_float16_weight_falls_back_through_the_conversion(backend_priority):
    """The converter has no float16, and its ValueError becomes NotImplementedError."""
    G = weighted_triangle_of((np.float16(1.5), np.float16(2.5)))
    expected = nx.k_truss(G, 2, backend="networkx")
    with backend_priority("generators"):
        got = Dispatcher.convert_to_nx(nx.k_truss(G, 2))
    assert sorted(map(repr, got.edges(data=True))) == sorted(map(repr, expected.edges(data=True)))


@pytest.mark.parametrize("value", [-(2**63) - 1, 2**64, "red", None])
def test_a_weight_the_conversion_cannot_hold_is_refused_for_any_name(value):
    """Not only for a rebuild: scipy's ValueError is not one NetworkX falls back on."""
    G = nx.DiGraph([(0, 1, {"weight": value}), (1, 2, {"weight": 1})])
    with pytest.raises(NotImplementedError, match="cannot hold"):
        Dispatcher.convert_from_nx(G, edge_attrs={"weight": 1}, name="pagerank")


@pytest.mark.parametrize("value", [-(2**63) - 1, 2**64])
def test_networkx_answers_a_weight_the_conversion_cannot_hold(value, backend_priority):
    G = nx.DiGraph([(0, 1, {"weight": value}), (1, 2, {"weight": 1}), (2, 0, {"weight": 1})])
    expected = nx.volume(G, [0, 1], weight="weight", backend="networkx")
    with backend_priority("algos"):
        assert nx.volume(G, [0, 1], weight="weight") == expected


def test_a_non_graph_first_argument_is_declined_and_refused():
    nodes = nx.path_graph(3).nodes()
    assert isinstance(Dispatcher.can_run("is_simple_path", (nodes, [0, 1]), {}), str)
    with pytest.raises(NotImplementedError, match="not a graph"):
        Dispatcher.convert_from_nx(nodes)


def test_planar_embedding_converts_the_way_it_answers_is_directed():
    """Believe the graph, not the class it inherits from.

    `PlanarEmbedding` subclasses `DiGraph` and reports `is_directed()` False, so
    `isinstance` and the graph itself disagree.
    """
    P = nx.PlanarEmbedding()
    P.add_half_edge(0, 1)
    P.add_half_edge(1, 0)
    assert isinstance(P, nx.DiGraph)
    assert not P.is_directed()
    converted = Dispatcher.convert_from_nx(P)
    assert isinstance(converted, Graph)
    assert not isinstance(converted, DiGraph)


def test_convert_to_nx_returns_anything_that_is_not_a_backend_graph_unchanged():
    obj = object()
    assert Dispatcher.convert_to_nx(obj) is obj
    assert isinstance(
        Dispatcher.convert_to_nx(Dispatcher.convert_from_nx(nx.path_graph(3))), nx.Graph
    )


def test_virtual_adjacency_is_read_through_the_public_adjacency():
    G = VirtualAdjacency([(0, 1), (1, 2), (2, 3), (3, 4)])  # `_adj`; the public view complements it
    public = {frozenset((n, v)) for n in G for v in G[n]}
    stored = {frozenset(e) for e in G.edges}
    assert public != stored  # otherwise the test cannot tell the two apart
    converted = {
        frozenset(e) for e in Dispatcher.convert_to_nx(Dispatcher.convert_from_nx(G)).edges
    }
    assert converted == public


def test_an_ordinary_graph_is_not_snapshotted():
    """Identity, since a snapshot of a path graph has the same edges."""
    G = nx.path_graph(4)
    assert _materialize_virtual_adjacency(G) is G


def test_antigraph_is_the_live_virtual_adjacency_case():
    """NetworkX's own fixture, the reason the snapshot exists."""
    anti = pytest.importorskip("networkx.algorithms.approximation.kcomponents")
    G = anti._AntiGraph(nx.complement(nx.gnp_random_graph(20, 0.8, seed=42)))
    public = {frozenset((u, v)) for u in G for v in G[u]}
    assert {frozenset(e) for e in G.edges} != public  # `edges` iterates the stored `_adj`
    converted = Dispatcher.convert_to_nx(Dispatcher.convert_from_nx(G))
    assert {frozenset(e) for e in converted.edges} == public


def test_multigraph_declined_in_any_graph_argument():
    """`compose(G, H)` with a multigraph second: the first argument alone is not enough."""
    G = nx.Graph([(0, 1)])
    H = nx.MultiGraph([(1, 2)])
    assert isinstance(Dispatcher.can_run("compose", (G, H), {}), str)
    assert isinstance(Dispatcher.can_run("compose", (H, G), {}), str)
    assert isinstance(Dispatcher.can_run("compose", (G,), {"H": H}), str)
    assert Dispatcher.can_run("compose", (G, nx.Graph([(1, 2)])), {}) is True


def test_a_graph_class_argument_is_not_asked_whether_it_is_a_multigraph():
    """`create_using=nx.MultiGraph` passes the class; its methods are unbound."""
    assert Dispatcher.can_run("compose", (nx.Graph(), nx.MultiGraph), {}) is True


def a_weight_function(u, v, data):
    return 1.0


def test_a_callable_weight_is_declined_when_passed_positionally():
    """`weight` is `args[1]` here, which `can_run` reads by binding to the signature."""
    G = nx.complete_graph(3)
    name = "floyd_warshall_predecessor_and_distance"
    assert isinstance(Dispatcher.can_run(name, (G, a_weight_function), {}), str)
    assert isinstance(Dispatcher.can_run(name, (G,), {"weight": a_weight_function}), str)
    assert Dispatcher.can_run(name, (G, "cost"), {}) is True


def _weight_call(name, value):
    [parameter] = _declared(name).attribute_parameters
    return Dispatcher.can_run(name, (nx.path_graph(3),), {parameter: value})


@pytest.mark.parametrize(
    "value", [a_weight_function, True, False], ids=["callable", "True", "False"]
)
@pytest.mark.parametrize(
    "name",
    [
        "adjacency_matrix",
        "bellman_ford_path_length",
        "clustering",
        "cut_size",
        "ego_graph",
        "eigenvector_centrality",
        "floyd_warshall",
        "katz_centrality",
        "pagerank",
    ],
)
def test_a_callable_or_a_bool_is_declined_for_every_name_that_names_an_attribute(name, value):
    """A matrix holds numbers read from one attribute.

    NetworkX applies a callable, and looks for an attribute named `True` when given a bool.
    """
    assert isinstance(_weight_call(name, value), str)


@pytest.mark.parametrize("value", ["weight", None], ids=["a string", "None"])
@pytest.mark.parametrize(
    "name",
    [
        "bellman_ford_path_length",
        "ego_graph",
        "eigenvector_centrality",
        "katz_centrality",
        "pagerank",
    ],
)
def test_an_attribute_name_or_none_is_served(name, value):
    assert _weight_call(name, value) is True


def _attribute_parameters_by_signature():
    """Each dispatched name's parameter that could name an edge attribute, by its spelling."""
    import inspect

    found = {}
    for name in dispatcher_functions():
        parameters = inspect.signature(_registered_algorithms[name].orig_func).parameters
        for candidate in ("weight", "distance", "data"):
            if candidate in parameters:
                found[name] = (candidate,)
                break
    return found


def test_the_attribute_parameters_are_the_ones_the_signatures_name():
    """NetworkX's `edge_attrs`, as `_declared` reads them, against its signatures.

    Two parameters are spelled like one and are not: `descendants_at_distance` counts hops, and
    `edge_boundary`'s `data` is a real bool. `ego_graph`'s `distance` is one NetworkX does not
    declare.
    """
    expected = _attribute_parameters_by_signature()
    del expected["descendants_at_distance"], expected["edge_boundary"]
    derived = {
        name: _declared(name).attribute_parameters
        for name in dispatcher_functions()
        if _declared(name).attribute_parameters
    }
    assert derived == expected


def test_the_two_names_whose_parameter_is_not_an_attribute_are_not_declined():
    """`descendants_at_distance` counts hops, and `edge_boundary`'s `data` is a real bool."""
    G = nx.path_graph(3)
    assert Dispatcher.can_run("descendants_at_distance", (G, 0), {"distance": 2}) is True
    for data in (True, False):
        assert Dispatcher.can_run("edge_boundary", (G, [0]), {"data": data}) is True


@pytest.mark.parametrize("value", [a_weight_function, True], ids=["callable", "True"])
def test_networkx_answers_a_declined_weight_on_the_automatic_path(value, backend_priority):
    G = nx.path_graph(4)
    for u, v in G.edges:
        G[u][v]["weight"] = float(u + 1)
    katz = _registered_algorithms["katz_centrality"]
    expected = katz(G, alpha=0.1, weight=value, backend="networkx")
    with backend_priority("algos"):
        got = dict(katz(G, alpha=0.1, weight=value))
    assert got == pytest.approx(expected)


def test_a_hook_gets_the_arguments_by_name_with_defaults(monkeypatch):
    seen = []

    def hook(bound):
        seen.append(dict(bound))
        return "declined by the hook"

    monkeypatch.setattr(Dispatcher.triangles, "_can_run", hook, raising=False)
    G = nx.path_graph(3)
    assert Dispatcher.can_run("triangles", (G, [0]), {}) == "declined by the hook"
    assert Dispatcher.can_run("triangles", (G,), {}) == "declined by the hook"
    # A keyword NetworkX does not declare, this backend's `chunksize`, is left out of the binding.
    assert Dispatcher.can_run("triangles", (G,), {"chunksize": "1 MiB"}) == "declined by the hook"
    assert seen == [{"G": G, "nodes": [0]}, {"G": G, "nodes": None}, {"G": G, "nodes": None}]


def test_reciprocity_declines_an_undirected_graph_networkx_serves():
    for name in ("overall_reciprocity", "reciprocity"):
        assert isinstance(Dispatcher.can_run(name, (nx.path_graph(3),), {}), str)
        directed = nx.path_graph(3, create_using=nx.DiGraph)
        assert Dispatcher.can_run(name, (directed,), {}) is True


def test_square_clustering_declines_a_directed_graph():
    directed = nx.path_graph(4, create_using=nx.DiGraph)
    assert isinstance(Dispatcher.can_run("square_clustering", (directed,), {}), str)
    assert Dispatcher.can_run("square_clustering", (nx.path_graph(4),), {}) is True


def test_bethe_hessian_matrix_declines_a_weighted_graph():
    """NetworkX reads `weight` but declares no edge attribute, so the weights never arrive."""
    weighted = nx.Graph()
    weighted.add_weighted_edges_from([(0, 1, 5.0), (1, 2, 5.0)])
    assert isinstance(Dispatcher.can_run("bethe_hessian_matrix", (weighted,), {}), str)
    assert Dispatcher.can_run("bethe_hessian_matrix", (nx.path_graph(3),), {}) is True


def test_bethe_hessian_matrix_declines_a_backend_graph_with_values():
    G = nx.Graph([(0, 1), (1, 2)])
    weighted = nx.Graph([(0, 1, {"cost": 2.0}), (1, 2, {"cost": 3.0})])
    assert Dispatcher.can_run("bethe_hessian_matrix", (Graph.from_networkx(G),), {}) is True
    backend = Graph.from_networkx(weighted, weight="cost")
    assert isinstance(Dispatcher.can_run("bethe_hessian_matrix", (backend,), {}), str)


# Graphs carrying data a rebuilt graph would have to keep and a matrix cannot hold.
def two_edge_attributes():
    G = nx.Graph()
    G.add_edge(0, 1, weight=2.0, colour="red")
    G.add_edge(1, 2, weight=3.0, colour="blue")
    G.add_edge(0, 2, weight=1.0, colour="green")
    return G


def node_attributes():
    G = nx.Graph([(0, 1), (1, 2), (0, 2)])
    for node in G:
        G.nodes[node]["colour"] = f"c{node}"
    return G


def every_kind_of_data():
    G = two_edge_attributes()
    G.add_node(3, kind="isolated")
    G.graph["label"] = "G"
    return G


def weighted_digraph():
    return nx.DiGraph([(0, 1, {"weight": 2.0}), (1, 2, {"weight": 3.0})])


def operands(name, build):
    """`name`'s arguments with `build()` as the graph, plus what else the name needs."""
    G = build()
    if name == "reverse":
        return (G.to_directed(),)
    if name in {"disjoint_union", "full_join", "union"}:
        return (G, nx.relabel_nodes(build(), lambda node: f"b{node}"))
    if name in {"compose", "difference", "intersection", "symmetric_difference"}:
        H = build()
        H.remove_edge(0, 2)
        return (G, H)
    if name in {"k_corona", "k_truss"}:
        return (G, 2)
    if name == "ego_graph":
        return (G, 0)
    return (G,)


GRAPH_RETURNING = tuple(
    name for name in sorted(dispatcher_functions()) if _registered_algorithms[name]._returns_graph
)
REBUILDS_ITS_INPUT = tuple(name for name in GRAPH_RETURNING if _declared(name).rebuilds_input)
KEEPS_NO_DATA = tuple(name for name in GRAPH_RETURNING if not _declared(name).rebuilds_input)


@pytest.mark.parametrize("name", GRAPH_RETURNING)
def test_a_name_rebuilds_its_input_exactly_when_networkx_keeps_its_data(name):
    """The split the rebuild refusal rests on, put to NetworkX for every graph-returning name."""
    result = _registered_algorithms[name](*operands(name, every_kind_of_data), backend="networkx")
    keeps = (
        any(data for *_edge, data in result.edges(data=True))
        or any(data for _node, data in result.nodes(data=True))
        or bool(result.graph)
    )
    assert _declared(name).rebuilds_input == keeps


@pytest.mark.parametrize("build", [two_edge_attributes, node_attributes], ids=["edge", "node"])
@pytest.mark.parametrize("name", REBUILDS_ITS_INPUT)
def test_can_run_declines_a_rebuild_that_would_lose_the_input_s_data(name, build):
    assert isinstance(Dispatcher.can_run(name, operands(name, build), {}), str)


@pytest.mark.parametrize("build", [two_edge_attributes, node_attributes], ids=["edge", "node"])
@pytest.mark.parametrize("name", REBUILDS_ITS_INPUT)
def test_a_rebuild_it_cannot_serve_is_declined_cold_and_warm(name, build):
    """Declined after earlier calls have cached conversions, which skip the converter."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Note: conversions to backend graphs")
        for warm in (False, True):
            args = operands(name, build)
            if warm:
                for primer in ("pagerank", "triangles"):
                    try:
                        _registered_algorithms[primer](args[0], backend="graphblas")
                    except (NotImplementedError, nx.NetworkXException):
                        pass  # `triangles` is undirected-only; a primer that fails caches nothing
            with pytest.raises(NotImplementedError):
                _registered_algorithms[name](*args, backend="graphblas")


@pytest.mark.parametrize("build", [two_edge_attributes, node_attributes], ids=["edge", "node"])
@pytest.mark.parametrize("name", REBUILDS_ITS_INPUT)
def test_networkx_answers_a_declined_rebuild_on_the_automatic_path(name, build, backend_priority):
    expected = _registered_algorithms[name](*operands(name, build), backend="networkx")
    with backend_priority("generators"):
        got = Dispatcher.convert_to_nx(_registered_algorithms[name](*operands(name, build)))
    assert sorted(map(repr, got.edges(data=True))) == sorted(map(repr, expected.edges(data=True)))
    assert sorted(map(repr, got.nodes(data=True))) == sorted(map(repr, expected.nodes(data=True)))


@pytest.mark.parametrize("name", KEEPS_NO_DATA)
def test_a_name_that_keeps_no_data_answers_any_graph_cold_and_warm(name):
    """No refusal for these: NetworkX's result holds none of the input's data."""
    expected = _registered_algorithms[name](*operands(name, every_kind_of_data), backend="networkx")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Note: conversions to backend graphs")
        for warm in (False, True):
            args = operands(name, every_kind_of_data)
            if warm:
                for graph in args:
                    nx.pagerank(graph, backend="graphblas")
            got = Dispatcher.convert_to_nx(_registered_algorithms[name](*args, backend="graphblas"))
            assert nx.utils.graphs_equal(got, expected)


class SubGraph(nx.Graph):
    pass


class SubDiGraph(nx.DiGraph):
    pass


def unweighted_with_a_triangle():
    return nx.Graph([(0, 1), (1, 2), (0, 2), (2, 3)])


@pytest.mark.parametrize("name", GRAPH_RETURNING)
def test_a_subclass_gets_its_own_class_back_from_a_graph_returning_name(name, backend_priority):
    """NetworkX builds these results with the first graph's class; this backend cannot."""
    G, *rest = operands(name, unweighted_with_a_triangle)
    args = ((SubDiGraph if G.is_directed() else SubGraph)(G), *rest)
    assert isinstance(Dispatcher.can_run(name, args, {}), str)
    expected = _registered_algorithms[name](*args, backend="networkx")
    with backend_priority("generators"):
        got = _registered_algorithms[name](*args)
    assert type(got) is type(expected)
    assert nx.utils.graphs_equal(got, expected)


@pytest.mark.parametrize("name", GRAPH_RETURNING)
def test_a_subclass_after_the_first_graph_is_served(name):
    """NetworkX's result takes the first graph's class, which is the one this backend builds."""
    G, *rest = operands(name, unweighted_with_a_triangle)
    rest = [SubGraph(arg) if isinstance(arg, nx.Graph) else arg for arg in rest]
    assert Dispatcher.can_run(name, (G, *rest), {}) is True


def test_a_weighted_reverse_is_declined_where_networkx_does_not_ask_for_its_data():
    """NetworkX before 3.7 converts for `reverse` without the edge data its result keeps."""
    if _registered_algorithms["reverse"].preserve_edge_attrs:
        pytest.skip("this NetworkX asks for the edge data of reverse")
    assert isinstance(Dispatcher.can_run("reverse", (weighted_digraph(),), {}), str)


def test_a_weighted_reverse_is_served_where_networkx_asks_for_its_data():
    if not _registered_algorithms["reverse"].preserve_edge_attrs:
        pytest.skip("this NetworkX does not ask for the edge data of reverse")
    assert Dispatcher.can_run("reverse", (weighted_digraph(),), {}) is True


def test_reverse_keeps_the_graph_attributes_where_networkx_does_not_ask_for_them():
    """NetworkX before 3.7 asks for them only when its conversion cache is on."""
    if _registered_algorithms["reverse"].preserve_graph_attrs:
        pytest.skip("this NetworkX asks for the graph attributes of reverse")
    G = nx.DiGraph([(0, 1)], name="g")
    G.__networkx_cache__ = None
    result = _registered_algorithms["reverse"](G, backend="graphblas")
    assert Dispatcher.convert_to_nx(result).graph == {"name": "g"}


def test_the_rebuild_verdict_is_reached_once_per_graph(monkeypatch):
    """The scan is a pass over every edge's data, and NetworkX asks before every call."""
    from graphblas_algorithms import interface

    scans = []
    original = interface._unrebuildable

    def counted(*args, **kwargs):
        scans.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(interface, "_unrebuildable", counted)
    G = two_edge_attributes()
    assert isinstance(Dispatcher.can_run("k_truss", (G, 2), {}), str)
    assert isinstance(Dispatcher.can_run("k_truss", (G, 2), {}), str)
    assert len(scans) == 1


def test_the_rebuild_verdict_is_reached_again_after_the_graph_changes():
    """The memo lives in the graph's own cache, which NetworkX empties when it mutates."""
    G = nx.Graph([(0, 1, {"weight": 1.0})])
    assert Dispatcher.can_run("k_truss", (G, 2), {}) is True
    G.add_edge(1, 2, weight=1.0, colour="red")
    assert isinstance(Dispatcher.can_run("k_truss", (G, 2), {}), str)


def test_a_graph_with_caching_turned_off_is_still_answered():
    G = two_edge_attributes()
    G.__networkx_cache__ = None
    assert isinstance(Dispatcher.can_run("k_truss", (G, 2), {}), str)
    del G.__networkx_cache__
    assert isinstance(Dispatcher.can_run("k_truss", (G, 2), {}), str)


def test_the_rebuild_verdict_is_not_kept_while_networkx_caches_no_conversions(monkeypatch):
    monkeypatch.setattr(nx.config, "cache_converted_graphs", False)
    G = two_edge_attributes()
    assert isinstance(Dispatcher.can_run("k_truss", (G, 2), {}), str)
    assert "graphblas_rebuild" not in G.__networkx_cache__
