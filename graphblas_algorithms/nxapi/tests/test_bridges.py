"""local_bridges against NetworkX: the same pairs and spans, in node order."""

import inspect
import math
from contextlib import contextmanager

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi
from graphblas_algorithms.algorithms import bridges

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")


@contextmanager
def graphblas_first(fallback=True):
    """NetworkX's dispatcher with this backend first, as a user who installs it meets it."""
    config = nx.config
    saved = list(config.backend_priority.algos), config.fallback_to_nx
    config.backend_priority.algos = ["graphblas"]
    config.fallback_to_nx = fallback
    try:
        yield
    finally:
        config.backend_priority.algos, config.fallback_to_nx = saved


def answer(f, *args, **kwargs):
    """The items, or the exception's exact type and message, at the call or at a next()."""
    try:
        return list(f(*args, **kwargs))
    except Exception as exc:
        return type(exc), str(exc)


def assert_same(G, got, want):
    """The same items, each yielded once, each span of NetworkX's type; in node order here."""
    assert inspect.isgenerator(got)
    got = list(got)
    assert len(got) == len(want)
    assert set(got) == set(want)
    types = {item[:2]: type(item[2]) for item in want if len(item) == 3}
    assert all(type(item[2]) is types[item[:2]] for item in got if len(item) == 3)
    position = {node: i for i, node in enumerate(G)}
    assert got == sorted(got, key=lambda item: (position[item[0]], position[item[1]]))


def weigh(G, seed, kind):
    rng = np.random.default_rng(seed)
    for u, v in G.edges:
        if kind == "int":
            G[u][v]["weight"] = int(rng.integers(0, 10))
        elif kind == "float":
            G[u][v]["weight"] = float(rng.choice([0.0, 0.1, 0.2, 0.3, 0.7, 1.5, 2.25]))
        elif kind == "some missing" and rng.random() < 0.7:
            G[u][v]["weight"] = int(rng.choice([1, 3]))
    return G


def with_self_loops(G, seed):
    rng = np.random.default_rng(seed)
    G.add_edges_from((v, v) for v in rng.choice(len(G), size=max(1, len(G) // 8)).tolist())
    return G


def relabeled(G, seed):
    """`G` with string node names, added in a shuffled order, and its edges shuffled too."""
    rng = np.random.default_rng(seed)
    H = nx.Graph()
    H.add_nodes_from(f"n{v}" for v in rng.permutation(list(G)).tolist())
    H.add_edges_from((f"n{u}", f"n{v}") for u, v in rng.permutation(list(G.edges)).tolist())
    return H


def tree(n, seed):
    if hasattr(nx, "random_labeled_tree"):
        return nx.random_labeled_tree(n, seed=seed)
    return nx.random_tree(n, seed=seed)


GENERATORS = {
    "sparse gnm": lambda s: nx.gnm_random_graph(10 + 3 * s, 12 + 4 * s, seed=s),
    "dense gnp": lambda s: nx.gnp_random_graph(6 + s % 15, 0.5, seed=s),
    "tree": lambda s: tree(4 + 2 * s, s),
    "cycle with chords": lambda s: nx.Graph(
        [*nx.cycle_graph(8 + s).edges, (0, 4 + s % 4), (1, 6 + s % 2)]
    ),
    "watts_strogatz": lambda s: nx.watts_strogatz_graph(20 + s, 4, 0.2, seed=s),
    "barabasi_albert": lambda s: nx.barabasi_albert_graph(20 + 2 * s, 1 + s % 3, seed=s),
    "self-loops": lambda s: with_self_loops(nx.gnm_random_graph(20 + s, 28 + s, seed=s), s),
    "isolated nodes": lambda s: nx.disjoint_union(
        nx.gnm_random_graph(15, 18, seed=s), nx.empty_graph(1 + s % 4)
    ),
    "string labels": lambda s: relabeled(nx.gnm_random_graph(25, 32, seed=s), s),
    "grid": lambda s: nx.grid_2d_graph(2 + s % 5, 2 + s % 4),
}
MODES = {
    "spans": ({}, None),
    "pairs": ({"with_span": False}, None),
    "int weights": ({"weight": "weight"}, "int"),
    "float weights": ({"weight": "weight"}, "float"),
    "weights some missing": ({"weight": "weight"}, "some missing"),
}


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kind", GENERATORS)
def test_random_graphs_match_networkx(kind, mode, seed):
    kwargs, weights = MODES[mode]
    G = GENERATORS[kind](seed)
    if weights is not None:
        weigh(G, seed, weights)
    want = list(nx.local_bridges(G, backend="networkx", **kwargs))
    assert_same(G, nx.local_bridges(G, backend="graphblas", **kwargs), want)


@pytest.mark.parametrize("size", [1, 2, 5])
def test_spans_in_small_batches(monkeypatch, size):
    """Spans a few edges at a time, as on a graph too large for one batch."""
    monkeypatch.setattr(bridges, "_batch_rows", lambda n, bytes_per_node: size)
    for seed in range(3):
        G = nx.gnm_random_graph(40, 55, seed=seed)
        want = list(nx.local_bridges(G, backend="networkx"))
        assert_same(G, nx.local_bridges(G, backend="graphblas"), want)
        weigh(G, seed, "float")
        want = list(nx.local_bridges(G, weight="weight", backend="networkx"))
        assert_same(G, nx.local_bridges(G, weight="weight", backend="graphblas"), want)


@pytest.mark.parametrize(
    ("G", "want"),
    [
        (nx.Graph(), []),
        (nx.empty_graph(3), []),
        (nx.complete_graph(4), []),
        (nx.path_graph(3), [(0, 1, math.inf), (1, 2, math.inf)]),
        (nx.cycle_graph(5), [(0, 1, 4), (0, 4, 4), (1, 2, 4), (2, 3, 4), (3, 4, 4)]),
        (nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3)]), [(2, 3, math.inf)]),
    ],
    ids=["null graph", "no edges", "K4", "path", "cycle", "triangle with a tail"],
)
def test_known_answers(G, want):
    assert list(nx.local_bridges(G, backend="graphblas")) == want
    assert list(nx.local_bridges(G, backend="networkx")) == want


def test_self_loops():
    """A self-loop makes its node its own neighbor: no edge there is a local bridge."""
    G = nx.cycle_graph(5)
    G.add_edge(0, 0)
    want = [(1, 2, 4), (2, 3, 4), (3, 4, 4)]
    assert list(nx.local_bridges(G, backend="graphblas")) == want
    assert list(nx.local_bridges(G, backend="networkx")) == want
    G = nx.path_graph(3)
    G.add_edge(1, 1)
    assert list(nx.local_bridges(G, backend="graphblas")) == []


def test_order_and_ends_follow_node_order():
    """Each pair's first end comes first in node order, as in NetworkX's `G.edges`."""
    G = nx.Graph()
    G.add_nodes_from([3, 1, 0, 2, 4])
    G.add_edges_from([(4, 3), (2, 0), (0, 1), (2, 4), (1, 3)])
    got = list(nx.local_bridges(G, with_span=False, backend="graphblas"))
    assert got == [(3, 1), (3, 4), (1, 0), (0, 2), (2, 4)]
    # NetworkX goes by each node's adjacency order, where 4 comes before 1
    want = list(nx.local_bridges(G, with_span=False, backend="networkx"))
    assert want == [(3, 4), (3, 1), (1, 0), (0, 2), (2, 4)]


@pytest.mark.parametrize("with_span", [1, "yes", np.True_, None, 0, False])
def test_spans_only_for_true(with_span):
    """NetworkX computes spans for `with_span is True` only."""
    G = nx.cycle_graph(6)
    want = list(nx.local_bridges(G, with_span, backend="networkx"))
    assert all(len(item) == 2 for item in want)
    assert list(nx.local_bridges(G, with_span, backend="graphblas")) == want


def test_weights_are_not_read_without_spans():
    G = nx.cycle_graph(6)
    nx.set_edge_attributes(G, -1.5, "weight")
    G[0][1]["weight"] = float("nan")
    want = list(nx.local_bridges(G, False, "weight", backend="networkx"))
    assert list(nx.local_bridges(G, False, "weight", backend="graphblas")) == want


def test_weighted_spans():
    G = nx.cycle_graph(4)
    nx.set_edge_attributes(G, {(0, 1): 2.5, (1, 2): 1, (2, 3): 0.5, (3, 0): 4}, "weight")
    got = list(nx.local_bridges(G, weight="weight", backend="graphblas"))
    assert got == [(0, 1, 5.5), (0, 3, 4.0), (1, 2, 7.0), (2, 3, 7.5)]
    # a missing weight is 1, as in NetworkX: ints
    got = list(nx.local_bridges(G, weight="missing", backend="graphblas"))
    assert got == [(0, 1, 3), (0, 3, 3), (1, 2, 3), (2, 3, 3)]
    assert all(type(span) is int for _, _, span in got)


@pytest.mark.parametrize("one", [1, 1.0])
def test_unit_weights(one):
    """Weights of int 1 give int spans, of 1.0 float ones, as NetworkX's sums do."""
    G = nx.gnm_random_graph(30, 40, seed=5)
    nx.set_edge_attributes(G, one, "weight")
    G.add_edge(29, 29, weight=7)  # a self-loop's weight changes no span
    want = list(nx.local_bridges(G, weight="weight", backend="networkx"))
    assert_same(G, nx.local_bridges(G, weight="weight", backend="graphblas"), want)
    assert {type(span) for _, _, span in want if span != math.inf} == {type(one)}


def test_zero_weights():
    G = nx.cycle_graph(7)
    nx.set_edge_attributes(G, 0, "weight")
    G[3][4]["weight"] = 5
    want = list(nx.local_bridges(G, weight="weight", backend="networkx"))
    assert_same(G, nx.local_bridges(G, weight="weight", backend="graphblas"), want)


def test_mixed_int_and_float_weights_give_floats():
    """A matrix holds one type: a span over ints only is 3.0 here and 3 in NetworkX."""
    G = nx.cycle_graph(4)
    nx.set_edge_attributes(G, {(0, 1): 0.5, (1, 2): 1, (2, 3): 1, (3, 0): 1}, "weight")
    want = list(nx.local_bridges(G, weight="weight", backend="networkx"))
    got = list(nx.local_bridges(G, weight="weight", backend="graphblas"))
    assert got == want
    assert (0, 1, 3) in want
    assert all(type(span) is float for _, _, span in got)


def _weights(values):
    G = nx.cycle_graph(5)
    for (u, v), value in zip(G.edges, values, strict=False):
        G[u][v]["weight"] = value
    return G


DECLINED = {
    "negative": _weights([1, -1, 1, 1, 1]),
    "negative self-loop": nx.Graph([(0, 1), (1, 2), (2, 3), (3, 0), (4, 4, {"weight": -1})]),
    "nan": _weights([1.0, float("nan"), 1.0, 1.0, 1.0]),
    "inf": _weights([1.0, float("inf"), 1.0, 1.0, 1.0]),
    "-inf": _weights([1.0, -float("inf"), 1.0, 1.0, 1.0]),
    "float32": _weights([np.float32(0.1)] * 5),
    "bool": _weights([True, False, True, True, True]),
    "huge int": _weights([1, 2**61, 1, 1, 1]),
}


@pytest.mark.parametrize("kind", DECLINED)
def test_weights_left_to_networkx(kind):
    G = DECLINED[kind]
    with pytest.raises(NotImplementedError, match="'graphblas' backend"):
        nx.local_bridges(G, weight="weight", backend="graphblas")
    want = answer(nx.local_bridges, G, weight="weight", backend="networkx")
    with graphblas_first():
        # by repr, where NaN spans are the same
        assert repr(answer(nx.local_bridges, G, weight="weight")) == repr(want)
    with pytest.raises(NotImplementedError, match="networkx serves it"):
        nxapi.local_bridges(ga.Graph.from_networkx(G, weight="weight"), weight="weight")


@pytest.mark.parametrize("with_span", [False, 1, "yes", None, True])
@pytest.mark.parametrize("self_loop", [False, True])
def test_string_weights_left_to_networkx(self_loop, with_span):
    """A matrix holds no strings, so the conversion is declined, at the call.

    NetworkX reads no weight unless `with_span is True`, and answers; with spans it raises
    TypeError as its generator is read. NetworkX's conversion negates a self-loop's weight,
    which raises TypeError rather than scipy's ValueError: both are declined.
    """
    G = nx.cycle_graph(5)
    nx.set_edge_attributes(G, "a", "weight")
    if self_loop:
        G.add_edge(2, 2, weight="b")
    want = answer(nx.local_bridges, G, with_span, "weight", backend="networkx")
    for fallback in [False, True]:
        with graphblas_first(fallback):
            items = nx.local_bridges(G, with_span, "weight")  # nothing raised at the call
            assert answer(iter, items) == want
    if with_span is True:
        assert want == (TypeError, "unsupported operand type(s) for +: 'int' and 'str'")
    else:
        assert want == list(nx.local_bridges(G, with_span, backend="networkx"))


def test_weight_function_left_to_networkx():
    G = nx.cycle_graph(5)
    weight = lambda u, v, d: 2  # noqa: E731
    want = list(nx.local_bridges(G, weight=weight, backend="networkx"))
    with graphblas_first():
        assert list(nx.local_bridges(G, weight=weight)) == want
    with pytest.raises(NotImplementedError, match="weight function"):
        nxapi.local_bridges(ga.Graph.from_networkx(G), weight=weight)


ERRORS = {
    "directed": lambda: nx.DiGraph([(0, 1), (1, 2)]),
    "multigraph": lambda: nx.MultiGraph([(0, 1), (0, 1), (1, 2)]),
    "multidigraph": lambda: nx.MultiDiGraph([(0, 1), (1, 2)]),
}


@pytest.mark.parametrize("with_span", [True, False])
@pytest.mark.parametrize("kind", ERRORS)
def test_errors_are_networkx_s(kind, with_span):
    """Raised at the call, as NetworkX raises them, with this backend first."""
    G = ERRORS[kind]()
    with pytest.raises(nx.NetworkXNotImplemented) as want:
        nx.local_bridges(G, with_span, backend="networkx")
    for fallback in [False, True]:
        with graphblas_first(fallback), pytest.raises(nx.NetworkXNotImplemented) as got:
            nx.local_bridges(G, with_span)
        assert str(got.value) == str(want.value)


def test_directed_backend_graph_is_refused():
    G = ga.DiGraph.from_networkx(nx.DiGraph([(0, 1), (1, 2)]))
    with pytest.raises(nx.NetworkXNotImplemented, match="not implemented for directed type"):
        nxapi.local_bridges(G)


def test_backend_graph_called_directly():
    G = nx.barabasi_albert_graph(60, 2, seed=2)
    weigh(G, 2, "float")
    H = ga.Graph.from_networkx(G, weight="weight")
    for kwargs in [{}, {"with_span": False}, {"weight": "weight"}]:
        want = list(nx.local_bridges(G, backend="networkx", **kwargs))
        assert_same(G, nxapi.local_bridges(H, **kwargs), want)
