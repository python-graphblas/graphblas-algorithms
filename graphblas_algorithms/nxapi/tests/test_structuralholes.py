"""Burt's constraint and effective size against NetworkX, path by path.

Values agree within a relative 1e-12 (`close`): both paths here scale by reciprocals and
square by multiplying, where NetworkX's loop divides and squares with `** 2`. Which nodes are
nan, the keys and their order, and the exceptions are NetworkX's.
"""

import math
import sys

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

NAMES = ["constraint", "effective_size"]


def outcome(name, G, backend, **kwargs):
    try:
        return "value", getattr(nx, name)(G, backend=backend, **kwargs)
    except NotImplementedError:
        raise
    except Exception as exc:
        return "raised", type(exc), str(exc)


def close(a, b):
    """Equal within rounding, and of one type; nan where NetworkX's is nan."""
    if type(a) is not type(b):
        return False
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


def assert_same(got, want):
    assert got[0] == want[0], (got, want)
    if got[0] == "raised":
        assert got == want
        return
    got, want = got[1], want[1]
    assert list(got) == list(want)  # the same keys, in the same order
    bad = {key: (got[key], want[key]) for key in want if not close(got[key], want[key])}
    assert not bad


def same_as_networkx(name, G, **kwargs):
    got = outcome(name, G, "graphblas", **kwargs)
    assert_same(got, outcome(name, G, "networkx", **kwargs))
    return got


def automatic(name, G, **kwargs):
    config = nx.config.backend_priority
    before = list(config.algos)
    config.algos = ["graphblas"]
    try:
        return "value", getattr(nx, name)(G, **kwargs)
    except Exception as exc:
        return "raised", type(exc), str(exc)
    finally:
        config.algos = before


def plus(G, nodes=(), edges=()):
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    return G


def weighted(G, weights):
    for (u, v), w in zip(G.edges, weights, strict=False):
        G.edges[u, v]["weight"] = w
    return G


GRAPHS = {
    "one node": lambda: nx.empty_graph(1),
    "two nodes": lambda: nx.empty_graph(2),
    "self-loop only": lambda: nx.Graph([(0, 0)]),
    "self-loop of weight 2 only": lambda: nx.Graph([(0, 0, {"weight": 2})]),
    "self-loop and isolated": lambda: plus(nx.Graph([(0, 0)]), nodes=[1]),
    "one edge": lambda: nx.path_graph(2),
    "path": lambda: nx.path_graph(5),
    "path, self-loops": lambda: plus(nx.path_graph(5), edges=[(0, 0), (2, 2)]),
    "star": lambda: nx.star_graph(4),
    "triangle and pendant": lambda: nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3)]),
    "K5": lambda: nx.complete_graph(5),
    "K5, self-loops": lambda: plus(nx.complete_graph(5), edges=[(0, 0), (3, 3)]),
    "petersen": nx.petersen_graph,
    "karate": nx.karate_club_graph,  # integer weights, under "weight"
    "two pieces and isolated": lambda: plus(
        nx.disjoint_union(nx.cycle_graph(4), nx.path_graph(3)), nodes=[9]
    ),
    "mixed keys": lambda: nx.Graph([("a", 1), (1, (2, 3)), ((2, 3), "a"), ("a", 2.5)]),
    "node order unlike edges": lambda: plus(nx.Graph(), nodes=[5, 3, 1, 4], edges=[(1, 4), (4, 5)]),
    "float weights": lambda: weighted(nx.complete_graph(5), [0.5, 1.5, 2.25, 3.0, 0.1] * 2),
    "integer weights": lambda: weighted(nx.wheel_graph(6), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
    # Sums past 2**53: added in floats here, where NetworkX adds them in integers.
    "big integer weights": lambda: weighted(nx.wheel_graph(6), [2**52, 3, 2**55 + 1, 5, 2**54] * 2),
    # A square taken with C's `pow`, as NetworkX's loop takes it, is a bit off the product.
    "triangle, pow apart": lambda: weighted(nx.cycle_graph(3), [3.0, 0.75, 3.75]),
    "some weights missing": lambda: weighted(nx.cycle_graph(5), [2.0, 3.0]),
    "directed": lambda: nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 2)]),
    "directed, in-edges only": lambda: nx.DiGraph([(1, 0), (2, 0), (1, 2)]),
    "directed, self-loops": lambda: nx.DiGraph([(0, 0), (0, 1), (1, 1), (1, 2), (2, 0)]),
    "directed self-loop only": lambda: nx.DiGraph([(0, 0)]),
    "directed both ways": lambda: nx.DiGraph([(0, 1), (1, 0), (1, 2), (2, 1), (0, 2)]),
    "directed weighted": lambda: weighted(
        nx.DiGraph([(0, 1), (1, 0), (1, 2), (2, 3), (3, 1), (0, 3)]), [1.0, 4.0, 2.0, 0.5, 3.0, 1.5]
    ),
    "directed star": lambda: nx.star_graph(4, create_using=nx.DiGraph),
}


@pytest.mark.parametrize("weight", [None, "weight"])
@pytest.mark.parametrize("graph", list(GRAPHS))
@pytest.mark.parametrize("name", NAMES)
def test_every_node(name, graph, weight):
    # NetworkX's sparse path.
    same_as_networkx(name, GRAPHS[graph](), weight=weight)


@pytest.mark.parametrize("weight", [None, "weight"])
@pytest.mark.parametrize("graph", list(GRAPHS))
@pytest.mark.parametrize("name", NAMES)
def test_given_nodes(name, graph, weight):
    # NetworkX's loop, with its own rules for an isolated node.
    G = GRAPHS[graph]()
    nodes = list(G)
    for chosen in [nodes, nodes[::-1], nodes[:1], nodes[1::2], [], nodes[:2] * 2]:
        same_as_networkx(name, G, nodes=chosen, weight=weight)
    # An iterator, read once: each side gets its own.
    got = outcome(name, G, "graphblas", nodes=iter(nodes), weight=weight)
    assert_same(got, outcome(name, G, "networkx", nodes=iter(nodes), weight=weight))


@pytest.mark.parametrize("name", NAMES)
def test_the_null_graph(name):
    G = nx.Graph()
    # The sparse path raises NetworkXError("Graph has no nodes or edges").
    assert same_as_networkx(name, G)[0] == "raised"
    assert same_as_networkx(name, G, nodes=[]) == ("value", {})
    same_as_networkx(name, nx.DiGraph())


_NODES = {
    "a node not in G": [0, 99],  # KeyError
    "an unhashable node": [0, [1]],  # TypeError
    "a node, not a list": 0,  # TypeError: not iterable
    "a string of characters": "ab",
}


@pytest.mark.parametrize("nodes", list(_NODES))
@pytest.mark.parametrize("name", NAMES)
def test_nodes_are_read_as_networkx_reads_them(name, nodes):
    same_as_networkx(name, nx.path_graph(4), nodes=_NODES[nodes])
    H = nx.relabel_nodes(nx.path_graph(4), {1: "a", 2: "b"})
    same_as_networkx(name, H, nodes=_NODES[nodes])


_REFUSED = {
    "zero": 0.0,
    "negative": -1.0,
    "nan": float("nan"),
    "infinite": float("inf"),
    "bool": True,
}


@pytest.mark.filterwarnings("ignore:invalid value encountered")  # NetworkX's, on inf
@pytest.mark.parametrize("value", list(_REFUSED))
@pytest.mark.parametrize("name", NAMES)
def test_weights_networkx_could_add_otherwise_are_left_to_it(name, value):
    G = nx.cycle_graph(4)
    for u, v in G.edges:
        G.edges[u, v]["weight"] = True if value == "bool" else 1
    G.edges[0, 1]["weight"] = _REFUSED[value]
    with pytest.raises(NotImplementedError) as refused:
        getattr(nx, name)(G, weight="weight", backend="graphblas")
    assert "left to networkx" in str(refused.value.__cause__)
    want = outcome(name, G, "networkx", weight="weight")
    got = automatic(name, G, weight="weight")
    if want[0] == "value":
        assert got[0] == "value"
        assert list(got[1]) == list(want[1])
        assert all(close(got[1][k], want[1][k]) or got[1][k] == want[1][k] for k in want[1])
    else:
        assert got == want
    # Read without weights, the same graph is served.
    same_as_networkx(name, G)


def test_effective_size_scaling_matches_this_networkx():
    # Before networkx 3.7.1 the sparse path scaled by each column's largest weight; the probe
    # finds which this one does, and a weighted graph shows the difference.
    from graphblas_algorithms.nxapi.structuralholes import _effective_size_scales_by_row

    assert _effective_size_scales_by_row() in (True, False)
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1.0), (1, 2, 3.0), (0, 2, 2.0), (2, 3, 5.0)])
    same_as_networkx("effective_size", G, weight="weight")
    by_row = nx.effective_size(G, nodes=list(G), weight="weight")  # the loop scales by row
    assert close(by_row[1], 1.15)
    assert _effective_size_scales_by_row() == close(nx.effective_size(G, weight="weight")[1], 1.15)


@pytest.mark.parametrize("name", NAMES)
def test_without_scipy_networkx_loops_over_every_node(name, monkeypatch):
    # NetworkX takes its sparse path only when SciPy imports; so does this.
    for graph in ["self-loop only", "directed, in-edges only", "path, self-loops"]:
        H = GRAPHS[graph]()
        G = (ga.DiGraph if H.is_directed() else ga.Graph).from_networkx(H)
        with monkeypatch.context() as m:
            m.setitem(sys.modules, "scipy", None)
            want = getattr(nx, name)(H, backend="networkx")
            got = getattr(nxapi, name)(G)
        assert_same(("value", got), ("value", want))
        loop = getattr(nx, name)(H, nodes=list(H))
        assert_same(("value", want), ("value", loop))


def _random(seed, directed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 20))
    G = nx.gnm_random_graph(n, int(rng.integers(0, 3 * n + 1)), seed=seed, directed=directed)
    if seed % 3 == 0:
        G.add_edges_from((v, v) for v in rng.choice(n, int(rng.integers(1, 3))).tolist())
    if seed % 4 == 1:
        G.add_node(n + 5)
    if seed % 2:
        integers = seed % 4 == 3
        for u, v in G.edges:
            G.edges[u, v]["weight"] = int(rng.integers(1, 9)) if integers else rng.random() + 0.01
    return G


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("seed", range(30))
def test_random_graphs(seed, directed):
    G = _random(seed, directed)
    for name in NAMES:
        for weight in [None, "weight"]:
            same_as_networkx(name, G, weight=weight)
            same_as_networkx(name, G, nodes=list(G)[::2], weight=weight)


@pytest.mark.parametrize("name", NAMES)
def test_integer_weights_past_int64(name):
    # NetworkX's sparse path adds these in int64, which wraps; its loop adds Python integers.
    # Here they are added in floats: every node is answered as NetworkX's sparse path answers
    # the same weights given as floats, and `nodes` as its loop answers.
    weights = [2**52, 3, 2**62 + 1, 5, 2**61] * 2
    G = weighted(nx.wheel_graph(6), weights)
    F = weighted(nx.wheel_graph(6), [float(w) for w in weights])
    want = outcome(name, F, "networkx", weight="weight")
    assert_same(outcome(name, G, "graphblas", weight="weight"), want)
    loop = outcome(name, G, "networkx", nodes=list(G), weight="weight")
    assert_same(outcome(name, G, "graphblas", nodes=list(G), weight="weight"), loop)


def permuted(H, seed, weight=None):
    """`H` as a backend graph whose ids are a shuffle of its node order."""
    import graphblas as gb

    nodes = list(H)
    ids = np.random.default_rng(seed).permutation(len(nodes)).tolist()
    key_to_id = dict(zip(nodes, ids, strict=True))
    rows, cols, vals = [], [], []
    for u, v, w in H.edges(data=weight, default=1):
        w = 1 if weight is None else w
        rows.append(key_to_id[u])
        cols.append(key_to_id[v])
        vals.append(w)
        if not H.is_directed() and u != v:
            rows.append(key_to_id[v])
            cols.append(key_to_id[u])
            vals.append(w)
    n = len(nodes)
    A = gb.Matrix.from_coo(rows, cols, vals, nrows=n, ncols=n, dtype=float)
    G = (ga.DiGraph if H.is_directed() else ga.Graph)(A, key_to_id=key_to_id)
    assert list(G.to_networkx()) == nodes
    return G


@pytest.mark.parametrize("graph", ["two pieces and isolated", "directed, self-loops", "karate"])
def test_ids_not_in_node_order(graph):
    H = GRAPHS[graph]()
    for seed in range(3):
        G = permuted(H, seed)
        for name in NAMES:
            assert_same(("value", getattr(nxapi, name)(G)), ("value", getattr(nx, name)(H)))
            nodes = list(H)[::-1]
            want = getattr(nx, name)(H, nodes=nodes)
            assert_same(("value", getattr(nxapi, name)(G, nodes=nodes)), ("value", want))


def test_multigraphs_are_left_to_networkx():
    from graphblas_algorithms.interface import Dispatcher

    G = nx.MultiGraph([(0, 1), (0, 1), (1, 2)])
    for name in NAMES:
        assert isinstance(Dispatcher.can_run(name, (G,), {}), str)
        assert_same(automatic(name, G), outcome(name, G, "networkx"))
