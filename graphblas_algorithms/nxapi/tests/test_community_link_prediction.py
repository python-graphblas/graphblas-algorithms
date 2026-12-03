"""The community link prediction names against NetworkX's own answers.

Counts, and within_inter_cluster's ratios, are NetworkX's exactly; the sums of
ra_index_soundarajan_hopcroft are added in another order, so within REL. The triples come in
NetworkX's order, and a node without the attribute raises where NetworkX raises, after the same
triples, with the same error.
"""

import itertools
import math
import types
from decimal import Decimal
from fractions import Fraction

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi
from graphblas_algorithms.interface import Dispatcher

from .test_assortativity import automatic
from .test_link_prediction import _CONTAINERS, _INVALID

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

NAMES = ["cn_soundarajan_hopcroft", "ra_index_soundarajan_hopcroft", "within_inter_cluster"]
REL = 1e-12
NAN = float("nan")


def _cause(exc):
    cause = exc.__cause__
    return None if cause is None else (type(cause), cause.args)


def run(name, G, backend, **kwargs):
    """What a caller sees: each triple with its score's type, and an error with where it came.

    A call this backend leaves to NetworkX raises NotImplementedError with
    `backend="graphblas"`; "automatic" puts this backend first in NetworkX's priority.
    """
    try:
        if backend == "automatic":
            triples = automatic(name, G, **kwargs)
        else:
            triples = getattr(nx, name)(G, backend=backend, **kwargs)
    except NotImplementedError:
        raise
    except Exception as exc:
        return "on the call", type(exc), str(exc), _cause(exc)
    assert isinstance(triples, types.GeneratorType)
    seen = []
    try:
        for u, v, p in triples:
            seen.append((u, v, type(p), p))
    except Exception as exc:
        return seen, type(exc), str(exc), _cause(exc)
    return seen


def _same_number(got, want, *, close):
    if isinstance(want, float) and math.isnan(want):
        return isinstance(got, float) and math.isnan(got)
    if close and type(want) is float:
        return got == pytest.approx(want, rel=REL, abs=0)
    return got == want


def assert_same(name, got, want):
    """`got` is `want`, but for the last bits of the resource allocation sums."""
    close = name == "ra_index_soundarajan_hopcroft"
    if isinstance(want, tuple):  # an error, after some triples or on the call
        assert isinstance(got, tuple)
        assert got[1:] == want[1:]
        if want[0] == "on the call":
            assert got[0] == want[0]
            return
        got, want = got[0], want[0]
    assert isinstance(got, list)
    assert [t[:3] for t in got] == [t[:3] for t in want]
    for g, w in zip(got, want, strict=True):
        assert _same_number(g[3], w[3], close=close), (g, w)


def check(name, G, **kwargs):
    """True if this backend serves the call, with NetworkX's answer; NetworkX's either way.

    A callable `ebunch` makes a fresh one for each call.
    """
    ebunch = kwargs.pop("ebunch")

    def fresh():
        return ebunch() if callable(ebunch) else ebunch

    want = run(name, G, "networkx", ebunch=fresh(), **kwargs)
    assert_same(name, run(name, G, "automatic", ebunch=fresh(), **kwargs), want)
    try:
        got = run(name, G, "graphblas", ebunch=fresh(), **kwargs)
    except NotImplementedError:
        return False
    assert_same(name, got, want)
    return True


def declined(name, G, **kwargs):
    """Why this backend leaves the call to NetworkX, from its rule or its wrapper."""
    with pytest.raises(NotImplementedError) as info:
        run(name, G, "graphblas", **kwargs)
    cause = info.value.__cause__
    return str(info.value) if cause is None else str(cause)


def path(**changes):
    """The path 0-1-2-3-4, nodes 0 to 2 of community 0 and 3, 4 of community 1.

    `n3=None` takes node 3's community away, and `n3=value` gives it `value`; a node past 4 is
    added, isolated.
    """
    G = nx.path_graph(5)
    nx.set_node_attributes(G, {0: 0, 1: 0, 2: 0, 3: 1, 4: 1}, "community")
    for node, value in changes.items():
        node = int(node[1:])
        if node not in G:
            G.add_node(node)
            if value is not None:
                G.nodes[node]["community"] = value
        elif value is None:
            del G.nodes[node]["community"]
        else:
            G.nodes[node]["community"] = value
    return G


# Random graphs: community values of several kinds, some nodes without one, self-loops, and
# node keys that are not 0 to n - 1 in order.
KINDS = {
    "ints": [0, 1, 2],
    "strings": ["red", "green", "blue", "cyan"],
    "one value": [7],
    "equal numbers of several types": [1, 1.0, True, 1 + 0j, 2, 2.0, 3],
    "strings and ints": ["1", 1, "a", None],
    "tuples": [(1, "x"), (2, "y"), (1, "x")],
    "nan objects": "nan objects",
}
SEEDS = range(330)


def random_case(seed):
    """A graph, its pairs, and `delta` for seed `seed`; every kind and node key layout in turn."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(0, 28))
    G = nx.gnp_random_graph(n, float(rng.choice([0.05, 0.15, 0.3, 0.6, 0.9])), seed=seed)
    if n and rng.random() < 0.3:
        G.add_edges_from((u, u) for u in rng.choice(n, min(n, 3), replace=False).tolist())
    layout = seed % 3
    if layout == 1:
        G = nx.relabel_nodes(G, {i: f"n{(7 * i) % 31}" for i in range(n)})
    elif layout == 2:
        H = nx.Graph()
        H.add_nodes_from(rng.permutation(n).tolist())
        H.add_edges_from(G.edges)
        G = H
    nodes = list(G)
    kind = list(KINDS)[seed % len(KINDS)]
    for i, node in enumerate(nodes):
        if kind == "nan objects":
            G.nodes[node]["community"] = float("nan") if i % 3 == 0 else i % 2
        else:
            G.nodes[node]["community"] = KINDS[kind][int(rng.integers(len(KINDS[kind])))]
    missing = int(rng.choice([0, 0, 0, 1, 1, 2, 4]))
    for node in rng.permutation(n)[:missing].tolist():
        del G.nodes[nodes[node]]["community"]
    pairs = []
    if n:
        ids = rng.integers(n, size=(int(rng.integers(0, 3 * n + 1)), 2)).tolist()
        pairs = [(nodes[i], nodes[j]) for i, j in ids]
    delta = [0.001, 0.5, 1, 3, 1e-300, math.inf, NAN, True][seed % 8]
    return G, pairs, delta


def _kwargs(name, ebunch, delta):
    if name == "within_inter_cluster":
        return {"ebunch": ebunch, "delta": delta}
    return {"ebunch": ebunch}


@pytest.mark.parametrize("seed", SEEDS)
def test_random_graphs(seed):
    G, pairs, delta = random_case(seed)
    for name in NAMES:
        for ebunch in (pairs, None):
            check(name, G, **_kwargs(name, ebunch, delta))


def test_random_graphs_are_mostly_served():
    """Only the pairs that may name one of several nodes without a community are declined."""
    served = declined = 0
    for seed in SEEDS[:60]:
        G, pairs, delta = random_case(seed)
        for name in NAMES:
            for ebunch in (pairs, None):
                if check(name, G, **_kwargs(name, ebunch, delta)):
                    served += 1
                else:
                    declined += 1
    assert served > 4 * declined > 0


# A node without the attribute: NetworkX raises when its generator reaches a pair that looks it
# up: as `u`, as `v`, or as a common neighbor of two nodes of one community.
_MISSING = {
    "u, third pair": (path(n3=None), [(0, 2), (1, 4), (3, 0)]),
    "v, second pair": (path(n3=None), [(0, 2), (0, 3)]),
    "u before v": (path(n3=None, n0=None), [(1, 2), (3, 0)]),
    "u as the caller's object": (path(n3=None), [(0, 2), (3.0, 1)]),
    "v as the caller's object": (path(n3=None), [(0, 2), (1, True), (2, 3.0)]),
    "common neighbor of one community": (path(n1=None), [(2, 4), (0, 2)]),
    "common neighbor of two communities": (path(n1=None, n2=1), [(0, 2)]),
    "common neighbor of a self-pair": (path(n1=None), [(4, 4), (2, 2)]),
    "common neighbor of a NaN pair": (path(n1=None, n0=NAN), [(0, 2), (0, 0)]),
    "common neighbor of a self-pair, NaN": (path(n1=None, n2=NAN), [(2, 2), (0, 0)]),
    "every non-edge": (path(n3=None), None),
    "every non-edge, a common neighbor": (path(n2=None), None),
    "every pair has the attribute": (path(n5=None), [(0, 2), (1, 3)]),
    "no node has it": (nx.complete_graph(4), [(0, 1)]),
    "no node has it, every non-edge": (nx.empty_graph(4), None),
    "a pair of nodes without it first": (path(n0=None, n2=None), [(0, 2), (1, 3)]),
}


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("case", _MISSING)
def test_a_missing_community_raises_where_networkx_raises(name, case):
    G, ebunch = _MISSING[case]
    want = run(name, G, "networkx", ebunch=ebunch)
    assert check(name, G, ebunch=ebunch)
    if case not in {
        "common neighbor of two communities",
        "common neighbor of a NaN pair",
        "every pair has the attribute",
    }:
        assert isinstance(want, tuple)
        assert want[0] != "on the call"
        assert want[1] is nx.NetworkXAlgorithmError
        assert want[3] == (KeyError, ("community",))


def _k6(*missing):
    G = nx.complete_graph(6)
    nx.set_node_attributes(G, 0, "community")
    for node in missing:
        del G.nodes[node]["community"]
    return G


@pytest.mark.parametrize("name", NAMES)
def test_which_of_several_missing_common_neighbors_networkx_names_is_left_to_it(name):
    G = _k6(2, 3, 4)
    for ebunch in ([(0, 1)], [(0, 5), (1, 1)], [(5, 5)], None):
        assert "may meet two nodes without community" in declined(name, G, ebunch=ebunch)
        assert not check(name, G, ebunch=ebunch)
    # Where NetworkX raises earlier, on a node it names first, the pair is never reached.
    for ebunch in ([(2, 0), (0, 1)], [(0, 3), (0, 1)], [(0, 1, 2)], [(0, 9), (0, 1)]):
        assert check(name, G, ebunch=ebunch)
    assert check(name, _k6(2), ebunch=None)


@pytest.mark.parametrize("name", NAMES)
def test_every_non_edge_with_no_pair_meeting_two_nodes_without_a_community(name):
    """Nodes without a community, or with NaN, may have many neighbors without one."""
    G = nx.path_graph(7)
    G.add_edges_from([(1, 3), (4, 1), (4, 5)])
    H = G.copy()
    nx.set_node_attributes(G, {0: 0, 4: NAN, 6: 0}, "community")
    assert check(name, G, ebunch=None)
    nx.set_node_attributes(H, {0: 0, 2: 0, 4: NAN, 6: 0}, "community")  # 2 meets 1 and 3
    assert "may meet two nodes" in declined(name, H, ebunch=None)


@pytest.mark.parametrize("name", NAMES)
def test_values_networkx_takes_as_equal(name):
    G = nx.complete_graph(6)
    G.add_edge(6, 0)
    values = [1, 1.0, True, complex(1, 0), b"1", (1,), "1"]
    nx.set_node_attributes(G, dict(enumerate(values)), "community")
    ebunch = list(itertools.product(G, repeat=2))
    assert check(name, G, ebunch=ebunch)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "values",
    [
        [NAN, NAN, 0.0, -0.0, 0, None, NAN],  # one NaN object, equal to nothing
        [float("nan") for _ in range(7)],
        [complex(NAN, 0), 0j, 0, (0, NAN), (0, NAN), frozenset([1, 2]), frozenset([2, 1])],
        [None] * 7,
        [b"a", "a", b"a", 2**70, float(2**70), True, 1],
    ],
)
def test_awkward_values(name, values):
    G = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 0), (0, 3), (1, 5)])
    G.add_edge(2, 2)
    nx.set_node_attributes(G, dict(enumerate(values)), "community")
    ebunch = list(itertools.product(G, repeat=2))
    assert check(name, G, ebunch=ebunch)
    assert check(name, G, ebunch=None)


class Loud:
    """Equal to every other Loud, but hashed by identity."""

    def __eq__(self, other):
        return isinstance(other, Loud)

    __hash__ = object.__hash__


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    ("values", "match"),
    [
        ([Fraction(1, 2), 0.5, Decimal(1), 1], "compares communities such as Fraction"),
        ([1, np.int64(1), 2, 2], "compares communities such as int64"),
        ([np.bool_(True), 2**70, 2, 2], "compares communities such as bool"),
        ([np.str_("a"), "a", 2, 2], "compares communities such as str_"),
        ([(1, np.float64(2)), (1, 2.0), 2, 2], "compares communities such as tuple"),
        ([Loud(), Loud(), 1, 1], "compares communities such as Loud"),
        ([(1, Loud()), (1, Loud()), 1, 1], "compares communities such as tuple"),
        ([[1], [1], 2, 2], "cannot be read"),
    ],
)
def test_values_whose_equality_a_dict_may_not_share_are_left_to_networkx(name, values, match):
    G = nx.cycle_graph(4)
    nx.set_node_attributes(G, dict(enumerate(values)), "community")
    assert match in declined(name, G, ebunch=[(0, 2)])
    assert not check(name, G, ebunch=[(0, 2), (1, 3)])


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("community", [0, ("c", 1), True, 2.5, "two words"])
def test_attribute_names_other_than_community(name, community):
    G = path()
    for node in G:
        G.nodes[node][community] = G.nodes[node].pop("community")
    G.nodes[1][1] = "other"  # True looks up 1
    assert check(name, G, ebunch=[(0, 2), (1, 3), (2, 4)], community=community)
    assert check(name, G, ebunch=None, community=community)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("community", [None, len, [1], {"a": 1}])
def test_attribute_names_networkx_reads_otherwise_are_left_to_it(name, community):
    G = path()
    assert isinstance(Dispatcher.can_run(name, (G, [(0, 2)], community), {}), str)
    with pytest.raises(NotImplementedError):
        run(name, G, "graphblas", ebunch=[(0, 2)], community=community)
    assert not check(name, G, ebunch=[(0, 2)], community=community)


@pytest.mark.parametrize(
    ("delta", "served"),
    [
        (0, True),
        (-1, True),
        (0.0, True),
        (-0.0, True),
        (False, True),
        (-math.inf, True),
        (-(10**400), True),
        (NAN, True),
        (math.inf, True),
        (5e-324, True),
        (1e-300, True),
        (1, True),
        (True, True),
        (0.25, True),
        (2**52 - 1, True),
        (2**52, False),
        (10**400, False),
        (np.float64(0.5), False),
        (np.int64(1), False),
        (Fraction(1, 2), False),
        ("x", False),
        (None, False),
    ],
)
def test_delta(delta, served):
    """Raises on the call for delta <= 0; other types of number are left to NetworkX."""
    G = path()
    G.add_edge(0, 2)
    ebunch = [(0, 2), (0, 1), (0, 4), (1, 3), (0, 0), (2, 2), (3, 3)]
    assert check("within_inter_cluster", G, ebunch=ebunch, delta=delta) is served
    assert check("within_inter_cluster", G, ebunch=None, delta=delta) is served


def test_delta_is_checked_before_the_pairs():
    G = path(n3=None)
    want = run("within_inter_cluster", G, "networkx", ebunch=[(0, 9)], delta=0)
    assert want[:2] == ("on the call", nx.NetworkXAlgorithmError)
    assert run("within_inter_cluster", G, "graphblas", ebunch=[(0, 9)], delta=0) == want
    with pytest.raises(nx.NetworkXAlgorithmError, match="Delta"):
        nxapi.within_inter_cluster(G, [(0, 9)], delta=-1)


def test_ratios_are_networkx_s_to_the_last_bit():
    G = nx.complete_graph(12)
    nx.set_node_attributes(G, {i: i % 3 for i in G}, "community")
    for delta in (0.001, 0.1, 0.3, 1e-300, 7, 1 / 3):
        want = run("within_inter_cluster", G, "networkx", ebunch=None, delta=delta)
        assert run("within_inter_cluster", G, "graphblas", ebunch=None, delta=delta) == want


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("cls", [nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph])
def test_directed_and_multigraphs_raise_on_the_call(name, cls):
    G = cls(path())
    want = run(name, G, "networkx", ebunch=[(0, 9)])
    assert want[:2] == ("on the call", nx.NetworkXNotImplemented)
    assert run(name, G, "graphblas", ebunch=[(0, 9)]) == want
    with pytest.raises(nx.NetworkXNotImplemented):
        getattr(nxapi, name)(G, [(0, 2)])


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("which", _INVALID)
def test_ebunch_is_checked_on_the_call(name, which):
    G = path(n2=None)
    want = run(name, G, "networkx", ebunch=_INVALID[which])
    assert want[0] == "on the call"
    assert run(name, G, "graphblas", ebunch=_INVALID[which]) == want


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("which", _CONTAINERS)
def test_ebunch_containers(name, which):
    """An iterator is used up by NetworkX's check, and nothing is scored or raised."""
    for G in (path(), path(n2=None)):
        assert check(name, G, ebunch=_CONTAINERS[which])


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "G",
    [nx.Graph(), nx.empty_graph(1), nx.empty_graph(4), nx.Graph([(0, 0)])],
    ids=["null", "one node", "edgeless", "one self-loop"],
)
def test_small_graphs(name, G):
    for missing in (False, True):
        G = G.copy()
        if not missing:
            nx.set_node_attributes(G, 0, "community")
        for ebunch in (None, [], list(itertools.product(G, repeat=2))):
            assert check(name, G, ebunch=ebunch)


@pytest.mark.parametrize("labels", ["str", "tuple", "shuffled"])
def test_every_non_edge_comes_in_networkx_order(labels):
    G = nx.gnp_random_graph(40, 0.1, seed=3)
    order = np.random.default_rng(3).permutation(40).tolist()
    mapping = {
        "str": {i: f"n{j}" for i, j in enumerate(order)},
        "tuple": {i: (j % 3, str(j)) for i, j in enumerate(order)},
        "shuffled": {i: 1000 + 7 * j for i, j in enumerate(order)},
    }[labels]
    H = nx.Graph()
    H.add_nodes_from((mapping[i], {"community": i % 4}) for i in order)
    H.add_edges_from(nx.relabel_nodes(G, mapping).edges)
    for name in NAMES:
        want = run(name, H, "networkx", ebunch=None)
        assert [t[:2] for t in run(name, H, "graphblas", ebunch=None)] == [t[:2] for t in want]


@pytest.mark.parametrize("name", NAMES)
def test_views(name):
    G = path(n3=None, n6=1)
    G.add_edges_from([(4, 6), (2, 6), (0, 6)])
    views = {
        "subgraph": G.subgraph([0, 1, 2, 4, 6]),
        "restricted": nx.restricted_view(G, [3], [(0, 1)]),
        "edge subgraph": G.edge_subgraph([(0, 1), (1, 2), (2, 6), (4, 6)]),
    }
    for view in views.values():
        for ebunch in (None, list(itertools.product(view, repeat=2))):
            assert check(name, view, ebunch=ebunch)


def test_one_conversion_serves_every_name_and_attribute():
    G = path(n4=2)
    nx.set_node_attributes(G, {i: i // 2 for i in G}, "other")
    with nx.config(cache_converted_graphs=True):
        for _ in range(2):
            for name, community in itertools.product(NAMES, ["community", "other"]):
                assert check(name, G, ebunch=None, community=community)
        nx.attribute_assortativity_coefficient(G, "community", backend="graphblas")
        for name in NAMES:
            assert check(name, G, ebunch=[(0, 2), (1, 3)])


def test_direct_calls():
    G = path(n3=None)
    for name in NAMES:
        func = getattr(nxapi, name)
        want = run(name, G, "networkx", ebunch=[(0, 2), (2, 4), (0, 3)])
        triples = func(G, [(0, 2), (2, 4), (0, 3)])
        assert next(triples)[:2] == (0, 2)
        assert next(triples)[:2] == (2, 4)
        with pytest.raises(nx.NetworkXAlgorithmError, match=r"Node 3$") as info:
            next(triples)
        assert _cause(info.value) == want[3]
        with pytest.raises(NotImplementedError, match="does not carry it"):
            func(ga.Graph.from_networkx(G), [(0, 2)])


def test_every_name_is_dispatched_and_reads_the_attribute():
    from _nx_graphblas import get_info

    for name in NAMES:
        assert name in get_info()["functions"]
        assert getattr(Dispatcher, name)._reads_node_attribute
