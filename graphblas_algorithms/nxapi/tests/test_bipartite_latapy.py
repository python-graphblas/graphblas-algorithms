"""Latapy's bipartite clustering, its average, and node redundancy against NetworkX.

The clustering adds a float term per node two steps away in the order of NetworkX's set of
those nodes, which this backend does not follow, so its values are NetworkX's within a
relative 1e-12, and checked against exact sums of fractions too. Redundancy is one division of
two integers, as NetworkX's, so it is NetworkX's to the bit.
"""

from fractions import Fraction

import networkx as nx
import numpy as np
import pytest
from networkx.algorithms import bipartite

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

MODES = ["dot", "min", "max"]


def _close(got, want):
    return got == want or abs(got - want) <= 1e-12 * max(abs(got), abs(want))


def reference_clustering(G, nodes=None, mode="dot"):
    """Each node's clustering as an exact fraction, from neighbor sets."""
    nbrs = {v: set(G[v]) for v in G}
    measure = {
        "dot": lambda u, v: len(nbrs[u] | nbrs[v]),
        "min": lambda u, v: min(len(nbrs[u]), len(nbrs[v])),
        "max": lambda u, v: max(len(nbrs[u]), len(nbrs[v])),
    }[mode]
    out = {}
    for v in G if nodes is None else nodes:
        far = {u for x in nbrs[v] for u in nbrs[x]} - {v}
        total = sum((Fraction(len(nbrs[u] & nbrs[v]), measure(u, v)) for u in far), Fraction(0))
        out[v] = total / len(far) if far else Fraction(0)
    return out


def reference_redundancy(G, nodes=None):
    """Each node's redundancy, as NetworkX divides it, from neighbor sets."""
    nbrs = {v: set(G[v]) for v in G}
    out = {}
    for v in G if nodes is None else nodes:
        near = sorted(nbrs[v], key=list(G).index)
        overlap = sum(
            1 for i, u in enumerate(near) for w in near[i + 1 :] if (nbrs[u] & nbrs[w]) - {v}
        )
        out[v] = (2 * overlap) / (len(near) * (len(near) - 1))
    return out


def _relabeled(G, rng, prefix):
    nodes = list(G)
    H = nx.Graph()
    H.add_nodes_from(f"{prefix}{nodes[i]}" for i in rng.permutation(len(nodes)))
    edges = list(G.edges)
    H.add_edges_from(
        (f"{prefix}{edges[i][0]}", f"{prefix}{edges[i][1]}") for i in rng.permutation(len(edges))
    )
    return H


def _graphs():
    """Seeded bipartite graphs: random, sparse and dense, with hubs, labels and isolates."""
    rng = np.random.default_rng(66)

    def randint(a, b):
        return int(rng.integers(a, b + 1))

    graphs = []
    for i in range(110):
        a, b = randint(1, 15), randint(1, 15)
        p = [0.08, 0.2, 0.4, 0.7, 1.0][i % 5]
        graphs.append((f"bipartite{i}", bipartite.random_graph(a, b, p, seed=i)))
    for i in range(40):
        a, b = randint(2, 30), randint(2, 30)
        graphs.append(
            (f"gnmk{i}", bipartite.gnmk_random_graph(a, b, randint(0, a * b // 2), seed=100 + i))
        )
    for i in range(25):
        G = nx.Graph(bipartite.preferential_attachment_graph([randint(1, 4)] * 25, 0.4, seed=i))
        graphs.append((f"hubs{i}", G))
    graphs.extend(
        (f"complete{a}x{b}", nx.complete_bipartite_graph(a, b))
        for a in range(1, 6)
        for b in range(a, 6)
    )
    graphs.extend(
        (f"grid{a}x{b}", nx.grid_2d_graph(a, b)) for a in range(1, 6) for b in range(a, 7)
    )
    graphs.extend((f"hypercube{d}", nx.hypercube_graph(d)) for d in range(1, 6))
    graphs.extend((f"cycle{n}", nx.cycle_graph(n)) for n in range(4, 21, 2))
    graphs.extend((f"path{n}", nx.path_graph(n)) for n in range(9))
    graphs.extend((f"tree{i}", nx.random_labeled_tree(randint(1, 30), seed=i)) for i in range(20))
    graphs.extend((f"star{n}", nx.star_graph(n)) for n in range(7))
    for i in range(45):
        G = bipartite.random_graph(randint(2, 12), randint(2, 12), 0.35, seed=300 + i)
        G.add_nodes_from(range(len(G), len(G) + randint(0, 3)))  # isolated nodes
        graphs.append((f"labels{i}", _relabeled(G, rng, ["n", "v ", "x"][i % 3])))
    return graphs


GRAPHS = _graphs()
IDS = [name for name, _ in GRAPHS]


def _not_bipartite():
    out = [(f"odd cycle{n}", nx.cycle_graph(n)) for n in (3, 5, 7)]
    out += [(f"complete{n}", nx.complete_graph(n)) for n in (3, 4, 6)]
    out += [(f"gnp{i}", nx.gnp_random_graph(14, 0.3, seed=i)) for i in range(20)]
    G = nx.path_graph(6)
    G.add_edge(5, 5)  # a self-loop is a cycle of odd length
    out.append(("path with a self-loop", G))
    H = nx.complete_bipartite_graph(3, 3)
    H.add_edges_from([(10, 11), (11, 12), (12, 10)])  # bipartite but for one far component
    out.append(("one odd component", H))
    return out


NOT_BIPARTITE = _not_bipartite()


def test_there_are_enough_graphs():
    assert len(GRAPHS) >= 300
    assert all(nx.is_bipartite(G) for _, G in GRAPHS)
    assert not any(nx.is_bipartite(G) for _, G in NOT_BIPARTITE)


@pytest.mark.parametrize(("name", "G"), GRAPHS, ids=IDS)
def test_latapy_clustering(name, G):
    for mode in MODES:
        want = bipartite.latapy_clustering(G, mode=mode)
        got = bipartite.latapy_clustering(G, mode=mode, backend="graphblas")
        exact = reference_clustering(G, mode=mode)
        assert list(got) == list(want)
        assert all(type(value) is float for value in got.values())
        assert all(_close(got[v], want[v]) for v in want), mode
        assert all(_close(got[v], float(exact[v])) for v in want), mode


@pytest.mark.parametrize(("name", "G"), GRAPHS, ids=IDS)
def test_average_clustering(name, G):
    for mode in MODES:
        want = bipartite.average_clustering(G, mode=mode) if len(G) else None
        if want is None:
            with pytest.raises(ZeroDivisionError):
                bipartite.average_clustering(G, mode=mode, backend="graphblas")
            continue
        got = bipartite.average_clustering(G, mode=mode, backend="graphblas")
        assert type(got) is float
        assert _close(got, want)


@pytest.mark.parametrize(
    ("name", "G"), GRAPHS + NOT_BIPARTITE, ids=IDS + [n for n, _ in NOT_BIPARTITE]
)
def test_node_redundancy_is_networkx_s_to_the_bit(name, G):
    if nx.number_of_selfloops(G):
        pytest.skip("left to NetworkX; tested below")
    nodes = [v for v in G if G.degree(v) >= 2]
    want = bipartite.node_redundancy(G, nodes)
    got = bipartite.node_redundancy(G, nodes, backend="graphblas")
    assert list(got) == list(want)
    assert all(type(value) is float for value in got.values())
    assert got == want
    assert got == reference_redundancy(G, nodes)


@pytest.mark.parametrize(("name", "G"), NOT_BIPARTITE, ids=[n for n, _ in NOT_BIPARTITE])
def test_a_graph_that_is_not_bipartite_raises_as_networkx(name, G):
    for func in [bipartite.latapy_clustering, bipartite.clustering, bipartite.average_clustering]:
        for kwargs in [{}, {"mode": "bad"}, {"nodes": [999]}]:
            with pytest.raises(nx.NetworkXError, match=r"^Graph is not bipartite$"):
                func(G, backend="graphblas", **kwargs)
    assert ga.algorithms.is_bipartite(ga.Graph.from_networkx(G)) is False


def test_is_bipartite():
    from graphblas_algorithms import algorithms

    rng = np.random.default_rng(6)
    for i in range(200):
        G = nx.gnp_random_graph(
            int(rng.integers(0, 16)), float(rng.choice([0.05, 0.12, 0.25])), seed=i
        )
        if i % 4 == 0 and len(G):
            v = int(rng.integers(0, len(G)))
            G.add_edge(v, v)
        assert algorithms.is_bipartite(ga.Graph.from_networkx(G)) == nx.is_bipartite(G)


# What the arguments do, three ways: NetworkX, this backend by name, and this backend first
# in NetworkX's priority (which hands a declined call to NetworkX).


def _outcome(f):
    try:
        out = f()
    except Exception as exc:
        return type(exc), str(exc)
    if isinstance(out, dict):
        return [(key, type(key), value) for key, value in out.items()]
    return out


def _three_ways(func, G, **kwargs):
    want = _outcome(lambda: func(G, backend="networkx", **kwargs))
    got = _outcome(lambda: func(G, backend="graphblas", **kwargs))
    with nx.config.backend_priority(algos=["graphblas"]):
        priority = _outcome(lambda: func(G, **kwargs))
    return want, got, priority


P = nx.path_graph(5)
K = nx.complete_bipartite_graph(2, 3)
ARGUMENTS = {
    "subset": (P, {"nodes": [3, 0]}),
    "repeated": (P, {"nodes": [3, 0, 3]}),
    "absent": (P, {"nodes": [3, 9, 0]}),
    "absent, bad mode": (P, {"nodes": [9], "mode": "bad"}),
    "one node, not a list": (P, {"nodes": 3}),
    "unhashable member": (K, {"nodes": [0, [1]]}),
    "empty": (P, {"nodes": []}),
    "set": (P, {"nodes": {4, 1}}),
    "string": (nx.relabel_nodes(P, str), {"nodes": "31"}),
    "1.0 for 1": (K, {"nodes": [1.0, 1, 2]}),
    "bad mode": (K, {"mode": "bad"}),
    "unhashable mode": (K, {"mode": ["dot"]}),
    "min": (P, {"mode": "min"}),
    "max": (P, {"mode": "max"}),
    "empty graph": (nx.Graph(), {}),
    "isolated nodes": (nx.empty_graph(3), {}),
    "isolated node asked": (nx.empty_graph(3), {"nodes": [1]}),
    "a leaf asked": (P, {"nodes": [0]}),
}


@pytest.mark.parametrize("case", sorted(ARGUMENTS))
@pytest.mark.parametrize("name", ["latapy_clustering", "average_clustering", "node_redundancy"])
def test_arguments_as_networkx(name, case):
    G, kwargs = ARGUMENTS[case]
    if name == "node_redundancy" and "mode" in kwargs:
        kwargs = {k: v for k, v in kwargs.items() if k != "mode"}
    want, got, priority = _three_ways(getattr(bipartite, name), G, **kwargs)
    if isinstance(want, list):
        assert len(got) == len(want)
        assert all(g[:2] == w[:2] and _close(g[2], w[2]) for g, w in zip(got, want, strict=True))
        assert priority == got
    elif isinstance(want, float):
        assert _close(got, want)
        assert priority == got
    else:
        assert got == want
        assert priority == want


@pytest.mark.parametrize("name", ["latapy_clustering", "average_clustering", "node_redundancy"])
def test_nodes_as_a_generator(name):
    """Read as NetworkX reads it: the average and redundancy read `nodes` twice."""
    func = getattr(bipartite, name)
    G = K if name == "node_redundancy" else P
    want = _outcome(lambda: func(G, nodes=(v for v in [3, 1]), backend="networkx"))
    got = _outcome(lambda: func(G, nodes=(v for v in [3, 1]), backend="graphblas"))
    assert got == want


def _with_self_loop(far):
    G = nx.complete_bipartite_graph(2, 3)
    G.add_edge(9 if far else 0, 9 if far else 0)
    G.add_node(9)
    return G


@pytest.mark.parametrize("far", [False, True])
def test_redundancy_with_a_self_loop_is_left_to_networkx(far):
    G = _with_self_loop(far)
    nodes = [0, 1]
    want, got, priority = _three_ways(bipartite.node_redundancy, G, nodes=nodes)
    assert got[0] is NotImplementedError
    assert priority == want
    with pytest.raises(NotImplementedError, match="self-loops"):
        nxapi.bipartite.node_redundancy(G, nodes)

    # Declined before `nodes` is read, so NetworkX still gets all of a generator: here it
    # meets the self-loop's node, of one neighbor, and raises, where an emptied generator
    # would give {}.
    def fresh():
        return (v for v in [0, 9])

    want = _outcome(lambda: bipartite.node_redundancy(G, nodes=fresh(), backend="networkx"))
    assert want[0] is nx.NetworkXError
    with nx.config.backend_priority(algos=["graphblas"]):
        assert _outcome(lambda: bipartite.node_redundancy(G, nodes=fresh())) == want


@pytest.mark.parametrize("name", ["latapy_clustering", "average_clustering", "node_redundancy"])
@pytest.mark.parametrize(
    "G",
    [
        nx.DiGraph([(0, 1), (1, 2), (2, 3)]),
        nx.DiGraph(nx.complete_bipartite_graph(2, 3)),
        nx.MultiGraph(K),
    ],
    ids=["directed path", "directed K2,3", "multigraph"],
)
def test_directed_graphs_and_multigraphs_are_left_to_networkx(name, G):
    func = getattr(bipartite, name)
    want, got, priority = _three_ways(func, G)
    assert got[0] is NotImplementedError
    assert "is not implemented by 'graphblas' backend for the given arguments" in got[1]
    assert priority == want
    if G.is_directed():
        with pytest.raises(NotImplementedError, match="directed"):
            getattr(nxapi.bipartite, name)(G)


@pytest.mark.parametrize("budget", [1, 9, 100])
def test_rows_in_blocks(monkeypatch, budget):
    """Blocks of a row or a few, as a large graph's rows come: the same values."""
    from graphblas_algorithms.algorithms.bipartite import basic

    monkeypatch.setattr(basic, "_BLOCK_WALKS", budget)
    for _, G in GRAPHS[::9] + [(n, G) for n, G in GRAPHS if n.startswith("hubs")]:
        for mode in MODES:
            got = nxapi.bipartite.latapy_clustering(G, mode=mode)
            exact = reference_clustering(G, mode=mode)
            assert all(_close(got[v], float(exact[v])) for v in G)
        nodes = [v for v in G if G.degree(v) >= 2]
        assert nxapi.bipartite.node_redundancy(G, nodes) == reference_redundancy(G, nodes)


def test_known_values():
    G = nx.path_graph(5)
    assert nxapi.bipartite.latapy_clustering(G) == {0: 0.5, 1: 1 / 3, 2: 0.5, 3: 1 / 3, 4: 0.5}
    assert nxapi.bipartite.average_clustering(G, nodes=[0, 2, 4]) == 0.5
    assert nxapi.bipartite.node_redundancy(nx.cycle_graph(4)) == dict.fromkeys(range(4), 1.0)
    # Not bipartite: redundancy does not ask. In K4 every pair of a node's neighbors meets at
    # the third.
    assert nxapi.bipartite.node_redundancy(nx.complete_graph(4)) == dict.fromkeys(range(4), 1.0)


def test_names_do_not_collide_with_the_unipartite_ones():
    """`clustering` and `average_clustering` stay NetworkX's top-level functions here."""
    from graphblas_algorithms import algorithms
    from graphblas_algorithms.interface import Dispatcher

    assert nxapi.clustering is nxapi.cluster.clustering
    assert nxapi.average_clustering is nxapi.cluster.average_clustering
    assert nxapi.bipartite.clustering is nxapi.bipartite.latapy_clustering
    assert Dispatcher.average_clustering is nxapi.cluster.average_clustering
    assert Dispatcher.bipartite_average_clustering is nxapi.bipartite.cluster.average_clustering
    assert Dispatcher.latapy_clustering is nxapi.bipartite.latapy_clustering
    assert algorithms.cluster.__name__ == "graphblas_algorithms.algorithms.cluster"
    assert not hasattr(algorithms, "latapy")


def test_a_graph_whose_ids_do_not_follow_its_node_order():
    """The `union` here lists the second graph's nodes first but numbers them last."""
    U = nx.union(nx.cycle_graph(4), nx.relabel_nodes(nx.path_graph(3), str), backend="graphblas")
    assert list(U) == ["0", "1", "2", 0, 1, 2, 3]
    got = nxapi.bipartite.latapy_clustering(U)
    assert list(got) == list(U)
    assert got == {"0": 1.0, "1": 0.0, "2": 1.0, 0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}
    assert nxapi.bipartite.node_redundancy(U, [0, 1, "1"]) == {0: 1.0, 1: 1.0, "1": 0.0}
