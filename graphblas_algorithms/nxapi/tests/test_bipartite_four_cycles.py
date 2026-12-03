"""robins_alexander_clustering and butterflies against NetworkX and against plain counts.

The clustering is NetworkX's to the bit, and of its type: the integer 0 where NetworkX returns
that early, else a float. `butterflies` is NetworkX 3.7's; NetworkX 3.6.1 has no `butterflies`,
so there it is checked against a count made here, as everywhere.
"""

import itertools
import math

import networkx as nx
import numpy as np
import pytest
from networkx.algorithms import bipartite

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

HAS_BUTTERFLIES = hasattr(bipartite, "butterflies")


def reference(G):
    """Per-node four-cycles and NetworkX's three-path count, from neighbor sets, in ints.

    A node's four-cycles are C(c, 2) over each other node sharing `c` neighbors with it; the
    paths of three edges whose ends differ, counted from both ends, as NetworkX counts them.
    """
    nbrs = {v: set(G[v]) for v in G}
    cycles = {v: sum(math.comb(len(nbrs[v] & nbrs[w]), 2) for w in G if w != v) for v in G}
    paths = sum(
        (len(nbrs[u]) - 1) * (len(nbrs[w]) - 1) - len(nbrs[u] & nbrs[w]) for u in G for w in nbrs[u]
    )
    return cycles, paths


def expected_clustering(G):
    """NetworkX's arithmetic, on the counts made here."""
    if G.order() < 4 or G.size() < 3:
        return 0
    cycles, paths = reference(G)
    L_3 = paths / 2
    if L_3 == 0:
        return 0
    return sum(cycles.values()) / L_3


def _shuffled(G, rng, prefix=None):
    nodes = list(G)
    name = (lambda u: f"{prefix}{u}") if prefix else (lambda u: u)
    H = nx.Graph()
    H.add_nodes_from(name(nodes[i]) for i in rng.permutation(len(nodes)))
    edges = list(G.edges)
    H.add_edges_from((name(edges[i][0]), name(edges[i][1])) for i in rng.permutation(len(edges)))
    return H


def _random_graphs():
    """Seeded graphs: bipartite and not, dense and sparse, with hubs, labels, isolates."""
    rng = np.random.default_rng(62)

    def randint(a, b):
        return int(rng.integers(a, b + 1))

    graphs = []
    for i in range(80):
        a, b = randint(1, 14), randint(1, 14)
        p = [0.1, 0.25, 0.5, 0.8, 1.0][i % 5]
        graphs.append((f"bipartite{i}", bipartite.random_graph(a, b, p, seed=i)))
    for i in range(30):
        a, b = randint(2, 30), randint(2, 30)
        k = randint(0, a * b)
        graphs.append((f"gnmk{i}", bipartite.gnmk_random_graph(a, b, k, seed=100 + i)))
    for i in range(20):
        G = nx.Graph(bipartite.preferential_attachment_graph([randint(1, 4)] * 25, 0.4, seed=i))
        graphs.append((f"hubs{i}", G))
    graphs.extend(
        (f"complete{a}x{b}", nx.complete_bipartite_graph(a, b))
        for a in range(1, 6)
        for b in range(a, 6)
    )
    for i in range(60):
        n = randint(0, 25)
        G = nx.gnp_random_graph(n, [0.05, 0.15, 0.3, 0.6][i % 4], seed=200 + i)
        graphs.append((f"gnp{i}", G))  # mostly not bipartite: triangles and odd cycles
    graphs.extend(
        (f"grid{a}x{b}", nx.grid_2d_graph(a, b)) for a in range(1, 6) for b in range(a, 7)
    )
    graphs.extend((f"hypercube{d}", nx.hypercube_graph(d)) for d in range(1, 6))
    graphs.extend((f"cycle{n}", nx.cycle_graph(n)) for n in range(3, 11))
    graphs.extend((f"tree{i}", nx.random_labeled_tree(randint(1, 30), seed=i)) for i in range(15))
    graphs.extend((f"star{n}", nx.star_graph(n)) for n in range(8))
    graphs.extend((f"complete{n}", nx.complete_graph(n)) for n in range(8))
    for i in range(40):
        G = bipartite.random_graph(randint(2, 12), randint(2, 12), 0.4, seed=300 + i)
        G.add_nodes_from(range(len(G), len(G) + randint(0, 3)))  # isolated nodes
        graphs.append((f"labels{i}", _shuffled(G, rng, prefix=["n", "", "v "][i % 3] or None)))
    return graphs


GRAPHS = _random_graphs()


def test_there_are_enough_graphs():
    assert len(GRAPHS) >= 300


@pytest.mark.parametrize(("name", "G"), GRAPHS, ids=[name for name, _ in GRAPHS])
def test_clustering_is_networkx_s_to_the_bit(name, G):
    want = bipartite.robins_alexander_clustering(G)
    got = bipartite.robins_alexander_clustering(G, backend="graphblas")
    assert type(got) is type(want)
    assert got == want
    assert got == expected_clustering(G)


@pytest.mark.parametrize(("name", "G"), GRAPHS, ids=[name for name, _ in GRAPHS])
def test_butterflies_count_each_node_s_four_cycles(name, G):
    cycles, _ = reference(G)
    got = nxapi.bipartite.butterflies(G)
    assert got == cycles
    assert list(got) == list(G)
    assert all(type(count) is int for count in got.values())
    if HAS_BUTTERFLIES:
        want = bipartite.butterflies(G)
        got = bipartite.butterflies(G, backend="graphblas")
        assert got == want
        assert list(got) == list(want)


def test_the_early_zeros_are_ints():
    for G in [nx.Graph(), nx.path_graph(3), nx.Graph([(0, 1), (2, 3)]), nx.star_graph(6)]:
        got = bipartite.robins_alexander_clustering(G, backend="graphblas")
        assert got == 0
        assert type(got) is int
    # Three-paths but no four-cycles: a float.
    got = bipartite.robins_alexander_clustering(nx.path_graph(4), backend="graphblas")
    assert got == 0.0
    assert type(got) is float


def test_known_values():
    assert bipartite.robins_alexander_clustering(nx.cycle_graph(4), backend="graphblas") == 1.0
    assert (
        bipartite.robins_alexander_clustering(
            nx.complete_bipartite_graph(3, 3), backend="graphblas"
        )
        == 1.0
    )
    # K4 is not bipartite: 3 four-cycles over 12 three-paths whose ends differ.
    assert bipartite.robins_alexander_clustering(nx.complete_graph(4), backend="graphblas") == 1.0
    G = nx.complete_bipartite_graph(4, 5)
    counts = nxapi.bipartite.butterflies(G)
    assert counts == {v: math.comb(5 if v < 4 else 4, 2) * (3 if v < 4 else 4) for v in G}


def test_a_larger_graph():
    G = bipartite.gnmk_random_graph(300, 400, 3000, seed=62)
    assert bipartite.robins_alexander_clustering(
        G, backend="graphblas"
    ) == bipartite.robins_alexander_clustering(G)
    cycles, _ = reference(G)
    assert nxapi.bipartite.butterflies(G) == cycles


def test_hubs():
    """A hub is a middle only of wedges from nodes of higher degree."""
    G = nx.star_graph(200)
    G.add_edges_from((i, 300 + i % 7) for i in range(1, 201))
    cycles, _ = reference(G)
    assert nxapi.bipartite.butterflies(G) == cycles
    assert bipartite.robins_alexander_clustering(G, backend="graphblas") == expected_clustering(G)


def test_a_graph_whose_ids_do_not_follow_its_node_order():
    """The `union` here lists the second graph's nodes first but numbers them last."""
    U = nx.union(nx.cycle_graph(4), nx.relabel_nodes(nx.path_graph(3), str), backend="graphblas")
    assert list(U) == ["0", "1", "2", 0, 1, 2, 3]
    got = nxapi.bipartite.butterflies(U)
    assert list(got) == list(U)
    assert got == {"0": 0, "1": 0, "2": 0, 0: 1, 1: 1, 2: 1, 3: 1}


@pytest.mark.parametrize("budget", [1, 7, 60])
def test_rows_in_blocks(monkeypatch, budget):
    """Blocks of a row or a few, as a dense graph's rows come: the same counts."""
    from graphblas_algorithms.algorithms.bipartite import cluster

    monkeypatch.setattr(cluster, "_BLOCK_WEDGES", budget)
    chosen = GRAPHS[::7] + [(name, G) for name, G in GRAPHS if name.startswith("hubs")]
    for _, G in chosen:
        cycles, _ = reference(G)
        assert nxapi.bipartite.butterflies(G) == cycles
        got = nxapi.bipartite.robins_alexander_clustering(G)
        want = expected_clustering(G)
        assert type(got) is type(want)
        assert got == want


def test_the_kernels_module_cluster_is_not_hidden():
    from graphblas_algorithms import algorithms

    assert algorithms.cluster.__name__ == "graphblas_algorithms.algorithms.cluster"
    assert (
        algorithms.bipartite.cluster.__name__ == "graphblas_algorithms.algorithms.bipartite.cluster"
    )


# What is left to NetworkX, and the errors


def _outcome(f):
    try:
        return f()
    except Exception as exc:
        return type(exc), str(exc)


def _self_loop_graphs():
    G = nx.complete_bipartite_graph(3, 3)
    G.add_edge(0, 0)
    H = nx.Graph([(0, 0), (1, 1), (2, 2), (3, 3), (0, 1)])  # NetworkX 3.6.1 gives 2.0, 3.7 0.0
    return [G, H]


@pytest.mark.parametrize("which", [0, 1])
def test_self_loops_are_left_to_networkx(which):
    G = _self_loop_graphs()[which]
    with pytest.raises(NotImplementedError):
        bipartite.robins_alexander_clustering(G, backend="graphblas")
    with nx.config.backend_priority(algos=["graphblas"]):
        assert _outcome(lambda: bipartite.robins_alexander_clustering(G)) == _outcome(
            lambda: bipartite.robins_alexander_clustering(G, backend="networkx")
        )
    for func in [nxapi.bipartite.robins_alexander_clustering, nxapi.bipartite.butterflies]:
        with pytest.raises(NotImplementedError, match="self-loops"):
            func(G)
        with pytest.raises(NotImplementedError, match="self-loops"):
            func(ga.Graph.from_networkx(G))
    if HAS_BUTTERFLIES:
        with nx.config.backend_priority(algos=["graphblas"]):
            assert bipartite.butterflies(G) == bipartite.butterflies(G, backend="networkx")


@pytest.mark.parametrize(
    "G", [nx.DiGraph([(0, 1), (1, 2), (2, 3), (3, 0)]), nx.DiGraph([(0, 1)])], ids=["C4", "edge"]
)
def test_a_directed_graph_is_left_to_networkx(G):
    """NetworkX 3.6.1 counts successors, 3.7 raises from `butterflies` past its early zeros."""
    with pytest.raises(NotImplementedError, match="not implemented by 'graphblas'"):
        bipartite.robins_alexander_clustering(G, backend="graphblas")
    with nx.config.backend_priority(algos=["graphblas"]):
        assert _outcome(lambda: bipartite.robins_alexander_clustering(G)) == _outcome(
            lambda: bipartite.robins_alexander_clustering(G, backend="networkx")
        )
    with pytest.raises(NotImplementedError, match="directed"):
        nxapi.bipartite.robins_alexander_clustering(G)
    # `butterflies` is not for directed graphs, as NetworkX's.
    for H in [G, ga.DiGraph.from_networkx(G)]:
        with pytest.raises(nx.NetworkXNotImplemented):
            nxapi.bipartite.butterflies(H)
    if HAS_BUTTERFLIES:
        with pytest.raises(nx.NetworkXNotImplemented):
            bipartite.butterflies(G, backend="graphblas")


def test_a_multigraph_is_left_to_networkx():
    G = nx.MultiGraph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 1)])
    with pytest.raises(NotImplementedError, match="not implemented by 'graphblas'"):
        bipartite.robins_alexander_clustering(G, backend="graphblas")
    with nx.config.backend_priority(algos=["graphblas"]):
        assert bipartite.robins_alexander_clustering(G) == bipartite.robins_alexander_clustering(
            G, backend="networkx"
        )


NBUNCHES = {
    "one node": 0,
    "list with absent and repeated": [5, 9, 0, 5],
    "tuple": (1, 2),
    "unhashable member": [0, [1]],
    "non-iterable": 3.5,
    "string": "ab",
    "empty": [],
    "set": {4, 3},
}


@pytest.mark.parametrize("case", sorted(NBUNCHES))
def test_butterflies_nodes_as_nbunch_iter(case):
    G = nx.complete_bipartite_graph(3, 3)
    nodes = NBUNCHES[case]
    cycles, _ = reference(G)

    def by_nbunch_iter():
        return {v: cycles[v] for v in G.nbunch_iter(nodes)}

    want = _outcome(by_nbunch_iter)
    got = _outcome(lambda: nxapi.bipartite.butterflies(G, nodes=nodes))
    assert got == want
    if not isinstance(want, tuple):
        assert list(got) == list(want)
    if HAS_BUTTERFLIES:
        assert _outcome(lambda: bipartite.butterflies(G, nodes=nodes, backend="graphblas")) == want


def test_butterflies_of_a_graph_without_edges():
    G = nx.empty_graph(4)
    assert nxapi.bipartite.butterflies(G) == {0: 0, 1: 0, 2: 0, 3: 0}
    assert nxapi.bipartite.butterflies(G, nodes=[3, 1]) == {3: 0, 1: 0}
    assert nxapi.bipartite.butterflies(nx.Graph()) == {}


@pytest.mark.parametrize("limit", [10, 100])
def test_counts_that_could_pass_int64_raise_overflow_error(monkeypatch, limit):
    """On K(3, 3) the cycles' bound is 108 and the three-paths 72: either may pass the limit.

    The bound is seen after the conversion, so the call raises there, with NetworkX's fallback
    on too: an OverflowError is not a decline.
    """
    from graphblas_algorithms.algorithms.bipartite import cluster

    monkeypatch.setattr(cluster, "_COUNT_LIMIT", limit)
    for func in [nxapi.bipartite.robins_alexander_clustering, nxapi.bipartite.butterflies]:
        with pytest.raises(OverflowError, match="backend='networkx'"):
            func(nx.complete_bipartite_graph(3, 3))
    names = ["robins_alexander_clustering", *(["butterflies"] if HAS_BUTTERFLIES else [])]
    for name in names:
        G = nx.complete_bipartite_graph(3, 3)
        with (
            nx.config.backend_priority(algos=["graphblas"]),
            nx.config(fallback_to_nx=True),
            pytest.raises(OverflowError, match="2\\*\\*62"),
        ):
            getattr(bipartite, name)(G)
        assert "graphblas" in G.__networkx_cache__["backends"]  # converted, then raised
        with pytest.raises(OverflowError):
            getattr(bipartite, name)(G, backend="graphblas")
        assert getattr(bipartite, name)(G, backend="networkx") == (
            1.0 if name == "robins_alexander_clustering" else dict.fromkeys(G, 6)
        )


def test_the_count_limit_bounds_every_sum():
    """A node's four-cycles are at most half the square of its two-step walks."""
    for G in [nx.complete_bipartite_graph(4, 7), nx.hypercube_graph(4), nx.complete_graph(6)]:
        cycles, _ = reference(G)
        walks = {v: sum(len(G[x]) - 1 for x in G[v]) for v in G}
        assert all(cycles[v] <= walks[v] ** 2 / 2 for v in G)
        assert sum(cycles.values()) <= sum(w * w for w in walks.values()) / 2


def test_reference_counts_match_brute_force():
    """The count made here, against every four-cycle listed."""
    for G in [nx.complete_graph(5), nx.complete_bipartite_graph(3, 4), nx.hypercube_graph(3)]:
        found = set()
        for a, b, c, d in itertools.permutations(G, 4):
            if G.has_edge(a, b) and G.has_edge(b, c) and G.has_edge(c, d) and G.has_edge(d, a):
                found.add(frozenset([frozenset([a, c]), frozenset([b, d])]))
        cycles, _ = reference(G)
        assert sum(cycles.values()) == 4 * len(found)
