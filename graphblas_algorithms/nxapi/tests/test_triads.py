"""The triad census against NetworkX's own counts."""

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi
from graphblas_algorithms.interface import Dispatcher

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")


def outcome(G, backend, *args, **kwargs):
    try:
        return "value", nx.triadic_census(G, *args, backend=backend, **kwargs)
    except NotImplementedError:
        raise
    except Exception as exc:
        return "raised", type(exc), str(exc)


def same_as_networkx(G, *args, **kwargs):
    got = outcome(G, "graphblas", *args, **kwargs)
    want = outcome(G, "networkx", *args, **kwargs)
    assert got == want
    if got[0] == "value":
        assert list(got[1]) == list(want[1])  # NetworkX's order of the 16 names
        assert all(type(count) is int for count in got[1].values())
    return got


def automatic(G, *args, **kwargs):
    """The call with this backend first in NetworkX's priority: what a decline falls back to."""
    config = nx.config.backend_priority
    before = list(config.algos)
    config.algos = ["graphblas"]
    try:
        return "value", nx.triadic_census(G, *args, **kwargs)
    except Exception as exc:
        return "raised", type(exc), str(exc)
    finally:
        config.algos = before


def declined(G, nodelist):
    reason = Dispatcher.can_run("triadic_census", (G,), {"nodelist": nodelist})
    assert isinstance(reason, str)
    with pytest.raises(NotImplementedError) as direct:
        nxapi.triadic_census(G, nodelist)
    assert str(direct.value) == reason
    return reason


_BITS = ((0, 1, 1), (1, 0, 2), (0, 2, 4), (2, 0, 8), (1, 2, 16), (2, 1, 32))


@pytest.mark.parametrize("code", range(64))
def test_every_triad(code):
    # NetworkX's six bits, one per arc of three nodes: every one of the 16 types, in each of
    # its labellings.
    G = nx.DiGraph()
    G.add_nodes_from(range(3))
    G.add_edges_from((u, v) for u, v, bit in _BITS if code & bit)
    same_as_networkx(G)
    for nodelist in [[0], [1, 2], [2, 0, 1], []]:
        same_as_networkx(G, nodelist=nodelist)


def _random(seed, n, *, loops=False, mutual=0.3):
    rng = np.random.default_rng(seed)
    G = nx.gnm_random_graph(n, int(rng.integers(0, 3 * n + 1)), seed=seed, directed=True)
    arcs = list(G.edges)
    G.add_edges_from((v, u) for u, v in arcs[: int(mutual * len(arcs))])
    if loops and n:
        G.add_edges_from((v, v) for v in rng.choice(n, 2).tolist())
    return G


@pytest.mark.parametrize("seed", range(40))
def test_random_digraphs(seed):
    rng = np.random.default_rng(seed)
    G = _random(seed, int(rng.integers(0, 30)), loops=seed % 2 == 0, mutual=seed % 5 / 4)
    same_as_networkx(G)
    nodes = list(G)
    loops = {v for v in G if G.has_edge(v, v)}
    for k in [0, 1, 2, len(nodes) // 2, len(nodes) - 1, len(nodes)]:
        k = max(0, min(k, len(nodes)))
        nodelist = [nodes[j] for j in rng.choice(len(nodes), k, replace=False).tolist()]
        if loops <= set(nodelist) or len(nodelist) == len(nodes):
            same_as_networkx(G, nodelist=nodelist)
        else:
            declined(G, nodelist)
            assert automatic(G, nodelist=nodelist) == outcome(G, "networkx", nodelist=nodelist)


def test_self_loops_are_not_counted():
    G = _random(7, 12)
    H = G.copy()
    H.add_edges_from((v, v) for v in list(H)[::3])
    assert same_as_networkx(H) == same_as_networkx(G)
    # A self-loop inside `nodelist` changes nothing in NetworkX either.
    same_as_networkx(H, nodelist=list(H)[::3])


def test_null_and_tiny_graphs():
    for n in range(4):
        G = nx.empty_graph(n, create_using=nx.DiGraph)
        same_as_networkx(G)
        same_as_networkx(G, nodelist=[])
        same_as_networkx(G, nodelist=list(G))


_NODELISTS = {
    "duplicates": lambda G: [0, 0, 1],  # ValueError
    "not in G": lambda G: [0, 99],  # ValueError
    "a dict": lambda G: {0: "x", 3: "y"},
    "a set": lambda G: {1, 4},
    "a tuple": lambda G: (2, 5),
    "a range": lambda G: range(3),
    "a string of characters": lambda G: "ab",  # nodes "a" and "b", or ValueError
}


@pytest.mark.parametrize("nodelist", list(_NODELISTS))
def test_nodelist_is_read_as_networkx_reads_it(nodelist):
    G = _random(3, 9)
    same_as_networkx(G, nodelist=_NODELISTS[nodelist](G))
    H = nx.relabel_nodes(G, {0: "a", 1: "b", 2: "ab"})
    same_as_networkx(H, nodelist=_NODELISTS[nodelist](H))


def test_a_node_is_a_one_node_nodelist():
    G = nx.relabel_nodes(_random(4, 8), {0: "a", 1: "ab", 2: (5, 6)})
    same_as_networkx(G, nodelist="a")  # one node, of length 1
    same_as_networkx(G, nodelist="ab")  # one node, of length 2: ValueError
    same_as_networkx(G, nodelist=(5, 6))  # a node of G, not a sequence: ValueError


_UNREAD = {
    "an iterator": lambda: iter([0, 1]),  # no length: TypeError after NetworkX reads it
    "a node with no length": lambda: 3,  # TypeError
    "not a node or a sequence": lambda: 99,  # NetworkXError
    "an unhashable member": lambda: [[0], 1],  # NetworkXError
}


@pytest.mark.parametrize("nodelist", list(_UNREAD))
def test_a_nodelist_networkx_refuses_is_left_to_it(nodelist):
    G = _random(5, 8)
    declined(G, _UNREAD[nodelist]())
    assert automatic(G, nodelist=_UNREAD[nodelist]()) == outcome(
        G, "networkx", nodelist=_UNREAD[nodelist]()
    )
    assert automatic(G, nodelist=_UNREAD[nodelist]())[0] == "raised"


def test_undirected_raises_as_in_networkx():
    G = nx.path_graph(4)
    with pytest.raises(nx.NetworkXNotImplemented, match="not implemented for undirected type"):
        nx.triadic_census(G, backend="graphblas")
    with pytest.raises(nx.NetworkXNotImplemented, match="not implemented for undirected type"):
        nxapi.triadic_census(ga.Graph.from_networkx(G))


def test_multigraphs_are_left_to_networkx():
    G = nx.MultiDiGraph([(0, 1), (0, 1), (1, 2)])
    assert isinstance(Dispatcher.can_run("triadic_census", (G,), {}), str)
    assert automatic(G) == outcome(G, "networkx")


def permuted(H, seed):
    """`H` as a backend graph whose ids are a shuffle of its node order."""
    import graphblas as gb

    nodes = list(H)
    ids = np.random.default_rng(seed).permutation(len(nodes)).tolist()
    key_to_id = dict(zip(nodes, ids, strict=True))
    rows = [key_to_id[u] for u, _ in H.edges]
    cols = [key_to_id[v] for _, v in H.edges]
    n = len(nodes)
    A = gb.Matrix.from_coo(rows, cols, True, nrows=n, ncols=n, dtype=bool)
    G = ga.DiGraph(A, key_to_id=key_to_id)
    assert list(G.to_networkx()) == nodes
    return G


@pytest.mark.parametrize("seed", range(6))
def test_ids_not_in_node_order(seed):
    H = _random(seed + 100, 14, loops=True)
    loops = {v for v in H if H.has_edge(v, v)}
    for shuffle in range(3):
        G = permuted(H, shuffle)
        assert nxapi.triadic_census(G) == nx.triadic_census(H)
        nodelist = sorted(loops) + [v for v in H if v not in loops][:3]
        assert nxapi.triadic_census(G, nodelist) == nx.triadic_census(H, nodelist)
