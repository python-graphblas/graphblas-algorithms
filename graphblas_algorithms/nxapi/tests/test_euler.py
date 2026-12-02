"""The Eulerian predicates against NetworkX's own answers, and the walks checked as walks.

An Eulerian circuit or path is not unique, so the walks are checked for what makes one: each
edge taken once, each edge starting where the last ended, from `source` when one is given.
Exceptions, and when they are raised, are NetworkX's.
"""

import itertools
from collections import Counter

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms import nxapi
from graphblas_algorithms.interface import Dispatcher

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

NAMES = ["is_eulerian", "has_eulerian_path", "is_semieulerian"]


def outcome(name, G, backend, **kwargs):
    try:
        return "value", getattr(nx, name)(G, backend=backend, **kwargs)
    except NotImplementedError:
        raise
    except Exception as exc:
        return "raised", type(exc), str(exc)


def same_as_networkx(name, G, **kwargs):
    got = outcome(name, G, "graphblas", **kwargs)
    assert got == outcome(name, G, "networkx", **kwargs)
    if got[0] == "value":
        assert type(got[1]) is bool
    return got


def automatic(name, G, **kwargs):
    """`name` with this backend first in NetworkX's priority: what a decline falls back to."""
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


def permuted(H, seed):
    """`H` as a backend graph whose ids are a shuffle of its node order."""
    import graphblas as gb

    import graphblas_algorithms as ga

    nodes = list(H)
    ids = np.random.default_rng(seed).permutation(len(nodes)).tolist()
    key_to_id = dict(zip(nodes, ids, strict=True))
    rows, cols = [], []
    for u, v in H.edges:
        rows.append(key_to_id[u])
        cols.append(key_to_id[v])
        if not H.is_directed() and u != v:
            rows.append(key_to_id[v])
            cols.append(key_to_id[u])
    n = len(nodes)
    A = gb.Matrix.from_coo(rows, cols, True, nrows=n, ncols=n, dtype=bool)
    G = (ga.DiGraph if H.is_directed() else ga.Graph)(A, key_to_id=key_to_id)
    assert list(G.to_networkx()) == nodes
    return G


def direct(func, *args, **kwargs):
    try:
        return "value", func(*args, **kwargs)
    except Exception as exc:
        return "raised", type(exc), str(exc)


GRAPHS = {
    "null": nx.Graph,
    "one node": lambda: nx.empty_graph(1),
    "two nodes": lambda: nx.empty_graph(2),
    "one self-loop": lambda: nx.Graph([(0, 0)]),
    "self-loop and isolated": lambda: plus(nx.Graph([(0, 0)]), nodes=[1]),
    "one edge": lambda: nx.path_graph(2),
    "path": lambda: nx.path_graph(5),
    "path, self-loops": lambda: plus(nx.path_graph(5), edges=[(0, 0), (2, 2), (4, 4)]),
    "path and isolated": lambda: plus(nx.path_graph(5), nodes=[9]),
    "cycle": lambda: nx.cycle_graph(6),
    "cycle and isolated": lambda: plus(nx.cycle_graph(6), nodes=["x"]),
    "two triangles": lambda: nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3)),
    "bowtie": lambda: nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2)]),
    "star": lambda: nx.star_graph(3),
    "K4": lambda: nx.complete_graph(4),
    "K5": lambda: nx.complete_graph(5),
    "petersen": nx.petersen_graph,
    "four odd": lambda: nx.Graph([(0, 1), (1, 2), (2, 3), (1, 4), (2, 5)]),
    "mixed keys": lambda: nx.Graph([("a", 1), (1, (2, 3)), ((2, 3), "a"), ("a", 2.5), (2.5, "b")]),
    "node order unlike edges": lambda: plus(nx.Graph(), nodes=[5, 3, 1, 4], edges=[(1, 4), (4, 5)]),
    "null directed": nx.DiGraph,
    "one node directed": lambda: nx.empty_graph(1, create_using=nx.DiGraph),
    "two nodes directed": lambda: nx.empty_graph(2, create_using=nx.DiGraph),
    "directed self-loop": lambda: nx.DiGraph([(0, 0)]),
    "directed self-loop and edge": lambda: nx.DiGraph([(0, 0), (0, 1)]),
    "docstring": lambda: nx.DiGraph({0: [3], 1: [2], 2: [3], 3: [0, 1]}),
    "directed cycle": lambda: nx.cycle_graph(5, create_using=nx.DiGraph),
    "directed path": lambda: nx.path_graph(5, create_using=nx.DiGraph),
    "directed path, reversed order": lambda: plus(
        nx.DiGraph(), nodes=[4, 3, 2, 1, 0], edges=nx.path_graph(5, create_using=nx.DiGraph).edges
    ),
    "both ways": lambda: nx.DiGraph([(0, 1), (1, 0), (1, 2), (2, 1)]),
    "two directed cycles": lambda: nx.disjoint_union(
        *[nx.cycle_graph(3, create_using=nx.DiGraph)] * 2
    ),
    "two sources": lambda: nx.DiGraph([(0, 2), (1, 2), (2, 3)]),
    "out-degree two over": lambda: nx.DiGraph(
        [(0, 1), (0, 2), (1, 3), (2, 3), (0, 4), (4, 0), (0, 5), (5, 0)]
    ),
    "unbalanced by two": lambda: nx.DiGraph([(0, 1), (0, 2), (1, 3), (2, 3)]),
    "path plus isolated directed": lambda: plus(
        nx.path_graph(3, create_using=nx.DiGraph), nodes=[7]
    ),
    "weighted": lambda: nx.DiGraph([(0, 1, {"weight": 2.5}), (1, 0, {"weight": -1})]),
}


@pytest.mark.parametrize("graph", list(GRAPHS))
@pytest.mark.parametrize("name", NAMES)
def test_matches_networkx(name, graph):
    same_as_networkx(name, GRAPHS[graph]())


WALKS = ["eulerian_circuit", "eulerian_path"]


def walk(func, *args, **kwargs):
    """A walk's edges, or what reading them raised; the call itself must not raise."""
    edges = func(*args, **kwargs)
    try:
        return "value", list(edges)
    except NotImplementedError:
        raise
    except Exception as exc:
        return "raised", type(exc), str(exc)


def assert_walk(name, got, want, H, source=None):
    """`got` is an Eulerian circuit or path of `H` (from `source`) where NetworkX found one."""
    if want[0] == "raised" or got[0] == "raised":
        assert got == want
        return
    edges = got[1]
    assert all(type(edge) is tuple and len(edge) == 2 for edge in edges)
    if H.is_directed():
        assert Counter(edges) == Counter(list(H.edges))
    else:
        assert Counter(map(frozenset, edges)) == Counter(map(frozenset, H.edges))
    assert all(v == u for (_, v), (u, _) in itertools.pairwise(edges))
    assert len(edges) == len(want[1])
    if edges and source is not None:
        assert edges[0][0] == source
    if edges and name == "eulerian_circuit":
        assert edges[-1][1] == edges[0][0]
    if edges and name == "eulerian_path" and want[1][0][0] != want[1][-1][1]:
        # A path that does not close has the ends every such path has.
        assert {edges[0][0], edges[-1][1]} == {want[1][0][0], want[1][-1][1]}
        if H.is_directed():
            assert edges[0][0] == want[1][0][0]


def check_walk(name, G, source=None):
    kwargs = {} if source is None else {"source": source}
    want = walk(getattr(nx, name), G, backend="networkx", **kwargs)
    got = walk(getattr(nx, name), G, backend="graphblas", **kwargs)
    assert_walk(name, got, want, G, source)
    return got


@pytest.mark.parametrize("graph", list(GRAPHS))
@pytest.mark.parametrize("name", WALKS)
def test_walks(name, graph):
    G = GRAPHS[graph]()
    check_walk(name, G)
    for source in G:
        check_walk(name, G, source)
    # `keys` is for multigraphs, as there.
    assert walk(getattr(nx, name), G, keys=True, backend="graphblas")[0] == check_walk(name, G)[0]


@pytest.mark.parametrize("name", WALKS)
def test_walks_raise_as_they_start(name):
    # Generators, as NetworkX's: nothing is raised until the first edge is asked for.
    for graph in ["null", "path and isolated", "two directed cycles", "four odd"]:
        G = GRAPHS[graph]()
        edges = getattr(nx, name)(G, backend="graphblas")
        want = walk(getattr(nx, name), G, backend="networkx")
        assert want[0] == "raised"
        with pytest.raises(want[1], match=want[2]):
            next(edges)


@pytest.mark.parametrize("graph", list(GRAPHS))
def test_has_eulerian_path_from_each_source(graph):
    G = GRAPHS[graph]()
    for source in G:
        same_as_networkx("has_eulerian_path", G, source=source)


@pytest.mark.parametrize("graph", list(GRAPHS))
def test_ids_not_in_node_order(graph):
    H = GRAPHS[graph]()
    for seed in range(3):
        G = permuted(H, seed)
        for name in NAMES:
            assert direct(getattr(nxapi, name), G) == direct(getattr(nx, name), H)
        for source in H:
            want = direct(nx.has_eulerian_path, H, source=source)
            assert direct(nxapi.has_eulerian_path, G, source=source) == want
        for name in WALKS:
            for source in [None, *H]:
                want = walk(getattr(nx, name), H, source=source)
                assert_walk(name, walk(getattr(nxapi, name), G, source=source), want, H, source)


@pytest.mark.parametrize("source", [99, "nope", (0, 1), [0]], ids=repr)
@pytest.mark.parametrize("graph", ["path", "cycle", "directed path", "docstring", "two nodes"])
@pytest.mark.parametrize("name", ["has_eulerian_path", *WALKS])
def test_a_source_not_in_the_graph_is_left_to_networkx(name, graph, source):
    # NetworkX answers True for an Eulerian graph and raises otherwise (KeyError, or TypeError
    # for an unhashable source), so the call is declined before conversion; the walks raise
    # NetworkXError or TypeError as they start.
    G = GRAPHS[graph]()
    reason = Dispatcher.can_run(name, (G,), {"source": source})
    assert isinstance(reason, str)
    with pytest.raises(NotImplementedError) as direct:
        getattr(nxapi, name)(G, source=source)
    assert str(direct.value) == reason
    if name == "has_eulerian_path":
        want = outcome(name, G, "networkx", source=source)
        assert automatic(name, G, source=source) == want
    else:
        want = walk(getattr(nx, name), G, source=source, backend="networkx")
        assert automatic_walk(name, G, source=source) == want
    assert Dispatcher.can_run(name, (G,), {"source": None}) is True


def automatic_walk(name, G, **kwargs):
    config = nx.config.backend_priority
    before = list(config.algos)
    config.algos = ["graphblas"]
    try:
        return walk(getattr(nx, name), G, **kwargs)
    finally:
        config.algos = before


def test_multigraphs_are_left_to_networkx():
    G = nx.MultiGraph([(0, 1), (0, 1)])
    assert isinstance(Dispatcher.can_run("is_eulerian", (G,), {}), str)
    assert automatic("is_eulerian", G) == ("value", True)
    for name in WALKS:
        assert isinstance(Dispatcher.can_run(name, (G,), {"keys": True}), str)
        want = walk(getattr(nx, name), G, keys=True, backend="networkx")
        assert automatic_walk(name, G, keys=True) == want


def _random_eulerian(rng, n, cycles, directed):
    """A union of random closed walks, so every node's degree is even (or balanced)."""
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(range(n))
    for _ in range(cycles):
        walk = rng.choice(n, size=min(n, int(rng.integers(2, 6))), replace=False).tolist()
        for u, v in itertools.pairwise([*walk, walk[0]]):
            if G.has_edge(u, v):
                return G  # an edge twice would need a multigraph; stop here
            G.add_edge(u, v)
    return G


@pytest.mark.parametrize("directed", [False, True])
def test_random_graphs(directed):
    rng = np.random.default_rng(25)
    for trial in range(60):
        n = int(rng.integers(1, 12))
        if trial % 3 == 0:
            G = (
                _random_eulerian(rng, n, int(rng.integers(1, 4)), directed)
                if n > 1
                else nx.empty_graph(1)
            )
        else:
            G = nx.gnm_random_graph(n, int(rng.integers(0, 2 * n)), seed=trial, directed=directed)
        if trial % 4 == 1 and n > 1:
            G.remove_edges_from(list(G.edges)[:1])  # one edge short of a circuit
        if trial % 5 == 2:
            G.add_edge(0, 0)
        for name in NAMES:
            same_as_networkx(name, G)
        for source in G:
            same_as_networkx("has_eulerian_path", G, source=source)
        for name in WALKS:
            for source in [None, *G]:
                check_walk(name, G, source)
