"""Connectivity, cuts and disjoint paths, against what the words mean on small graphs."""

from itertools import combinations, pairwise, permutations

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, Vector
from graphblas.io import from_scipy_sparse
from scipy.sparse import coo_array

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms.connectivity import _disjoint_paths, _follow
from graphblas_algorithms.algorithms.exceptions import PointlessConcept

CLASSES = {False: ga.Graph, True: ga.DiGraph}


def random_graphs(seed, size=7):
    """A graph with labels in an order of their own, self-loops and weights, for both packages."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, size + 1))
    is_directed = bool(seed % 2)
    G = nx.gnp_random_graph(n, rng.uniform(0.2, 1), seed=seed, directed=is_directed)
    G.add_edges_from((i, i) for i in range(n) if rng.random() < 0.2)
    G = nx.relabel_nodes(G, dict(enumerate("node" + str(i) for i in rng.permutation(n).tolist())))
    for *_, data in G.edges(data=True):
        data["weight"] = int(rng.integers(0, 9))
    return G, CLASSES[is_directed].from_networkx(G, weight="weight")


def is_apart(G, source=None, target=None):
    """Whether `source` does not reach `target`, or some node some other."""
    if source is not None:
        return not nx.has_path(G, source, target)
    return any(len(nx.descendants(G, node)) < len(G) - 1 for node in G)


def fewest(G, kind, *pair):
    """Try all sets of edges or nodes, the smallest first."""
    H = G.copy()
    H.remove_edges_from(list(nx.selfloop_edges(G)))
    direct = 0
    if kind == "node" and pair and H.has_edge(*pair):
        H.remove_edge(*pair)
        direct = 1
    items = list(H.edges if kind == "edge" else H.nodes - set(pair))
    for k in range(len(items)):
        for some in combinations(items, k):
            K = H.copy()
            (K.remove_edges_from if kind == "edge" else K.remove_nodes_from)(some)
            if is_apart(K, *pair):
                return k + direct
    return len(items) + direct - (kind == "node" and not pair)


def edges_of(G, cut):
    rows, cols, _ = cut.to_coo()
    return list(zip(G.list_to_keys(rows), G.list_to_keys(cols), strict=True))


def check_cuts(G, H, *pair):
    """The cuts have as many edges and nodes as they should, and cut."""
    edges = edges_of(H, ga.minimum_edge_cut(H, *pair))
    assert len(set(edges)) == len(edges) == ga.edge_connectivity(H, *pair)
    K = G.copy()
    K.remove_edges_from(edges)
    assert is_apart(K, *pair) or len(G) == 1

    if pair and G.has_edge(*pair):
        with pytest.raises(ValueError, match="no nodes separate them"):
            ga.minimum_node_cut(H, *pair)
        return
    cut = ga.minimum_node_cut(H, *pair)
    assert cut.dtype == bool
    nodes = H.vector_to_set(cut)
    assert len(nodes) == ga.node_connectivity(H, *pair)
    K = G.copy()
    K.remove_nodes_from(nodes)
    assert is_apart(K, *pair) or len(K) == 1


def check_paths(G, H, source, target):
    for kind in ["edge", "node"]:
        paths = getattr(ga, f"{kind}_disjoint_paths")(H, source, target)
        assert len(paths) == getattr(ga, f"{kind}_connectivity")(H, source, target)
        for path in paths:
            assert path[0] == source
            assert path[-1] == target
            assert len(set(path)) == len(path)
            assert nx.is_path(G, path)
        used = [x for path in paths for x in (pairwise(path) if kind == "edge" else path[1:-1])]
        if not G.is_directed() and kind == "edge":
            used = [frozenset(edge) for edge in used]
        assert len(set(used)) == len(used)
        assert paths.count([source, target]) == G.has_edge(source, target)


@pytest.mark.parametrize("kind", ["edge", "node"])
def test_by_the_definition(kind):
    connectivity = getattr(ga, f"{kind}_connectivity")
    seen = set()
    for seed in range(150):
        G, H = random_graphs(seed, 5)
        value = connectivity(H)
        assert type(value) is int
        assert value == fewest(G, kind), seed
        seen.add((G.is_directed(), value))
        pair = list(G)[:2]
        assert connectivity(H, *pair) == fewest(G, kind, *pair), seed
    assert len(seen) > 6


def test_cuts_and_paths():
    for seed in range(200):
        G, H = random_graphs(seed, 12)
        check_cuts(G, H)
        pair = list(G)[-2:]
        check_cuts(G, H, *pair)
        check_paths(G, H, *pair)


def halves(count, *, share):
    """Two complete graphs of 8 nodes which share `count` nodes, or have as many edges between."""
    G = nx.complete_graph(8)
    if share:
        G.add_edges_from(combinations(range(8 - count, 16 - count), 2))
    else:
        G.add_edges_from(combinations(range(8, 16), 2))
        G.add_edges_from((i, 8 + i) for i in range(count))
    return G


@pytest.mark.parametrize("count", [1, 2, 4])
@pytest.mark.parametrize("one_way", [None, False, True])
def test_a_narrow_place(count, one_way):
    """`one_way`: many edges lead back, or forward, across the few."""
    G = halves(count, share=False)
    if one_way is not None:
        G = G.to_directed()
        G.add_edges_from((v, u) if one_way else (u, v) for u in range(8) for v in range(8, 16))
    order = np.random.default_rng(count).permutation(16).tolist()
    A = from_scipy_sparse(nx.to_scipy_sparse_array(G, order))
    H = CLASSES[G.is_directed()](A, id_to_key=order)
    assert ga.edge_connectivity(H) == count
    edges = edges_of(H, ga.minimum_edge_cut(H))
    if one_way:
        assert set(edges) == {(i, 8 + i) for i in range(count)}
    elif one_way is False:
        assert set(edges) == {(8 + i, i) for i in range(count)}
    else:
        assert {frozenset(edge) for edge in edges} == {frozenset((i, 8 + i)) for i in range(count)}
    assert ga.node_connectivity(H) == count
    check_cuts(G, H)


@pytest.mark.parametrize("count", [1, 3, 6])
def test_shared_nodes(count):
    G = halves(count, share=True)
    H = ga.Graph.from_networkx(G)
    assert ga.node_connectivity(H) == count
    assert H.vector_to_set(ga.minimum_node_cut(H)) == set(range(8 - count, 8))
    assert ga.edge_connectivity(H) == 7


@pytest.mark.parametrize(
    ("G", "edges", "nodes"),
    [
        (nx.hypercube_graph(5), 5, 5),
        (nx.circulant_graph(40, [1, 2, 3]), 6, 6),
        (nx.grid_2d_graph(9, 9), 2, 2),
        (nx.grid_2d_graph(7, 9, periodic=True), 4, 4),
        (nx.complete_bipartite_graph(4, 30), 4, 4),
        (nx.complete_graph(9), 8, 8),
        (nx.star_graph(9), 1, 1),
        (nx.petersen_graph(), 3, 3),
        (nx.cycle_graph(30, nx.DiGraph), 1, 1),
        (nx.empty_graph(1), 0, 0),
        (nx.empty_graph(3), 0, 0),
        (nx.path_graph(4, nx.DiGraph), 0, 0),
    ],
)
def test_known_graphs(G, edges, nodes):
    H = CLASSES[G.is_directed()].from_networkx(G)
    assert ga.edge_connectivity(H) == edges
    assert ga.node_connectivity(H) == nodes
    check_cuts(G, H)


@pytest.mark.parametrize("is_turned", [False, True])
def test_a_narrow_place_between_the_first_nodes(is_turned):
    """The set that grows starts with `a`, 0 and 6: the last two on either side of the cut."""
    left, right = range(6), range(6, 12)
    G = nx.DiGraph()
    G.add_edges_from(permutations(left, 2))
    G.add_edges_from(permutations(right, 2))
    G.add_edges_from((v, u) for u in left for v in right)  # many edges, but only the one way
    G.add_edges_from([(0, "a"), (6, "a"), (1 if is_turned else 7, "a")])
    G.add_edges_from(("a", v) for v in range(12))
    G.add_edges_from((u, "b") for u in range(12))
    G.add_edges_from(("b", v) for v in range(12))
    nodes = [*right, *left, "a", "b"] if is_turned else [*left, *right, "a", "b"]
    H = ga.DiGraph(from_scipy_sparse(nx.to_scipy_sparse_array(G, nodes)), id_to_key=nodes)
    assert ga.node_connectivity(H) == 2
    assert H.vector_to_set(ga.minimum_node_cut(H)) == {"a", "b"}


def test_an_edge_used_again():
    """The search uses an edge, frees it for a later path, and needs it for one more."""
    # fmt: off
    edges = [
        (0, 5), (0, 9), (0, 12), (0, 14), (1, 10), (2, 1), (2, 15), (4, 7), (5, 2), (5, 11),
        (7, 15), (9, 5), (9, 15), (10, 4), (11, 15), (12, 2), (12, 9), (14, 12),
    ]
    # fmt: on
    G = nx.DiGraph(edges)
    indptr, indices, _ = Matrix.from_coo(*zip(*edges, strict=True), 1, nrows=16, ncols=16).to_csr()
    is_end = bytearray(16)
    is_end[15] = 1
    count, _ = _disjoint_paths(indptr.tolist(), indices.tolist(), 0, is_end, 5)
    assert count == nx.edge_connectivity(G, 0, 15) == 4


def test_a_path_leaves_out_loops():
    """0 -> 1 -> 2 -> 1 -> 3, and 0 -> 4 -> 0 at the start."""
    edges = [(0, 1), (1, 3), (1, 2), (2, 1), (0, 4), (4, 0)]
    rows, cols = zip(*edges, strict=True)
    for order in [slice(None), slice(None, None, -1)]:
        flow = coo_array((np.ones(6), (rows[order], cols[order])), shape=(5, 5))
        assert list(_follow(flow, 1, 0, 3)) == [[0, 1, 3]]


def test_arguments():
    A = Matrix.from_coo([0, 1, 1, 2], [1, 0, 2, 1], [5, 5, 7, 7], nrows=3, ncols=3)
    G = ga.Graph(A, key_to_id={"a": 0, "b": 1, "c": 2})
    assert ga.edge_disjoint_paths(G, "a", "c") == [["a", "b", "c"]]
    assert ga.node_disjoint_paths(G, "c", "a") == [["c", "b", "a"]]
    assert ga.edge_connectivity(A, 0, 2) == 1
    for func in [
        ga.edge_connectivity,
        ga.node_connectivity,
        ga.minimum_edge_cut,
        ga.minimum_node_cut,
    ]:
        with pytest.raises(ValueError, match="or neither"):
            func(G, "a")
        with pytest.raises(ValueError, match="or neither"):
            func(G, target="a")
        with pytest.raises(PointlessConcept):
            func(ga.Graph(Matrix(int, 0, 0)))
    for func in [
        ga.edge_connectivity,
        ga.node_connectivity,
        ga.minimum_edge_cut,
        ga.minimum_node_cut,
        ga.edge_disjoint_paths,
        ga.node_disjoint_paths,
    ]:
        with pytest.raises(ValueError, match="the same node"):
            func(G, "a", "a")
        with pytest.raises(KeyError):
            func(G, "a", "absent")


def test_no_path():
    G = ga.DiGraph(Matrix.from_coo([1, 2], [0, 1], 1, nrows=3, ncols=3))
    assert ga.edge_disjoint_paths(G, 0, 2) == ga.node_disjoint_paths(G, 0, 2) == []
    assert ga.minimum_edge_cut(G, 0, 2).nvals == ga.minimum_node_cut(G, 0, 2).nvals == 0


WEIGHTS = {
    "small": lambda rng, _: int(rng.integers(0, 4)),  # with many equal cuts, and edges of weight 0
    "large": lambda rng, _: int(rng.integers(1, 2**55)),  # a float cannot hold their sums
    "floats": lambda rng, _: 10 ** rng.uniform(-12, 12),  # where a difference would lose the small
    "some inf": lambda rng, _: np.inf if rng.random() < 0.4 else float(rng.integers(1, 5)),
    # So that the least cut is often between groups, and not much less than around one node
    "groups": lambda rng, is_in_one: int(rng.integers(30, 90) if is_in_one else rng.integers(20)),
}


@pytest.mark.parametrize("kind", WEIGHTS)
def test_global_minimum_cut_is_the_least_of_all(kind):
    around_one = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(2, 9))
        G = nx.gnp_random_graph(n, rng.uniform(0.3, 1), seed=seed)
        G.add_edge(0, 0)  # which is in no cut
        for u, v, data in G.edges(data=True):
            data["weight"] = WEIGHTS[kind](rng, u % 2 == v % 2)
        rows, cols, weights = zip(*G.edges(data="weight"), strict=True)
        dtype = float if kind in {"floats", "some inf"} else int
        H = ga.Graph.from_coo(rows, cols, np.array(weights, dtype), n=n)

        def weight(side, G=G):
            return sum(w for u, v, w in G.edges(data="weight") if (u in side) != (v in side))

        sides = [{i for i in range(n) if number >> i & 1} for number in range(1, 2 ** (n - 1))]
        value, side = ga.global_minimum_cut(H)
        expected = min(map(weight, sides))
        assert type(value) is dtype
        assert value == (expected if dtype is int else pytest.approx(expected, rel=1e-12, abs=0))
        side = H.vector_to_set(side)
        assert 0 < len(side) <= n / 2
        around_one += len(side) == 1
        assert weight(side) == (value if dtype is int else pytest.approx(value, rel=1e-12, abs=0))
        assert ga.global_minimum_cut(H, weighted=False).value == ga.edge_connectivity(H)
    if kind == "groups":
        assert around_one < 60


def test_global_minimum_cut_between_groups():
    """The first cut that comes to mind, one node, is not the least here."""
    G = nx.disjoint_union(nx.complete_graph(30), nx.complete_graph(20))
    nx.set_edge_attributes(G, 5, "weight")
    G.add_weighted_edges_from([(3, 35, 6), (4, 36, 7)])
    G = ga.Graph.from_networkx(G, weight="weight")
    value, side = ga.global_minimum_cut(G)
    assert value == 13
    assert G.vector_to_set(side) == set(range(30, 50))
    cut = ga.edge_boundary(G, side, weighted=True)
    assert cut.nvals == 2
    assert cut.reduce_scalar().get() == 13


def test_global_minimum_cut_a_little_below_the_first():
    """Most graphs forgive it if nodes are joined at 0.9 of the least cut so far, but not this."""
    rows, cols = [0, 0, 1, 1, 2, 2, 2, 4, 5], [2, 3, 3, 4, 3, 4, 5, 5, 6]
    G = ga.Graph.from_coo(rows, cols, [13, 7, 9, 3, 16, 8, 4, 7, 21])
    value, side = ga.global_minimum_cut(G)
    assert (value, G.vector_to_set(side)) == (11, {5, 6})


@pytest.mark.parametrize("dtype", ["bool", "int8", "uint8", "uint64", "float32"])
def test_global_minimum_cut_of_any_dtype(dtype):
    weights = np.full(190, 1 if dtype == "bool" else 100, dtype)
    if dtype != "bool":
        weights[7] = 120
    G = ga.Graph.from_coo(*np.triu_indices(20, 1), weights)
    value, side = ga.global_minimum_cut(G)
    assert value == 19 * int(weights[0])
    assert type(value) is (float if dtype == "float32" else int)
    assert side.nvals == 1


def test_global_minimum_cut_of_equal_sums():
    """No node has less than another, so in each round few are joined, or only the last.

    The sum of the same weights in another order may be less, which must not end that.
    """
    for n, weights in [(60, [0.3, 0.1, 0.7]), (9, [0.9, 0.6, 0.3, 0.1])]:
        ids = np.arange(n)
        cols = [(ids + step) % n for step in range(1, len(weights) + 1)]
        rows = np.tile(ids, len(weights))
        G = ga.Graph.from_coo(rows, np.concatenate(cols), np.repeat(weights, n))
        assert ga.global_minimum_cut(G).value == pytest.approx(2 * sum(weights), rel=1e-12)


def test_global_minimum_cut_without_edges_of_weight_0():
    G = ga.Graph.from_coo([0, 1, 0], [1, 2, 2], [3, 3, 0])
    assert ga.global_minimum_cut(G).value == 3
    G = ga.Graph.from_coo([0, 1], [1, 2], [3, 0])
    assert ga.global_minimum_cut(G).value == 0


def test_global_minimum_cut_errors():
    for n in [0, 1]:
        with pytest.raises(PointlessConcept, match="two nodes"):
            ga.global_minimum_cut(ga.Graph.from_coo([], [], n=n))
    value, side = ga.global_minimum_cut(ga.Graph.from_coo([0, 1, 3], [1, 2, 4], n=5))
    assert value == 0
    assert side.isequal(Vector.from_coo([3, 4], True, size=5))
    with pytest.raises(ValueError, match="NaN"):
        ga.global_minimum_cut(ga.Graph.from_coo([0, 1], [1, 2], [1, np.nan]))
    with pytest.raises(OverflowError, match="Convert the weights to float"):
        ga.global_minimum_cut(ga.Graph.from_coo([0, 1], [1, 2], [2**62, 2**62]))
    with pytest.raises(TypeError, match="Expected an undirected graph"):
        ga.global_minimum_cut(ga.DiGraph.from_coo([0], [1]))
