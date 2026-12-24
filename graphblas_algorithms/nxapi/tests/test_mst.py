import math
from decimal import Decimal
from functools import partial

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix

import graphblas_algorithms as ga
from graphblas_algorithms.interface import Dispatcher

MAXIMUM = pytest.mark.parametrize("m", ["maximum", "minimum"])


def functions(m):
    return getattr(nx, f"{m}_spanning_edges"), getattr(nx, f"{m}_spanning_tree")


def random_graph(seed, *, distinct):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 40))
    G = nx.Graph(name="random")
    G.add_nodes_from(rng.permutation(n).tolist())
    G.add_edges_from(rng.integers(0, n, (int(rng.integers(0, 3 * n)), 2)).tolist())
    weights = rng.permutation(G.size()) if distinct else rng.integers(-2, 3, G.size())
    for (_, _, data), weight in zip(G.edges(data=True), weights.tolist(), strict=True):
        data["weight"] = weight / 2 if seed % 2 else weight
    return G


def as_dict(edges):
    return {frozenset((u, v)): data for u, v, data in edges}


@MAXIMUM
@pytest.mark.parametrize("seed", range(30))
def test_distinct_weights_have_one_forest(m, seed):
    G = random_graph(seed, distinct=True)
    H = ga.Graph.from_networkx(G, weight="weight")
    spanning_edges, spanning_tree = functions(m)
    expected = as_dict(spanning_edges(G))
    assert as_dict(spanning_edges(H)) == expected
    assert set(map(frozenset, spanning_edges(H, data=False))) == expected.keys()
    T = spanning_tree(H).to_networkx()
    assert as_dict(T.edges(data=True)) == expected
    assert set(T) == set(G)


@MAXIMUM
@pytest.mark.parametrize("weight", ["weight", "other", None])
@pytest.mark.parametrize("seed", range(20))
def test_ties(m, seed, weight):
    """Any forest of the best total will do, and it keeps the data whatever `weight` is."""
    G = random_graph(seed, distinct=False)
    T = functions(m)[1](ga.Graph.from_networkx(G, weight="weight"), weight=weight).to_networkx()
    expected = functions(m)[1](G, weight=weight)
    assert nx.is_forest(T)
    assert T.size() == expected.size()
    assert T.size(weight) == expected.size(weight)
    assert all(G.edges[u, v] == data for u, v, data in T.edges(data=True))


@MAXIMUM
@pytest.mark.parametrize("dtype", ["int8", "uint8", "int64", "uint64", "float32"])
@pytest.mark.parametrize("different", [1, 3, 200])
@pytest.mark.parametrize("by_node", [False, True])
def test_many_edges_between_few_nodes(m, dtype, different, by_node):
    """Of equal weights the first edge is taken, and no weight overflows when signs are turned."""
    rows, cols = np.triu_indices(150, 1)
    limits = np.finfo(dtype) if dtype == "float32" else np.iinfo(dtype)
    values = np.linspace(float(limits.min) / 2, float(limits.max) / 2, different).astype(dtype)
    values[0], values[-1] = limits.min, limits.max
    weights = np.random.default_rng(different).choice(values, rows.size)
    sign = -1 if m == "maximum" else 1
    if by_node:  # The light edges connect the first nodes, the next ones a few more, and so on
        weights[np.argsort(cols)] = np.sort(weights)[::sign]
    trees = nx.utils.UnionFind(range(150))
    expected = set()
    for _, u, v in sorted(zip([sign * x for x in weights.tolist()], rows, cols, strict=True)):
        if trees[u] != trees[v]:
            trees.union(u, v)
            expected.add((u, v))
    G = ga.Graph.from_coo(rows, cols, weights)
    result = getattr(ga, f"{m}_spanning_forest")(G)
    rows, cols, _ = result.matrix.to_coo()
    assert {(u, v) for u, v in zip(rows, cols, strict=True) if u < v} == expected


def test_nan():
    G = nx.cycle_graph(4)
    nx.set_edge_attributes(G, 1.0, "weight")
    G[1][2]["weight"] = math.nan
    H = ga.Graph.from_networkx(G, weight="weight")
    with pytest.raises(
        ValueError, match=r"NaN found as an edge weight. Edge \(1, 2.*ignore_nan=True"
    ):
        nx.minimum_spanning_tree(H)
    T = nx.minimum_spanning_tree(H, ignore_nan=True)
    assert set(map(frozenset, T.to_networkx().edges)) == {
        frozenset(edge) for edge in [(0, 1), (2, 3), (3, 0)]
    }


def test_nan_on_a_self_loop():
    G = ga.Graph.from_networkx(
        nx.Graph([(0, 0, {"weight": math.nan}), (0, 1, {"weight": 1.0})]), "weight"
    )
    with pytest.raises(ValueError, match=r"Edge \(0, 0"):
        nx.minimum_spanning_tree(G)
    assert nx.minimum_spanning_tree(G, ignore_nan=True)._A.nvals == 2


def test_errors():
    G = ga.Graph.from_networkx(nx.path_graph(3))
    for func in functions("minimum"):
        with pytest.raises(ValueError, match="not a valid choice"):
            func(G, algorithm="random")
        with pytest.raises(nx.NetworkXNotImplemented):
            func(ga.DiGraph.from_networkx(nx.DiGraph([(0, 1)])))


@pytest.mark.parametrize("n", [0, 1, 3])
def test_no_edges(n):
    G = ga.Graph.from_networkx(nx.empty_graph(n))
    assert list(nx.minimum_spanning_edges(G)) == []
    assert len(nx.minimum_spanning_tree(G)) == n
    assert ga.algorithms.minimum_spanning_forest(G).matrix.nvals == 0


def test_the_forest_as_a_matrix():
    G = ga.Graph.from_networkx(nx.Graph([(0, 1), (1, 2), (2, 0), (3, 4)]))
    F = ga.algorithms.minimum_spanning_forest(G).matrix
    assert F.isequal(F.T.new())
    assert F.nvals == 6


@pytest.mark.parametrize("seed", range(10))
def test_forests_of_groups(seed):
    G = random_graph(seed, distinct=False)
    G.remove_edges_from(list(nx.selfloop_edges(G)))
    H = ga.Graph.from_networkx(G, weight="weight")
    rng = np.random.default_rng(seed)
    groups = rng.random((12, len(G))) < 0.4
    groups[3] = False
    row, col = groups.nonzero()
    B = Matrix.from_coo(row, col, 0, nrows=12, ncols=len(G))
    forests = ga.algorithms.minimum_spanning_forest_per_group(H, B)
    dense = Matrix.from_dense(groups)  # a False for each node that is not a member
    assert ga.algorithms.minimum_spanning_forest_per_group(H, dense).isequal(forests)
    group, node, parent = forests.to_coo()
    assert np.array_equal(forests.to_dense(-1) >= 0, groups)  # an entry for each member
    edges = node != parent
    group, source, target = group[edges], node[edges], parent[edges]
    for i in range(12):
        S = G.subgraph(H.list_to_keys(np.flatnonzero(groups[i])))
        us, vs = (H.list_to_keys(x[group == i]) for x in (source, target))
        T = S.edge_subgraph(list(zip(us, vs, strict=True)))
        assert T.size() == len(us)
        assert T.size() == 0 or nx.is_forest(T)
        expected = nx.minimum_spanning_tree(S)
        assert T.size() == expected.size()
        assert T.size("weight") == expected.size("weight")
        roots = set(np.flatnonzero(forests[i, :].new().to_dense(-1) == np.arange(len(G))).tolist())
        trees = [H.list_to_ids(tree) for tree in nx.connected_components(S)] if len(S) else []
        assert roots == {int(min(ids)) for ids in trees}


def test_a_forest_as_parents():
    G = ga.Graph.from_networkx(nx.Graph([(3, 1), (1, 2), (2, 0), (4, 5)]))
    nodes = G.list_to_ids([0, 1, 2, 3, 4])
    B = Matrix.from_coo(np.repeat([0, 1], [5, 2]), np.r_[nodes, nodes[:2]], True, nrows=3, ncols=6)
    forests = ga.algorithms.minimum_spanning_forest_per_group(G, B)
    assert forests.shape == (3, 6)
    first, second, third = (G.vector_to_dict(forests[i, :].new()) for i in range(3))
    key = {i: node for node, i in G._key_to_id.items()}
    assert {node: key[p] for node, p in first.items()} == {3: 3, 1: 3, 2: 1, 0: 2, 4: 4}
    assert {node: key[p] for node, p in second.items()} == {0: 0, 1: 1}
    assert third == {}


def test_small_and_large_groups_together():
    """Those above 256 nodes are searched one at a time, and the others together."""
    G = nx.gnm_random_graph(700, 2100, seed=1)
    weights = np.random.default_rng(1).permutation(G.size()).tolist()
    nx.set_edge_attributes(G, dict(zip(G.edges, weights, strict=True)), "weight")
    groups = [
        range(5),
        range(300),
        range(0),
        range(100, 700),
        range(7),
        range(0),
        range(690, 700),
    ]
    row = np.repeat(np.arange(len(groups)), list(map(len, groups)))
    B = Matrix.from_coo(row, np.concatenate(groups).astype(int), True, nrows=7, ncols=700)
    H = ga.Graph.from_networkx(G, weight="weight")
    forests = ga.algorithms.minimum_spanning_forest_per_group(H, B)
    group, node, parent = forests.to_coo()
    for i, nodes in enumerate(groups):
        edges = (group == i) & (node != parent)
        ours = {frozenset(edge) for edge in zip(node[edges], parent[edges], strict=True)}
        expected = nx.minimum_spanning_edges(G.subgraph(nodes), data=False)
        assert ours == {frozenset(edge) for edge in expected}
    transposed = B.T.new(int).T  # its entries come one column after the other
    assert ga.algorithms.minimum_spanning_forest_per_group(H, transposed).isequal(forests)


def test_no_groups():
    G = ga.Graph.from_networkx(nx.path_graph(3))
    assert ga.algorithms.minimum_spanning_forest_per_group(G, Matrix(bool, 0, 3)).shape == (0, 3)


def test_a_directed_graph_has_no_spanning_forest():
    G = ga.DiGraph.from_networkx(nx.DiGraph([(1, 0)]))
    with pytest.raises(TypeError, match="undirected"):
        ga.algorithms.minimum_spanning_forest(G)
    with pytest.raises(TypeError, match="undirected"):
        ga.algorithms.maximum_spanning_forest(G)
    with pytest.raises(TypeError, match="undirected"):
        ga.algorithms.minimum_spanning_forest_per_group(G, Matrix(bool, 1, 2))


BY_ALGORITHM = pytest.mark.parametrize("name", ["boruvka", "kruskal", "prim"])


@BY_ALGORITHM
@pytest.mark.parametrize("minimum", [True, False])
@pytest.mark.parametrize("seed", range(20))
def test_each_algorithm_by_name(name, minimum, seed):
    func = getattr(nx.tree.mst, f"{name}_mst_edges")
    G = random_graph(seed, distinct=True)
    expected = as_dict(func(G, minimum, backend="networkx"))
    H = ga.Graph.from_networkx(G, weight="weight")
    assert as_dict(func(H, minimum)) == expected
    assert as_dict(func(G, minimum, backend="graphblas")) == expected
    assert set(map(frozenset, func(H, minimum, data=False))) == expected.keys()


@BY_ALGORITHM
def test_weights_that_some_edges_lack(name):
    """An edge without a weight counts as 1, where the call asks for no data."""
    func = getattr(nx.tree.mst, f"{name}_mst_edges")
    G = nx.Graph([(5, 3, {"weight": 0.5}), (3, 7, {}), (7, 5, {"weight": 2})])
    for _ in range(2):
        with pytest.raises(NotImplementedError):  # an answer would say None for the edge (3, 7)
            nx.edge_boundary(G, [3], data="weight", backend="graphblas")
        result = func(G, True, data=False, backend="graphblas")
        assert {frozenset(edge) for edge in result} == {frozenset((5, 3)), frozenset((3, 7))}


@BY_ALGORITHM
def test_by_name_nan(name):
    func = getattr(nx.tree.mst, f"{name}_mst_edges")
    G = ga.Graph.from_networkx(nx.Graph([(0, 1, {"weight": math.nan})]), weight="weight")
    with pytest.raises(ValueError, match="NaN found"):
        list(func(G, True))
    assert list(func(G, True, ignore_nan=True)) == []


@BY_ALGORITHM
def test_by_name_declines_directed_graphs(name):
    func = getattr(nx.tree.mst, f"{name}_mst_edges")
    G = ga.DiGraph.from_networkx(nx.DiGraph([(0, 1)]))
    with pytest.raises(NotImplementedError):
        list(func(G, True))


def test_kruskal_declines_partition():
    G = ga.Graph.from_networkx(nx.path_graph(3))
    with pytest.raises(NotImplementedError):
        list(nx.tree.mst.kruskal_mst_edges(G, True, partition="p"))


@pytest.mark.parametrize(
    "func",
    [
        nx.minimum_spanning_edges,
        nx.maximum_spanning_edges,
        partial(nx.tree.mst.boruvka_mst_edges, minimum=True),
        partial(nx.tree.mst.kruskal_mst_edges, minimum=True),
        partial(nx.tree.mst.prim_mst_edges, minimum=True),
    ],
)
@pytest.mark.parametrize("data", ["weight", "color", 1])
def test_any_true_data_gives_all_the_data(func, data):
    G = nx.Graph([(0, 1, {"weight": 2, "color": 5}), (1, 2, {})])
    with pytest.raises(NotImplementedError, match="given arguments"):
        func(G, data=data, backend="graphblas")
    G = nx.Graph([(0, 1, {"weight": 2}), (1, 2, {"weight": 3})])
    H = ga.Graph.from_networkx(G, weight="weight")
    assert sorted(func(H, data=data)) == [(0, 1, {"weight": 2}), (1, 2, {"weight": 3})]


@MAXIMUM
def test_complex_weights_have_no_order(m):
    G = nx.Graph()
    G.add_edge(0, 1, weight=1j)
    with pytest.raises(TypeError, match="must be real numbers"):
        getattr(nx, f"{m}_spanning_tree")(G, backend="graphblas")


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
def test_no_count_of_spanning_trees_for_a_weight_that_is_not_finite(cls, bad):
    """Its determinant can be 0, as if the graph was not connected."""
    G = cls()
    G.add_weighted_edges_from([(3, 1, 2.0), (1, 0, 1.0), (0, 3, 4.0), (1, 2, bad)])
    root = {"root": 3} if G.is_directed() else {}
    options = {"weight": "weight", **root}
    H = (ga.DiGraph if root else ga.Graph).from_networkx(G)
    with pytest.raises(ValueError, match="must be finite"):
        ga.number_of_spanning_trees(H, weighted=True, **root)
    with pytest.raises(ValueError, match="must be finite"):
        nx.number_of_spanning_trees(H, **options)
    with pytest.raises(ValueError, match="must be finite"):
        nx.number_of_spanning_trees(G, backend="graphblas", **options)
    assert Dispatcher.should_run("number_of_spanning_trees", (G,), options) is not True
    assert Dispatcher.should_run("number_of_spanning_trees", (G,), root) is True
    expected = nx.number_of_spanning_trees(G, backend="networkx", **root)
    assert ga.number_of_spanning_trees(H, **root) == pytest.approx(expected)
    # Without that edge node 2 is out of reach, and no tree is a tree of all the nodes
    G.remove_edge(1, 2)
    H = type(H).from_networkx(G)
    assert ga.number_of_spanning_trees(H, weighted=True, **root) == 0
    assert Dispatcher.should_run("number_of_spanning_trees", (G,), options) is True


def test_a_nan_of_decimal_goes_to_networkx():
    """It raises where it is compared, and must not do so while we look at the weights."""
    G = nx.Graph()
    G.add_edge(0, 1, weight=Decimal("NaN"))
    Dispatcher.should_run("number_of_spanning_trees", (G,), {"weight": "weight"})
