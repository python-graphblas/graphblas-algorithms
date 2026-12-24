import graphblas as gb
import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms import Graph
from graphblas_algorithms.algorithms import cluster


@pytest.mark.parametrize("has_self_loops", [False, True])
def test_a_complete_graph(has_self_loops):
    A = gb.Matrix.from_scalar(True, 5, 5)
    G = Graph(A if has_self_loops else gb.select.offdiag(A).new())
    mask = gb.Vector.from_coo([0, 3], True, size=5)
    assert ga.triangles(G).isequal(gb.Vector.from_scalar(6, 5))
    assert ga.triangles(G, mask=mask.S).isequal(gb.Vector.from_coo([0, 3], 6, size=5))
    assert ga.clustering(G, mask=mask.S).isequal(gb.Vector.from_coo([0, 3], 1.0, size=5))
    assert ga.single_triangle(G, 1) == 6
    assert ga.total_triangles(G) == 10
    assert ga.single_clustering(G, 0) == ga.average_clustering(G) == ga.transitivity(G) == 1
    counts = gb.Matrix.from_coo(range(5), [3] * 5, 4, ncols=4)
    assert ga.generalized_degree(G).isequal(counts)


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("weight", [None, "weight"])
def test_one_name_takes_both_kinds_of_graph(directed, weight):
    G = nx.gnp_random_graph(12, 0.35, seed=4, directed=directed)
    for u, v in G.edges:
        G[u][v]["weight"] = 1 + (3 * u + v) % 5
    G.add_edge(0, 0, weight=9)
    H = (ga.DiGraph if directed else ga.Graph).from_networkx(G)
    weighted = weight is not None  # else the weights that `H` has are not read
    expected = nx.clustering(G, weight=weight)
    mask = gb.Vector.from_coo([1, 2, 5], True, size=12)

    values = ga.clustering(H, weighted=weighted)
    assert values.to_dense(0.0).tolist() == pytest.approx(list(expected.values()))
    values = ga.clustering(H, weighted=weighted, mask=mask.S)
    assert set(values.to_coo(values=False)[0]) <= {1, 2, 5}
    assert values.get(2, 0.0) == pytest.approx(expected[2])
    for node in G:
        got = ga.single_clustering(H, node, weighted=weighted)
        assert got == pytest.approx(expected[node])
    assert ga.average_clustering(H, weighted=weighted) == pytest.approx(
        nx.average_clustering(G, weight=weight)
    )
    assert ga.average_clustering(H, weighted=weighted, mask=mask.S) == pytest.approx(
        nx.average_clustering(G, [1, 2, 5], weight=weight)
    )
    assert ga.transitivity(H) == pytest.approx(nx.transitivity(G))


def _with_a_hub(directed):
    """A graph of 4,000 nodes with self-loops, negative weights, and edges to node 0 from many."""
    rng = np.random.default_rng(0)
    u, v = rng.integers(0, 4000, (2, 24_000))
    u[:400], v[:50] = 0, u[:50]
    v[400:1200] = rng.integers(0, 60, 800)
    v[1200:1600] = u[1200:1600]
    # Neighbors of node 0 in a row, each with an edge to the next
    u[1600:1800], v[1600:1800] = 0, np.arange(200)
    u[1800:2000], v[1800:2000] = np.arange(200), np.arange(1, 201)
    weights = rng.choice([-1, 0.5, 2, 3.5], 24_000)
    cls = ga.DiGraph if directed else ga.Graph
    return cls.from_coo(u, v, weights, n=4000, dup_op=gb.binary.first)


@pytest.mark.parametrize("weight", [None, "weight"])
@pytest.mark.parametrize("directed", [False, True])
def test_a_few_nodes_are_looked_at_by_themselves(directed, weight):
    G = _with_a_hub(directed)
    H = G.to_networkx()
    v = gb.Vector.from_coo([0, 3, 7, 3999], [True, True, False, True], size=4000)
    others = gb.Vector.from_coo(np.arange(4, 4000), True, size=4000)
    for mask, nodes in [
        (v.S, [0, 3, 7, 3999]),
        (v.V, [0, 3, 3999]),
        (v, [0, 3, 3999]),
        ((gb.Vector.from_coo(np.arange(4000), np.arange(4000)) < 3).new().V, [0, 1, 2]),
        (~others.S, [0, 1, 2, 3]),
    ]:
        assert set(cluster._few(G, mask).to_coo(values=False)[0]) == set(nodes)
        expected = nx.clustering(H, nodes, weight=weight, backend="networkx")
        got = ga.clustering(G, weighted=weight is not None, mask=mask)
        assert got.dtype == "FP64"
        assert got.to_dict() == pytest.approx({i: x for i, x in expected.items() if x != 0})
        if not directed:
            triangles = ga.triangles(G, weighted=weight is not None, mask=mask)
            every = ga.triangles(G, weighted=weight is not None)
            assert triangles.isclose(every.dup(mask=gb.Vector.from_coo(nodes, 1, size=4000).S))
    for node in [0, 3]:
        got = ga.single_clustering(G, node, weighted=weight is not None)
        assert got == pytest.approx(expected[node])


@pytest.mark.parametrize("dtype", ["FP32", "UINT64", "FC64", "S2"])
@pytest.mark.parametrize("directed", [False, True])
def test_a_few_nodes_with_weights_of_any_type(directed, dtype):
    G = _with_a_hub(directed)
    rows, cols, _ = G.matrix.to_coo(values=False)
    values = np.full(rows.size, "ab") if dtype == "S2" else rows % 5 + cols % 5 + 1
    options = {} if dtype == "S2" else {"dtype": dtype}
    H = type(G)(gb.Matrix.from_coo(rows, cols, values, nrows=4000, ncols=4000, **options))
    mask = gb.Vector.from_coo([0, 3], True, size=4000).S
    assert cluster._few(H, mask).nvals == 2
    assert ga.clustering(H, mask=mask).isequal(ga.clustering(G, mask=mask), check_dtype=True)
    func = ga.clustering if directed else ga.triangles
    if dtype == "FC64":
        with pytest.raises(TypeError, match="must be real numbers"):
            func(H, weighted=True, mask=mask)
    elif dtype != "S2":
        few, every = (func(H, weighted=True, mask=m) for m in [mask, None])
        assert few.isclose(every.dup(mask=mask), rel_tol=1e-5, check_dtype=True)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("kind", ["many edges at few nodes", "even", "dense", "complete"])
def test_against_a_dense_array(kind, directed, weighted):
    rng = np.random.default_rng(1)
    if kind == "many edges at few nodes":
        n = 2000
        W = np.zeros((n, n))
        W[tuple(rng.permutation(n)[(n * rng.random((2, 60_000)) ** 5).astype(int)])] = 1
    else:
        n = 150
        W = (rng.random((n, n)) < {"even": 0.02, "dense": 0.5, "complete": 1}[kind]).astype(float)
    W *= rng.integers(1, 9, (n, n))
    np.fill_diagonal(W, 0)
    if not directed:
        W = np.maximum(W, W.T)
    G = (ga.DiGraph if directed else ga.Graph)(gb.Matrix.from_dense(W, missing_value=0))
    if not directed:
        assert (G.get_property("by_degree") is None) == (kind != "many edges at few nodes")

    A = np.cbrt(W / W.max()) if weighted else (W != 0).astype(float)
    S = A + A.T if directed else A
    tri = ((S @ S) * S).sum(axis=1) / 2
    ends = (W != 0).sum(axis=1)
    if directed:
        ends = ends + (W != 0).sum(axis=0)
        pairs = ends * (ends - 1) - 2 * ((W != 0) & (W.T != 0)).sum(axis=1)
    else:
        pairs = ends * (ends - 1) / 2
    expected = np.divide(tri, pairs, out=np.zeros(n), where=pairs != 0)
    odd = np.arange(n) % 2 == 1
    mask = gb.Vector.from_dense(odd).V
    assert ga.clustering(G, weighted=weighted).to_dense(0) == pytest.approx(expected)
    got = ga.clustering(G, weighted=weighted, mask=mask)
    assert got.to_dense(0) == pytest.approx(expected * odd)
    if not directed:
        got = ga.triangles(G, weighted=weighted)
        assert got.dtype == (float if weighted else int)
        assert got.to_dense(0) == pytest.approx(tri)
        got = ga.triangles(G, weighted=weighted, mask=mask)
        assert got.to_dense(0) == pytest.approx(tri * odd)
        if not weighted:
            assert ga.total_triangles(G) == tri.sum() / 3


def test_nodes_with_more_edges_than_16_bits_can_count():
    n = 70_000
    hubs = np.repeat([n, n + 1, n + 2], n)
    G = Graph.from_coo(
        np.r_[hubs, n, n, n + 1], np.r_[np.tile(np.arange(n), 3), n + 1, n + 2, n + 2]
    )
    assert G.get_property("by_degree") is not None
    assert ga.triangles(G).to_dense().tolist() == [3] * n + [2 * n + 1] * 3
    assert ga.total_triangles(G) == 3 * n + 1


@pytest.mark.parametrize("bitmap", [True, False])
@pytest.mark.parametrize("dtype", ["FP32", "UINT64", "FC64", "S2"])
def test_a_dense_graph_with_weights_of_any_type(dtype, bitmap, monkeypatch):
    if not bitmap:
        monkeypatch.setattr(cluster, "_MOST_BYTES", 0)
    n = 120
    A = gb.Matrix(dtype, n, n)
    A << gb.Matrix.from_coo(range(n), range(n), np.ones(n, "S2" if dtype == "S2" else int))
    A(~A.S) << A.get(0, 0)
    G = Graph(A)
    assert ga.total_triangles(G) == n * (n - 1) * (n - 2) // 6
    assert ga.triangles(G).isequal(gb.Vector.from_scalar((n - 1) * (n - 2) // 2, n))
    assert ga.clustering(G).isequal(gb.Vector.from_scalar(1.0, n))


@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
def test_all_nodes_are_looked_at_if_a_few_have_many_edges(cls):
    hub = cls.from_coo(np.zeros(30_000, int), np.arange(1, 30_001))
    leaves = gb.Vector.from_coo(np.arange(1, 2500), True, size=30_001)
    assert cluster._few(hub, leaves.S).nvals == 2499
    assert cluster._few(hub, ~leaves.S) is None
    assert cluster._few(hub, gb.Vector.from_coo([0], True, size=30_001).S) is None
    small = cls.from_coo(np.arange(99), np.arange(1, 100))
    assert cluster._few(small, gb.Vector.from_coo([0], True, size=100).S) is None


@pytest.mark.parametrize("func", [ga.triangles, ga.clustering, ga.generalized_degree])
def test_what_is_no_mask_is_refused(func):
    G = _with_a_hub(directed=False)
    v = gb.Vector.from_coo([1, 2], [True, False], size=4000)
    assert func(G, mask=v).isequal(func(G, mask=v.V))
    with pytest.raises(TypeError, match="Invalid mask"):
        func(G, mask=[1, 2])
    with pytest.raises(TypeError, match="Mask must be boolean"):
        func(G, mask=v.dup(int))


def test_a_graph_with_no_nodes():
    G = Graph(gb.Matrix(bool, 0, 0))
    assert ga.triangles(G).size == ga.clustering(G).size == 0
    assert ga.total_triangles(G) == ga.transitivity(G) == 0
    assert ga.generalized_degree(G).shape == (0, 0)
    assert ga.triangles(Graph(gb.Matrix("UINT8", 3, 3)), weighted=True).dtype == "FP64"
    with pytest.raises(ZeroDivisionError):
        ga.average_clustering(G)


def test_average_clustering_of_the_nodes_any_mask_lets_through():
    G = nx.lollipop_graph(4, 5)
    H = ga.Graph.from_networkx(G)
    v = gb.Vector.from_coo([0, 3, 4], [True, True, False], size=9)
    for mask, nodes in [
        (v.S, [0, 3, 4]),
        (~v.S, [1, 2, 5, 6, 7, 8]),
        (v.V, [0, 3]),
        (~v.V, [1, 2, 4, 5, 6, 7, 8]),
    ]:
        assert ga.average_clustering(H, mask=mask) == pytest.approx(nx.average_clustering(G, nodes))


def _entries(M):
    return {(i, j): x for i, j, x in zip(*(a.tolist() for a in M.to_coo()), strict=True)}


@pytest.mark.parametrize(
    ("kind", "nodes"),
    [("S", [0, 3, 5]), ("~S", [1, 2, 4, 6]), ("V", [0, 3]), ("~V", [1, 2, 4, 5, 6])],
)
def test_generalized_degree_answers_for_the_nodes_of_a_mask(kind, nodes):
    H = ga.Graph.from_coo(*zip(*nx.lollipop_graph(4, 3).edges, strict=True))
    v = gb.Vector.from_coo([0, 3, 5], [True, True, False], size=len(H))
    mask = {"S": v.S, "~S": ~v.S, "V": v.V, "~V": ~v.V}[kind]
    every = _entries(ga.generalized_degree(H))
    expected = {(i, j): x for (i, j), x in every.items() if i in nodes}
    assert _entries(ga.generalized_degree(H, mask=mask)) == expected


@pytest.mark.parametrize(
    "name", ["triangles", "clustering", "square_clustering", "generalized_degree"]
)
def test_one_node_is_given_by_its_label(name):
    single = getattr(ga, f"single_{name}".replace("triangles", "triangle"))
    H = nx.Graph([(3, 2), (2, 1), (1, 0), (0, 3), (3, 1), (3, 9), (9, 2)])
    G = Graph.from_networkx(H)
    assert list(G) != sorted(G)
    for node, expected in getattr(nx, name)(H).items():
        got = single(G, node)
        assert (got.to_dict() if name == "generalized_degree" else got) == pytest.approx(expected)
    for graph, missing in [(G, 4), (G, "absent"), (Graph(gb.Matrix(bool, 0, 0)), 0)]:
        with pytest.raises(KeyError, match="is not a node of the graph"):
            single(graph, missing)
