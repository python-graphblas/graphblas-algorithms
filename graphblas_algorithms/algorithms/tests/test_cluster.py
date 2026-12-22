import graphblas as gb
import networkx as nx
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms import Graph
from graphblas_algorithms.algorithms import cluster


def test_triangles_full():
    # Including self-edges!
    G = gb.Matrix(bool, 5, 5)
    G[:, :] = True
    G2 = gb.select.offdiag(G).new()
    G = Graph(G)
    G2 = Graph(G2)
    result = cluster.triangles(G)
    expected = gb.Vector(int, 5)
    expected[:] = 6
    assert result.isequal(expected)
    result = cluster.triangles(G2)
    assert result.isequal(expected)
    mask = gb.Vector(bool, 5)
    mask[0] = True
    mask[3] = True
    result = cluster.triangles(G, mask=mask.S)
    expected = gb.Vector(int, 5)
    expected[0] = 6
    expected[3] = 6
    assert result.isequal(expected)
    result = cluster.triangles(G2, mask=mask.S)
    assert result.isequal(expected)
    assert cluster.single_triangle(G, 1) == 6
    assert cluster.single_triangle(G, 0) == 6
    assert cluster.single_triangle(G2, 0) == 6
    assert cluster.total_triangles(G2) == 10
    assert cluster.total_triangles(G) == 10
    assert cluster.transitivity(G) == 1.0
    assert cluster.transitivity(G2) == 1.0
    result = cluster.clustering(G)
    expected = gb.Vector(float, 5)
    expected[:] = 1
    assert result.isequal(expected)
    result = cluster.clustering(G2)
    assert result.isequal(expected)
    assert cluster.single_clustering(G, 0) == 1
    assert cluster.single_clustering(G2, 0) == 1
    expected(mask.S, replace=True) << 1
    result = cluster.clustering(G, mask=mask.S)
    assert result.isequal(expected)
    result = cluster.clustering(G2, mask=mask.S)
    assert result.isequal(expected)
    assert cluster.average_clustering(G) == 1
    assert cluster.average_clustering(G2) == 1
    assert cluster.average_clustering(G, mask=mask.S) == 1
    assert cluster.average_clustering(G2, mask=mask.S) == 1


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("weight", [None, "weight"])
def test_one_name_takes_both_kinds_of_graph(directed, weight):
    G = nx.gnp_random_graph(12, 0.35, seed=4, directed=directed)
    for u, v in G.edges:
        G[u][v]["weight"] = 1 + (3 * u + v) % 5
    G.add_edge(0, 0, weight=9)
    H = (ga.DiGraph if directed else ga.Graph).from_networkx(G, weight=weight)
    weighted = weight is not None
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


def test_a_graph_with_no_nodes():
    G = Graph(gb.Matrix(bool, 0, 0))
    assert ga.triangles(G).size == ga.clustering(G).size == 0
    assert ga.total_triangles(G) == ga.transitivity(G) == 0
    assert ga.generalized_degree(G).shape == (0, 0)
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


SINGLE = [
    "single_triangle",
    "single_clustering",
    "single_square_clustering",
    "single_generalized_degree",
]


@pytest.mark.parametrize("name", SINGLE)
def test_one_node_is_given_by_its_label(name):
    H = nx.Graph([(3, 2), (2, 1), (1, 0), (0, 3), (3, 1), (3, 9), (9, 2)])
    G = Graph.from_networkx(H)
    assert list(G) != sorted(G)
    every = getattr(nx, name.removeprefix("single_").replace("triangle", "triangles"))(H)
    for node in H:
        got = getattr(ga, name)(G, node)
        if name == "single_generalized_degree":
            got = got.to_dict()
        assert got == pytest.approx(every[node])
    for graph, missing in [(G, 4), (G, "absent"), (Graph(gb.Matrix(bool, 0, 0)), 0)]:
        with pytest.raises(KeyError, match="is not a node of the graph"):
            getattr(ga, name)(graph, missing)
