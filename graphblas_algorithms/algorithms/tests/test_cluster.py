import graphblas as gb
import networkx as nx
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms import Graph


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
