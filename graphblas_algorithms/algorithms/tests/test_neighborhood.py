import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix
from graphblas.io import from_scipy_sparse

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms import neighborhood

METHODS = neighborhood._METHODS


@pytest.fixture(params=[2**22, 30], ids=["one chunk", "many chunks"], autouse=True)
def chunks(request, monkeypatch):
    monkeypatch.setattr(neighborhood, "_PAIRS_PER_CHUNK", request.param)


def _ratings(seed):
    """12 users by 20 items, with an item nobody rated, one only user 0 did, and an idle user."""
    rng = np.random.default_rng(seed)
    dense = rng.integers(1, 6, (12, 20)) * (rng.random((12, 20)) < 0.25)
    dense[:, 3] = dense[:, 4] = dense[7] = 0
    dense[0, 4] = 5
    rows, cols = np.nonzero(dense)
    return dense, Matrix.from_coo(rows, cols, dense[rows, cols], nrows=12, ncols=20)


def _expected(dense, method):
    has = dense != 0
    shared = has.astype(int) @ has.T
    sizes = has.sum(axis=1)
    d = has.sum(axis=0)
    with np.errstate(all="ignore"):
        if method == "cosine":
            norms = np.linalg.norm(dense, axis=1)
            rv = (dense @ dense.T) / np.outer(norms, norms)
        elif method == "jaccard":
            rv = shared / (sizes[:, None] + sizes - shared)
        elif method == "overlap":
            rv = shared / np.minimum(sizes[:, None], sizes)
        elif method == "shared":
            rv = shared
        else:
            share = {
                "adamic_adar": 1 / np.log(d),
                "resource_allocation": 1 / d,
                "collaboration": 1 / (d - 1),
            }[method]
            rv = np.array([[share[a & b].sum() for b in has] for a in has])
    rv = np.where(shared > 0, rv, 0)
    np.fill_diagonal(rv, 0)
    return rv


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("seed", range(3))
def test_rows_of_a_matrix(method, seed):
    dense, B = _ratings(seed)
    before = B.dup()
    S = ga.node_similarity(B, method)
    assert S.shape == (12, 12)
    assert S.dtype == (int if method == "shared" else float)
    assert S.to_dense(0) == pytest.approx(_expected(dense, method))
    assert S.nvals == np.count_nonzero(_expected(dense, "shared"))
    assert B.isequal(before)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("k", [1, 3, 100])
def test_top_k(method, k):
    dense, B = _ratings(0)
    everything = ga.node_similarity(B, method).to_dense(0)
    S = ga.node_similarity(B, method, top_k=k)
    for i, row in enumerate(everything):
        best = [j for j in np.lexsort((np.arange(12), -row)) if row[j]][:k]
        kept = {j: row[j] for j in best}
        assert dict(zip(*S[i, :].new().to_coo(), strict=True)) == kept


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("top_k", [None, 2])
def test_some_nodes_get_the_rows_they_have_among_all(method, top_k):
    _, B = _ratings(1)
    everything = ga.node_similarity(B, method, top_k=top_k)
    for rows in [[5], [3, 0, 7, 3], range(12), []]:
        S = ga.node_similarity(B, method, top_k=top_k, nodes=rows)
        assert S.shape == (len(rows), 12)
        assert S.dtype == everything.dtype
        for i, row in enumerate(rows):
            assert S[i, :].new().isclose(everything[row, :].new(), check_dtype=True)


def test_some_nodes_by_name():
    H = nx.relabel_nodes(nx.karate_club_graph(), "n{}".format)
    G = ga.Graph.from_networkx(H, weight="weight")
    S = ga.node_similarity(G, nodes=["n9", "n0"])
    scores = nx.jaccard_coefficient(H, [("n9", v) for v in H if v != "n9"], backend="networkx")
    expected = {v: score for _, v, score in scores if score}
    assert G.vector_to_nodemap(S[0, :].new()) == pytest.approx(expected)
    for unknown in ["n34", 0]:
        with pytest.raises(KeyError):
            ga.node_similarity(G, nodes=["n0", unknown])
    for row in [34, -1, "n0"]:
        with pytest.raises(KeyError):
            ga.node_similarity(G.matrix, nodes=[row])


@pytest.mark.parametrize("method", METHODS)
def test_the_columns_of_a_matrix(method):
    dense, B = _ratings(0)
    assert ga.node_similarity(B.T, method).to_dense(0) == pytest.approx(_expected(dense.T, method))


@pytest.mark.parametrize(
    ("method", "score"),
    [
        ("jaccard", nx.jaccard_coefficient),
        ("adamic_adar", nx.adamic_adar_index),
        ("resource_allocation", nx.resource_allocation_index),
    ],
)
def test_nodes_of_a_graph_as_networkx_scores_them(method, score):
    H = nx.karate_club_graph()
    S = ga.node_similarity(ga.Graph.from_networkx(H), method)
    pairs = [(u, v) for u in H for v in H if u < v]
    assert [S.get(u, v, 0) for u, v in pairs] == pytest.approx([p for _, _, p in score(H, pairs)])


@pytest.mark.parametrize(
    ("method", "project"),
    [
        ("shared", nx.bipartite.weighted_projected_graph),
        ("collaboration", nx.bipartite.collaboration_weighted_projected_graph),
    ],
)
def test_the_projection_of_a_bipartite_graph(method, project):
    H = nx.davis_southern_women_graph()
    women = H.graph["top"]
    B = from_scipy_sparse(nx.bipartite.biadjacency_matrix(H, women))
    P = ga.Graph(ga.node_similarity(B, method), id_to_key=women).to_networkx()
    weights = [
        {frozenset(edge): weight for *edge, weight in graph.edges.data("weight")}
        for graph in (P, project(H, women))
    ]
    assert weights[0] == pytest.approx(weights[1])


def test_the_weights_of_an_unweighted_graph_are_not_read():
    rows, cols = [0, 0, 1, 1], [1, 2, 2, 3]
    plain = ga.DiGraph.from_coo(rows, cols, n=4)
    valued = Matrix.from_coo(rows, cols, [1.0, 2.0, 3.0, 4.0], nrows=4, ncols=4)
    cosine = ga.node_similarity(plain, "cosine")
    assert cosine[0, 1].new().isclose(0.5)
    assert ga.node_similarity(ga.DiGraph(valued, weight=None), "cosine").isclose(cosine)
    assert not ga.node_similarity(ga.DiGraph(valued), "cosine").isclose(cosine)


@pytest.mark.parametrize("dtype", [bool, "INT8", "UINT64", "FP32"])
def test_cosine_of_any_type(dtype):
    dense, _ = _ratings(0)
    has = (dense != 0).astype(int)
    rows, cols = np.nonzero(dense)
    B = Matrix.from_coo(rows, cols, 1, dtype, nrows=12, ncols=20)
    S = ga.node_similarity(B, "cosine")
    assert S.dtype == float
    assert S.to_dense(0) == pytest.approx(_expected(has, "cosine"))


def test_bools_only_say_which_entries_exist():
    A = Matrix.from_coo([0, 0, 1, 1], [1, 2, 2, 3], [True, False, False, True], nrows=4, ncols=4)
    for G in [A, ga.DiGraph(A)]:
        assert ga.node_similarity(G, "cosine")[0, 1].new().isclose(0.5)


def test_rows_with_nothing_to_compare():
    B = Matrix.from_coo([0, 1], [0, 0], [0.0, 1.0], nrows=3, ncols=2)
    assert ga.node_similarity(B, "cosine").nvals == 0  # row 0 has no direction
    assert ga.node_similarity(Matrix(float, 3, 2), top_k=1).shape == (3, 3)
    assert ga.node_similarity(Matrix(float, 0, 2)).shape == (0, 0)


def test_bad_arguments():
    with pytest.raises(ValueError, match="method must be one of jaccard, overlap"):
        ga.node_similarity(Matrix(float, 2, 2), "simrank")
    for top_k in [0, -1]:
        with pytest.raises(ValueError, match="top_k must be at least 1"):
            ga.node_similarity(Matrix(float, 2, 2), top_k=top_k)
    with pytest.raises(TypeError):
        ga.node_similarity(Matrix(float, 2, 2), top_k=1.5)


def test_complex_weights_have_no_cosine():
    A = Matrix.from_coo([0, 1], [1, 1], 1j, nrows=2, ncols=2)
    with pytest.raises(TypeError, match="not complex"):
        ga.node_similarity(A, "cosine")
    assert ga.node_similarity(A).nvals == 2


def test_project():
    """Only the nodes given are in it, in their order."""
    G = ga.Graph.from_networkx(nx.path_graph(7))
    P = ga.project(G, [4, 0, 2, 4])
    assert list(P) == [4, 0, 2]
    assert not P.is_directed()
    assert set(map(frozenset, P.edges)) == {frozenset({0, 2}), frozenset({2, 4})}
    assert not any(data for *_, data in P.edges(data=True))
    assert list(ga.project(G, [])) == []
    one_way = ga.project(G.get_property("U+"), [4, 0, 2], "jaccard")
    assert set(one_way.edges(data="weight")) == {(0, 2, 1.0), (2, 4, 1.0)}
    with pytest.raises(ValueError, match="method must be"):
        ga.project(G, [0], "cosine")
