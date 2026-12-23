"""Negative weights, such as correlations have: refused where a weight is a share or a chance."""

import inspect

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, Vector

import graphblas_algorithms as ga

LABELS = Vector.from_dense([0, 0, 0, 1, 1, 1])
GROUP = (LABELS == 0).new()
REFUSE = {
    "approximate_personalized_pagerank": {"seeds": [0]},
    "average_degree_connectivity": {},
    "average_neighbor_degree": {},
    "bethe_hessian_matrix": {},
    "bethe_hessian_spectrum": {},
    "classify_nodes": {"labels": Vector.from_coo([0, 3], [0, 1], size=6)},
    "conductance": {"S": GROUP},
    "constraint": {},
    "directed_modularity_matrix": {},
    "effective_size": {},
    "fast_random_projection": {},
    "flow_hierarchy": {},
    "google_matrix": {},
    "label_propagation": {},
    "local_cluster": {"seeds": [0], "size": 3},
    "modularity": {"S": LABELS},
    "modularity_matrix": {},
    "modularity_spectrum": {},
    "normalized_cut_size": {"S": GROUP},
    "normalized_laplacian_matrix": {},
    "normalized_laplacian_spectrum": {},
    "overlapping_modularity": {"S": LABELS},
    "pagerank": {},
    "personalized_pagerank": {"seeds": [0]},
    "simrank_similarity": {},
}
ONLY_UNDIRECTED = {
    "bethe_hessian_matrix",
    "bethe_hessian_spectrum",
    "classify_nodes",
    "local_cluster",
    "overlapping_modularity",
}


def _signed(directed=False):
    """Two triangles with an edge between them, which has the one negative weight."""
    u, v = [0, 0, 1, 3, 3, 4, 2], [1, 2, 2, 4, 5, 5, 3]
    cls = ga.DiGraph if directed else ga.Graph
    return cls.from_coo(u, v, [0.9, 0.8, 0.7, 0.9, 0.6, 0.8, -0.3])


def _default(name):
    """Whether the function reads weights if it is not told, or None if it always does."""
    option = inspect.signature(getattr(ga, name)).parameters.get("weighted")
    return None if option is None else option.default


def _call(name, G):
    options = {"weighted": True} if _default(name) is False else {}
    return getattr(ga, name)(G, **REFUSE[name], **options)


@pytest.mark.parametrize("name", REFUSE)
def test_shares_of_negative_weights_are_refused(name):
    G = _signed()
    graphs = [G] if name in ONLY_UNDIRECTED else [G, _signed(directed=True), G.matrix, G.matrix.T]
    for graph in graphs:
        with pytest.raises(ValueError, match="weights must not be negative here") as info:
            _call(name, graph)
    # What the message says to do
    assert "`G.with_matrix(abs(G.matrix))`" in str(info.value)
    _call(name, G.with_matrix(abs(G.matrix)))
    _call(name, G.with_matrix(G.matrix.select(">", 0)))
    if _default(name) is not None:
        getattr(ga, name)(G, **REFUSE[name], weighted=False)
    if _default(name) is False:
        getattr(ga, name)(G, **REFUSE[name])


def test_the_functions_that_refuse_only_here():
    """Each has a form without the check for NetworkX's function, and is in the list above."""
    checked = {name for name, func in vars(ga).items() if hasattr(func, "unchecked")}
    assert len(checked) > 15
    assert checked <= REFUSE.keys()


def test_a_negative_self_loop_is_no_vote():
    G = _signed().with_matrix(abs(_signed().matrix))
    A = G.matrix.dup()
    A[0, 0] = -1
    G = G.with_matrix(A)
    assert ga.label_propagation(G, weighted=True, seed=0).nvals == 6
    with pytest.raises(ValueError, match="must not be negative"):
        ga.label_propagation(G, weighted=True, self_loops=True, seed=0)


NETWORKX = {
    "average_degree_connectivity": lambda G: nx.average_degree_connectivity(G, weight="weight"),
    "average_neighbor_degree": lambda G: nx.average_neighbor_degree(G, weight="weight"),
    "bethe_hessian_matrix": lambda G: nx.bethe_hessian_matrix(G).toarray(),
    "bethe_hessian_spectrum": nx.bethe_hessian_spectrum,
    "conductance": lambda G: nx.conductance(G, [0, 1, 2], weight="weight"),
    "directed_modularity_matrix": nx.directed_modularity_matrix,
    "flow_hierarchy": lambda G: nx.flow_hierarchy(G, weight="weight"),
    "google_matrix": nx.google_matrix,
    "modularity": lambda G: nx.community.modularity(G, [{0, 1, 2}, {3, 4, 5}]),
    "modularity_matrix": nx.modularity_matrix,
    "normalized_cut_size": lambda G: nx.normalized_cut_size(G, [0, 1, 2], weight="weight"),
    "normalized_laplacian_matrix": lambda G: nx.normalized_laplacian_matrix(G).toarray(),
    "normalized_laplacian_spectrum": nx.normalized_laplacian_spectrum,
    "pagerank": lambda G: nx.pagerank(G, alpha=0.5),
    "simrank_similarity": lambda G: nx.simrank_similarity(G, 0, None, 0.3),
}


@pytest.mark.parametrize("name", NETWORKX)
def test_functions_of_networkx_answer_as_networkx_does(name):
    H = _signed(directed=name in {"directed_modularity_matrix", "flow_hierarchy"})
    expected, got = NETWORKX[name](H.to_networkx()), NETWORKX[name](H)
    if isinstance(expected, dict):
        assert got == pytest.approx(expected, abs=1e-5)
    else:
        np.testing.assert_allclose(got, expected, atol=1e-10)


@pytest.mark.parametrize("func", [nx.constraint, nx.effective_size])
def test_networkx_gets_a_number_that_may_be_another(func):
    """NetworkX's own formulas for `constraint`, with and without `nodes`, differ for these."""
    assert np.isfinite(list(func(_signed(), weight="weight").values())).all()


def test_signs_that_have_a_meaning():
    G = _signed()
    assert ga.eigenvector_centrality(G).nvals == 6
    assert ga.katz_centrality(G).nvals == 6
    assert ga.laplacian_matrix(G)[2, 3].new() == 0.3
    triangle = ga.Graph.from_coo([0, 0, 1], [1, 2, 2], [1.0, 1.0, -0.5])
    assert ga.clustering(triangle, weighted=True).to_dense() == pytest.approx(
        [-(0.5 ** (1 / 3))] * 3
    )
    assert ga.triangles(triangle, weighted=True).to_dense() == pytest.approx(
        [-(0.5 ** (1 / 3))] * 3
    )


def test_complex_weights_have_no_sign():
    G = ga.Graph(Matrix.from_coo([0, 1], [1, 0], [1j, 1j]))
    assert ga.modularity_matrix(G).dtype == "FC64"
    for func in [ga.pagerank, ga.fast_random_projection, ga.constraint]:
        with pytest.raises(TypeError, match="must be real numbers, not complex"):
            func(G)
