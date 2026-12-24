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
    "algebraic_connectivity": {},
    "approximate_personalized_pagerank": {"seeds": [0]},
    "average_degree_connectivity": {},
    "average_neighbor_degree": {},
    "bethe_hessian_matrix": {},
    "bethe_hessian_spectrum": {},
    "classify_nodes": {"labels": Vector.from_coo([0, 3], [0, 1], size=6)},
    "conductance": {"S": GROUP},
    "constraint": {},
    "directed_laplacian_matrix": {},
    "directed_modularity_matrix": {},
    "effective_size": {},
    "fast_random_projection": {},
    "flow_hierarchy": {},
    "global_minimum_cut": {},
    "google_matrix": {},
    "kemeny_constant": {},
    "label_propagation": {},
    "local_cluster": {"seeds": [0], "size": 3},
    "local_constraint": {"u": 2, "v": 1},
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
    "spectral_ordering": {},
    "trophic_differences": {},
    "trophic_incoherence_parameter": {},
    "trophic_levels": {},
}
ONLY_DIRECTED = {
    "directed_laplacian_matrix",
    "flow_hierarchy",
    "trophic_differences",
    "trophic_incoherence_parameter",
    "trophic_levels",
}
ONLY_UNDIRECTED = {
    "algebraic_connectivity",
    "bethe_hessian_matrix",
    "bethe_hessian_spectrum",
    "classify_nodes",
    "global_minimum_cut",
    "kemeny_constant",
    "local_cluster",
    "overlapping_modularity",
}


def _signed(directed=False):
    """Two triangles with an edge between them, which has the one negative weight."""
    u, v = [0, 0, 1, 3, 3, 4, 2], [1, 2, 2, 4, 5, 5, 3]
    cls = ga.DiGraph if directed else ga.Graph
    return cls.from_coo(u, v, [0.9, 0.8, 0.7, 0.9, 0.6, 0.8, -0.3])


def _default(name):
    return inspect.signature(getattr(ga, name)).parameters["weighted"].default


def _call(name, G):
    options = {} if _default(name) else {"weighted": True}
    return getattr(ga, name)(G, **REFUSE[name], **options)


@pytest.mark.parametrize("name", REFUSE)
def test_shares_of_negative_weights_are_refused(name):
    G = _signed(directed=name in ONLY_DIRECTED)
    graphs = [G] if name in ONLY_UNDIRECTED else [G, _signed(directed=True), G.matrix, G.matrix.T]
    for graph in graphs:
        with pytest.raises(ValueError, match="weights must not be negative here") as info:
            _call(name, graph)
    # What the message says to do
    assert "`G.with_matrix(abs(G.matrix))`" in str(info.value)
    _call(name, G.with_matrix(abs(G.matrix)))
    _call(name, G.with_matrix(G.matrix.select(">", 0)))
    getattr(ga, name)(G, **REFUSE[name], weighted=False)


def test_the_functions_that_refuse_only_here():
    """Each has a form without the check for NetworkX's function, and is in the list above."""
    checked = {name for name, func in vars(ga).items() if hasattr(func, "unchecked")}
    assert len(checked) > 15
    assert checked <= REFUSE.keys()


NETWORKX = {
    "average_degree_connectivity": lambda G: nx.average_degree_connectivity(G, weight="weight"),
    "average_neighbor_degree": lambda G: nx.average_neighbor_degree(G, weight="weight"),
    "bethe_hessian_matrix": lambda G: nx.bethe_hessian_matrix(G).toarray(),
    "bethe_hessian_spectrum": nx.bethe_hessian_spectrum,
    "conductance": lambda G: nx.conductance(G, [0, 1, 2], weight="weight"),
    # Without `nodes`, NetworkX has other formulas, which differ for negative weights
    "constraint": lambda G: nx.constraint(G, nodes=list(G), weight="weight"),
    "directed_laplacian_matrix": nx.directed_laplacian_matrix,
    "directed_modularity_matrix": nx.directed_modularity_matrix,
    "effective_size": lambda G: nx.effective_size(G, nodes=list(G), weight="weight"),
    "flow_hierarchy": lambda G: nx.flow_hierarchy(G, weight="weight"),
    "google_matrix": nx.google_matrix,
    "local_constraint": lambda G: nx.local_constraint(G, 2, 1, weight="weight"),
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
    H = _signed(directed=name.startswith("directed_") or name == "flow_hierarchy")
    expected, got = NETWORKX[name](H.to_networkx()), NETWORKX[name](H)
    if isinstance(expected, dict):
        assert got == pytest.approx(expected, abs=1e-5)
    else:
        np.testing.assert_allclose(got, expected, atol=1e-10)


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
