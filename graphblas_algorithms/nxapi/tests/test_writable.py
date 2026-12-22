"""A SciPy, NumPy or pandas result can be written to, as NetworkX's can, and is the caller's own."""

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga

EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (2, 2)]
DIRECTED = {"directed_modularity_matrix", "tournament_matrix"}
UNDIRECTED = {"modularity_matrix", "bethe_hessian_matrix"}
CALLS = {
    "adjacency_matrix": {},
    "to_scipy_sparse_array": {},
    "laplacian_matrix": {},
    "normalized_laplacian_matrix": {},
    "bethe_hessian_matrix": {},
    "incidence_matrix": {},
    "modularity_matrix": {},
    "directed_modularity_matrix": {},
    "tournament_matrix": {},
    "google_matrix": {},
    "floyd_warshall_numpy": {},
    "to_numpy_array": {},
    "to_pandas_adjacency": {},
    "to_pandas_edgelist": {},
    "biadjacency_matrix": {"row_order": [0, 1]},
}
FORMATS = ["csr", "csc", "coo", "bsr", "dia"]


def arrays(result):
    if isinstance(result, np.ndarray):
        return [result]
    names = ["data", "indices", "indptr", "row", "col", "offsets"]
    return [getattr(result, name) for name in names if hasattr(result, name)]


def find(name):
    for module in [nx, nx.bipartite, nx.tournament]:
        if hasattr(module, name):
            return getattr(module, name)
    raise AttributeError(name)


def make(cls, weights):
    tails, heads = zip(*EDGES, strict=True)
    if weights == "none":
        return cls.from_networkx(nx.DiGraph(EDGES) if cls is ga.DiGraph else nx.Graph(EDGES))
    return cls.from_coo(tails, heads, 7.5 if weights == "equal" else range(1, len(EDGES) + 1))


# Equal values are kept by GraphBLAS as one value for all
@pytest.mark.parametrize("weights", ["none", "equal", "varied"])
@pytest.mark.parametrize("name", CALLS)
def test_result_can_be_written_to(name, weights):
    func = find(name)
    G = make(ga.Graph if name in UNDIRECTED else ga.DiGraph, weights)
    before = G._A.dup()
    kwargs = CALLS[name]
    takes_format = name in {"adjacency_matrix", "to_scipy_sparse_array", "biadjacency_matrix"}
    for form in FORMATS if takes_format and name != "adjacency_matrix" else [None]:
        result = func(G, **kwargs, **({} if form is None else {"format": form}))
        if name.startswith("to_pandas"):
            result.iloc[:, -1] = 0
        else:
            found = arrays(result)
            assert found
            for array in found:
                array[...] = 0
    assert before.isequal(G._A, check_dtype=True)
