"""A SciPy, NumPy or pandas result is the caller's to write to, as NetworkX's is."""

from functools import partial

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga

EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (2, 2)]
# GraphBLAS keeps equal values as one, in the graph or in the result.
GRAPHS = {
    "no weights": (EDGES,),
    "equal weights": (EDGES, 7.5),
    "other weights": (EDGES, range(1, 7)),
    "equal results": ([(0, 0)],),
}
CALLS = {
    ga.Graph: [nx.bethe_hessian_matrix, nx.modularity_matrix],
    ga.DiGraph: [
        nx.adjacency_matrix,
        nx.directed_combinatorial_laplacian_matrix,
        nx.directed_laplacian_matrix,
        nx.directed_modularity_matrix,
        nx.floyd_warshall_numpy,
        nx.google_matrix,
        nx.incidence_matrix,
        nx.laplacian_matrix,
        nx.normalized_laplacian_matrix,
        nx.to_numpy_array,
        nx.to_pandas_adjacency,
        nx.to_pandas_edgelist,
        nx.tournament.tournament_matrix,
        partial(nx.bipartite.biadjacency_matrix, row_order=[0]),
        *(partial(nx.to_scipy_sparse_array, format=x) for x in ["csr", "csc", "coo", "bsr", "dia"]),
    ],
}


def arrays(result):
    if isinstance(result, np.ndarray):
        return [result]
    names = ["data", "indices", "indptr", "row", "col", "offsets"]
    return [getattr(result, name) for name in names if hasattr(result, name)]


@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize(("cls", "func"), [(cls, f) for cls, funcs in CALLS.items() for f in funcs])
def test_result_can_be_written_to(cls, func, graph):
    edges, *values = GRAPHS[graph]
    G = cls.from_coo(*zip(*edges, strict=True), *values)
    before = G._A.dup()
    result = func(G)
    if hasattr(result, "iloc"):
        result.iloc[:, -1] = 0
    else:
        found = arrays(result)
        assert found
        for array in found:
            array[...] = 0
    assert before.isequal(G._A, check_dtype=True)
