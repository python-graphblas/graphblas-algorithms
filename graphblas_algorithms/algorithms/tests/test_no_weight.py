"""The matrix of a graph without a weight says which edges there are, whatever values it holds."""

import inspect
import math
from collections.abc import Iterator

import numpy as np
import pytest
from graphblas import Matrix, Vector

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms.shortest_paths import weighted as paths

N = 6
SET = Vector.from_coo([0, 1], True, size=N)
COMMUNITIES = Matrix.from_coo(range(N), [0, 0, 0, 1, 1, 1], 1)

# Each function that reads weights, always or if asked to, with the other arguments of a call.
UNDIRECTED = {
    "all_pairs_effective_resistance": (),
    "bethe_hessian_matrix": (),
    "bethe_hessian_spectrum": (),
    "effective_resistance": ([(0, 3)],),
    "gutman_index": (),
    "hyper_wiener_index": (),
    "laplacian_centrality": (),
    "maximum_spanning_forest": (),
    "minimum_spanning_forest": (),
    "minimum_spanning_forests": (Matrix.from_coo([0] * N, range(N), True),),
    "modularity_matrix": (),
    "number_of_spanning_trees": (),
    "overlapping_modularity": (COMMUNITIES,),
    "schultz_index": (),
    "single_triangle": (0,),
    "triangles": (),
}
DIRECTED = {
    "dag_longest_path": (),
    "dag_longest_path_lengths": (),
    "directed_modularity_matrix": (),
    "flow_hierarchy": (),
    "tournament_matrix": (),
}
EITHER = {
    "adjacency_matrix": (),
    "adjacency_spectrum": (),
    "all_shortest_paths": (0, 5),
    "average_clustering": (),
    "average_degree_connectivity": (),
    "average_neighbor_degree": (),
    "average_shortest_path_length": (),
    "bellman_ford_path_lengths": (),
    "betweenness_centrality": (),
    "betweenness_centrality_subset": ([0, 1], [3, 4]),
    "center": (),
    "closeness_centrality": (),
    "closeness_vitality": (),
    "clustering": (),
    "conductance": (SET,),
    "contract": (Vector.from_coo(range(N), [0, 0, 0, 1, 1, 1]),),
    "cut_size": (SET,),
    "degree_assortativity_coefficient": (),
    "degree_mixing": (),
    "diameter": (),
    "eccentricity": (),
    "edge_betweenness_centrality": (),
    "edge_betweenness_centrality_subset": ([0, 1], [3, 4]),
    "edge_boundary": (SET,),
    "edge_expansion": (SET,),
    "ego_graph": (0, 2),
    "eigenvector_centrality": (1000,),
    "floyd_warshall": (),
    "floyd_warshall_predecessor_and_distance": (),
    "global_efficiency": (),
    "google_matrix": (),
    "group_closeness_centrality": ([0, 1],),
    "harmonic_centrality": (),
    "harmonic_centrality_approx": (4,),
    "harmonic_diameter": (),
    "hits": (1000,),
    "katz_centrality": (),
    "label_propagation": (),
    "laplacian_matrix": (),
    "laplacian_spectrum": (),
    "mixing_expansion": (SET,),
    "modularity": (COMMUNITIES,),
    "modularity_spectrum": (),
    "multi_source_bellman_ford_path_length": ([0, 1],),
    "mutual_weight": (0, 1),
    "nearest_source": ([0, 3],),
    "negative_edge_cycle": (),
    "node_similarity": (),
    "normalized_cut_size": (SET,),
    "normalized_laplacian_matrix": (),
    "normalized_laplacian_spectrum": (),
    "pagerank": (),
    "periphery": (),
    "personalized_pagerank": ([0, 3],),
    "personalized_pagerank_push": ([0, 3],),
    "radius": (),
    "simrank_similarity": (),
    "single_clustering": (0,),
    "single_source_all_shortest_paths": (0,),
    "volume": (SET,),
    "wiener_index": (),
}


def result(func, G, args):
    """What a call gives, in Python and NumPy types, or the type of the exception it raises."""
    options = {}
    for name in inspect.signature(func).parameters:
        if name in {"weighted", "is_weighted"}:
            options[name] = True
        if name == "seed":
            options[name] = 1
    try:
        return plain(func(G, *args, **options))
    except ga.algorithms.exceptions.GraphBlasAlgorithmException as e:
        return type(e)


def plain(x):
    if isinstance(x, (Vector, Matrix)):
        return [array.astype(float) for array in x.to_coo()]
    if isinstance(x, (tuple, list, Iterator)):
        return [plain(item) for item in x]
    if isinstance(x, (ga.Graph, ga.DiGraph)):
        # A part of a graph without a weight is one too, and may keep the values
        return [list(x), *plain(x.matrix)[: 2 if x._weight is None else 3]]
    return plain(list(x.items())) if isinstance(x, dict) else x


def same(x, y):
    """Whether two results are equal but for rounding."""
    if isinstance(x, list):
        return len(x) == len(y) and all(map(same, x, y))
    if isinstance(x, np.ndarray):
        return x.shape == y.shape and np.allclose(x, y, equal_nan=True)
    return x == y or isinstance(x, float) and math.isclose(x, y, rel_tol=1e-9)


def graphs(directed, values):
    """A graph without a weight whose matrix has `values`, and the same one of 1s."""
    rows, cols = np.array([(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5)]).T
    if not directed:
        rows, cols, values = np.r_[rows, cols], np.r_[cols, rows], np.r_[values, values]
    cls = ga.DiGraph if directed else ga.Graph
    return [cls(Matrix.from_coo(rows, cols, x, nrows=N, ncols=N), weight=None) for x in (values, 1)]


CALLS = [
    (directed, name, args)
    for directed, calls in [(False, UNDIRECTED), (False, EITHER), (True, DIRECTED), (True, EITHER)]
    for name, args in calls.items()
]


@pytest.mark.parametrize(("directed", "name", "args"), CALLS)
def test_values_are_not_weights(directed, name, args):
    for values in [
        np.array([5, 1, 2, 7, 3, 9, 4]),
        np.array([0.5, -1, np.nan, 0, np.inf, 9, 4]),
        np.array([True, False, True, True, False, True, True]),
    ]:
        G, ones = graphs(directed, values)
        func = getattr(ga, name)
        assert same(result(func, G, args), result(func, ones, args))


@pytest.mark.parametrize("directed", [False, True])
def test_paths_by_weight(directed):
    for values in [np.array([5, 1, 2, 7, 3, 9, 4]), np.array([0.5, -1, np.nan, 0, np.inf, 9, 4])]:
        G, ones = graphs(directed, values)
        for func, args in [
            (paths.all_pairs_lengths_and_paths, ()),
            (paths.lengths_and_paths, ([0],)),
            (paths.length_and_path, ([0], 5)),
            (paths.bellman_ford_path, (0, 5)),
            (paths.bellman_ford_path_length, (0, 5)),
        ]:
            assert same(result(func, G, args), result(func, ones, args))


def test_every_function_with_the_option_is_here():
    for name, func in vars(ga).items():
        if inspect.isfunction(func):
            asks = {"weighted", "is_weighted"} & set(inspect.signature(func).parameters)
            assert not asks or name in UNDIRECTED | DIRECTED | EITHER, name
