import numpy as np
import pytest
from graphblas import Matrix, Vector

import graphblas_algorithms as ga


def _plain(x):
    if isinstance(x, ga.Graph):
        return list(x), _plain(x.matrix)
    if isinstance(x, Matrix | Vector):
        return [array.tolist() for array in x.to_coo()]
    return tuple(map(_plain, x)) if isinstance(x, tuple) else x


@pytest.mark.parametrize(
    "func",
    [
        lambda G: ga.single_source_bellman_ford_path_length(G, 0, cutoff=0.3),
        lambda G: ga.multi_source_bellman_ford_path_length(G, [0, 1], cutoff=0.3),
        lambda G: ga.bellman_ford_path_lengths(G, [0, 1], cutoff=0.3),
        ga.bellman_ford_path_lengths,
        lambda G: ga.ego_graph(G, 0, radius=0.3, is_weighted=True),
        lambda G: ga.floyd_warshall_predecessor_and_distance(G, is_weighted=True),
        ga.center,
        ga.periphery,
        ga.modularity_matrix,
        ga.laplacian_matrix,
        ga.normalized_laplacian_matrix,
        ga.bethe_hessian_matrix,
        lambda G: ga.nearest_source(G, [0, 1]),
    ],
)
def test_fp32_weights_give_what_the_same_weights_give_in_fp64(func):
    for seed in range(20):
        rng = np.random.default_rng(seed)
        rows, cols = np.triu_indices(8, 1)
        keep = (rng.random(len(rows)) < 0.3) | (cols == rows + 1)  # connected
        values = [0.1, 0.2, 0.3, 0.4] if seed % 2 else [1, 2, 3, 2**24, 2**25]
        weights = rng.choice(np.array(values, np.float32), keep.sum())
        G = ga.Graph.from_coo(rows[keep], cols[keep], weights, n=8)
        assert G.matrix.dtype == "FP32"
        same = ga.Graph(G.matrix.dup("FP64"))
        assert _plain(func(G)) == _plain(func(same))


@pytest.mark.parametrize(
    ("func", "edges"),
    [
        # 0 -> 1 -> 2 is longer than 0 -> 2 by 1, which FP32 does not see beside 2**25
        (ga.dag_longest_path, {(0, 1): 2**25, (1, 2): 1, (0, 2): 2**25}),
        (
            ga.directed_modularity_matrix,
            {(0, 1): 2**25, (0, 2): 1, (1, 2): 1, (2, 0): 3},
        ),
        # The sum of all lengths less that without node 0
        (
            lambda G: ga.closeness_vitality(G, [0]),
            {(0, 1): 1, (1, 0): 2**25, (0, 2): 3, (2, 0): 2**24, (1, 2): 2**25, (2, 1): 2**24},
        ),
    ],
)
def test_fp32_weights_of_a_directed_graph(func, edges):
    rows, cols = zip(*edges, strict=True)
    A = Matrix.from_coo(rows, cols, list(edges.values()), nrows=3, ncols=3, dtype="FP32")
    assert _plain(func(ga.DiGraph(A))) == _plain(func(ga.DiGraph(A.dup("FP64"))))
