"""Whether a graph is bipartite, and the blocks of rows the bipartite kernels walk."""

import numpy as np
from graphblas import Matrix, Vector
from graphblas.dtypes import INT64
from graphblas.semiring import plus_second

from ..components._labels import component_labels

__all__ = ["is_bipartite"]

# The paths of two steps that one block of rows may walk, which bounds the entries of its
# products: a dense graph's would otherwise hold a row for every node at once.
_BLOCK_WALKS = 2**22


def is_bipartite(G):
    """Whether `G` has no cycle of odd length, a self-loop being one, as NetworkX answers.

    In the double cover each node `v` is two, `v` and `v'`, and each edge `u - v` joins `u` to
    `v'` and `u'` to `v`. A walk there from `v` to `v'` is a walk of odd length from `v` back to
    `v` in `G`, so `G` is bipartite exactly when no `v` shares a component with its `v'`.
    """
    n = len(G)
    rows, cols, _ = G._A.to_coo(values=False)
    cover = Matrix.from_coo(
        np.concatenate([rows, rows + n]),
        np.concatenate([cols + n, cols]),
        True,
        nrows=2 * n,
        ncols=2 * n,
    )
    labels = component_labels(cover)
    return not np.any(labels[:n] == labels[n:])


def row_blocks(G, ids, degrees):
    """Split `ids` into runs, in order, that walk about `_BLOCK_WALKS` paths of two steps each.

    A node's paths of two steps number its neighbors' degrees added up; a run holds one node
    at least.
    """
    walks = plus_second[INT64](G._A @ Vector.from_dense(degrees)).new()
    reach = np.cumsum(walks.to_dense(fill_value=0, dtype=np.int64)[ids])
    start = 0
    while start < len(ids):
        before = reach[start - 1] if start else 0
        end = int(np.searchsorted(reach, before + _BLOCK_WALKS, side="right"))
        end = min(max(end, start + 1), len(ids))
        yield ids[start:end]
        start = end
