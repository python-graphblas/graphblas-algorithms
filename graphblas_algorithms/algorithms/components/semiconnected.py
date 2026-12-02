import numpy as np
from graphblas import Matrix, select
from graphblas.semiring import any_pair

from .._bfs import _adjacency
from ..exceptions import PointlessConcept
from .strongly_connected import component_labels

__all__ = ["is_semiconnected"]


def is_semiconnected(G):
    """Whether of every two nodes one reaches the other.

    That is, whether the components, contracted, have one order that every edge follows (a
    path through all of them). The order is unique exactly when, taking the components with
    no edge in one at a time, there is never a choice.
    """
    n = len(G)
    if n == 0:
        raise PointlessConcept("Connectivity is undefined for the null graph.")
    labels = component_labels(G)
    roots, which = np.unique(labels, return_inverse=True)
    k = len(roots)
    if k == 1:
        return True
    S = Matrix.from_coo(np.arange(n), which, True, nrows=n, ncols=k)
    AS = any_pair(_adjacency(G) @ S).new()
    C = select.offdiag(any_pair(S.T @ AS)).new(name="condensation")
    indptr, heads, _values = C.to_csr()
    indegree = np.bincount(heads, minlength=k)
    sources = np.flatnonzero(indegree == 0)
    # One component with no edge in and one with no edge out, or two are incomparable.
    if len(sources) != 1 or np.count_nonzero(indptr[1:] == indptr[:-1]) != 1:
        return False
    indptr = indptr.tolist()
    heads = heads.tolist()
    indegree = indegree.tolist()
    current = int(sources[0])
    for _ in range(k - 1):
        following = -1
        for head in heads[indptr[current] : indptr[current + 1]]:
            indegree[head] -= 1
            if indegree[head] == 0:
                if following >= 0:
                    return False
                following = head
        if following < 0:
            return False
        current = following
    return True
