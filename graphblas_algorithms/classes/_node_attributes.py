"""What a graph converted from NetworkX carries for a name that reads a node attribute.

NetworkX's attribute mixing keys its counts by the values of a node attribute, and which
values are equal decides them. A matrix holds numbers, so a conversion for such a name carries
the values, read once from the NetworkX graph and numbered as a dict keys them.
"""

from collections import namedtuple
from itertools import chain

import numpy as np
from graphblas import Matrix, Vector, dtypes

__all__ = ["NodeAttribute", "from_networkx_adjacency", "read_node_attribute"]


class _Missing:
    """The value of a node that lacks the attribute."""

    __slots__ = ()

    def __repr__(self):
        return "MISSING"


MISSING = _Missing()

# `codes`: a Vector with an entry for each node that has the attribute, the id of its value.
# `values`: the distinct values by id, as the first node in node order holding each holds it;
# two values are one when a dict takes them as one key (1, 1.0 and True; one NaN object).
# `objects`: each node's value as that node holds it, by node id, MISSING where it has none.
# `index`: the id of each value, as a dict looks it up.
NodeAttribute = namedtuple("NodeAttribute", ["codes", "values", "objects", "index"])


def from_networkx_adjacency(graph, key_to_id):
    """The structural matrix of `graph`, or None when it has no edges.

    The matrix is the one `from_networkx(graph)` builds, read in one pass over `graph._adj`
    rather than through scipy. With no edges, `from_networkx` gives a float matrix of no
    entries.
    """
    adj = graph._adj
    n = len(key_to_id)
    if len(adj) != n:
        raise ValueError(f"the graph has {n} nodes but {len(adj)} adjacency rows")
    dtype = np.int32 if n < 2**31 else np.int64
    nbrs = list(adj.values())
    lengths = np.fromiter(map(len, nbrs), np.int64, n)
    count = int(lengths.sum())
    rows = np.fromiter(map(key_to_id.__getitem__, adj), dtype, n)
    neighbors = np.fromiter(map(key_to_id.__getitem__, chain.from_iterable(nbrs)), dtype, count)
    if count == 0:
        return None
    return Matrix.from_coo(
        np.repeat(rows, lengths), neighbors, 1, dtype=dtypes.INT64, nrows=n, ncols=n
    )


def read_node_attribute(graph, attribute, n):
    """`attribute` of each node of `graph`, numbered as NetworkX's dicts would key it.

    Raises TypeError for a value no dict can key (a list), as NetworkX's mixing raises.
    """
    objects = [datadict.get(attribute, MISSING) for datadict in graph._node.values()]
    if len(objects) != n:
        raise ValueError(f"the graph has {n} nodes but {len(objects)} node data dicts")
    index = {}
    codes = np.fromiter(
        (-1 if value is MISSING else index.setdefault(value, len(index)) for value in objects),
        np.int64,
        n,
    )
    present = np.flatnonzero(codes >= 0)
    vector = Vector.from_coo(present, codes[present], dtype=dtypes.INT64, size=n)
    return NodeAttribute(vector, list(index), objects, index)
