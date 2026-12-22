from graphblas import Vector, binary, select
from graphblas.semiring import plus_pair

from ._bfs import walk

__all__ = ["ancestors", "descendants", "is_acyclic"]


def descendants(G, source):
    index = G._key_to_id[source]
    rv, _ = walk(G, [index])
    del rv[index]
    return rv


def ancestors(G, source):
    index = G._key_to_id[source]
    rv, _ = walk(G, [index], direction="in")
    del rv[index]
    return rv


def is_acyclic(G):
    """Whether this directed graph has no cycle; a self-loop is a cycle."""
    return G._cacheit("is_acyclic", _is_acyclic, G)


def _is_acyclic(G):
    # Kahn's algorithm a round at a time: peel the nodes with no in-edge left to walk. A round
    # costs its nodes' out-edges, so the whole walk sees each edge once. Nodes on or after a
    # cycle are never peeled.
    A = G._A
    indegrees = G.get_property("column_degrees+").dup(name="indegrees")
    peel = Vector(int, size=A.nrows, name="peel")
    peel(~indegrees.S) << 0
    peeled = 0
    while peel.nvals > 0:
        peeled += peel.nvals
        walked = plus_pair[int](peel @ A).new(name="walked")
        walked << binary.minus(indegrees & walked)
        indegrees(walked.S) << walked
        peel << select.valueeq(walked, 0)
    return peeled == A.nrows
