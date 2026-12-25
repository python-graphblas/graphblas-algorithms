from graphblas import Vector, binary, monoid, unary
from graphblas.semiring import plus_first, plus_pair

from .._bfs import _adjacency
from .._chunks import split_by_memory
from .._helpers import as_graph, axb_options
from .betweenness import _BYTES_PER_PAIR, _listed, _sources

__all__ = ["load_centrality"]


def load_centrality(G, *, cutoff=None, chunksize="256 MiB"):
    """The load that passes through each node when every node sends a unit to every other.

    A float Vector in which a missing entry is 0. A unit moves along shortest paths. Where several
    neighbors are one step nearer to its goal, it splits equally among them, where betweenness
    splits it by how many paths each is on. Edge values are not used. No unit is sent further than
    `cutoff` steps, None for no limit. `chunksize` is as for `betweenness_centrality`.

    This is for small graphs, as it searches from every node. With a `cutoff` of 2 it took minutes
    on a graph with 5 million edges.
    """
    G = as_graph(G)
    A, AT = _adjacency(G), _adjacency(G, transpose=True)
    result = Vector(float, A.nrows, name="load_centrality")
    for batch in split_by_memory(_listed(G, None)[0], len(G), chunksize, _BYTES_PER_PAIR):
        parents = _parent_counts(A, batch, cutoff)
        load = None
        # A node on the first level has one parent, the source, which carries no load.
        for d in range(len(parents) - 1, 0, -1):
            share = unary.one[float](parents[d]).new(name="share")
            if load is not None:
                share(binary.plus) << load
            share(binary.truediv) << parents[d]
            above = parents[d - 1].S
            load = plus_first(share @ AT).new(mask=above, name="load", **axb_options(above))
            result(binary.plus) << load.reduce_columnwise(monoid.plus)
        parents = above = share = load = None  # before the next batch takes as much
    return result


def _parent_counts(A, batch, cutoff):
    """For each level below the sources, how many nodes a level above have an edge to each node."""
    level = _sources(batch, A.ncols)
    seen = level.dup(name="seen")
    seen.ss.config["bitmap_switch"] = 0.01  # as `sigma` in betweenness
    levels = []
    while cutoff is None or not len(levels) >= max(cutoff, 1):
        level = plus_pair[float](level @ A).new(mask=~seen.S)
        if level.nvals == 0:
            break
        levels.append(level)
        seen(binary.plus) << level
    return levels
