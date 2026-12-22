from graphblas import Matrix, Vector, replace
from graphblas.semiring import any_pair

from .._bfs import _adjacency, _visited, walk, walk_each
from ..exceptions import NoPath

__all__ = [
    "all_pairs_shortest_path_length",
    "single_source_shortest_path_length",
    "single_target_shortest_path_length",
]


def single_source_shortest_path_length(G, source, cutoff=None):
    return walk(G, [G._key_to_id[source]], max_level=cutoff)[0]


def single_target_shortest_path_length(G, target, cutoff=None):
    return walk(G, [G._key_to_id[target]], max_level=cutoff, direction="in")[0]


def all_pairs_shortest_path_length(G, cutoff=None, *, nodes=None, expand_output=False):
    ids = G.list_to_ids(nodes)
    D, _ = walk_each(G, ids, max_level=cutoff)
    if nodes is not None and expand_output and D.ncols != D.nrows:
        rv = Matrix(D.dtype, D.ncols, D.ncols, name=D.name)
        rv[ids, :] = D
        return rv
    return D


def bidirectional_shortest_path_length(G, source, target):
    # Perform bidirectional BFS from source to target and target to source
    # TODO: have this raise NodeNotFound?
    if source not in G or target not in G:
        raise KeyError(f"Either source {source} or target {target} is not in G")  # NodeNotFound
    src = G._key_to_id[source]
    dst = G._key_to_id[target]
    if src == dst:
        return 0
    A = G.get_property("offdiag")
    AT = _adjacency(G, transpose=True)
    q_src = Vector(bool, size=A.nrows, name="q_src")
    q_src[src] = True
    seen_src = _visited(q_src.dup(name="seen_src"))
    q_dst = Vector(bool, size=A.nrows, name="q_dst")
    q_dst[dst] = True
    seen_dst = _visited(q_dst.dup(name="seen_dst", clear=True))
    any_pair_bool = any_pair[bool]
    for i in range(1, A.nrows + 1, 2):
        q_src(~seen_src.S, replace) << any_pair_bool(q_src @ A)
        if q_src.nvals == 0:
            raise NoPath(f"No path between {source} and {target}.")
        if any_pair_bool(q_src @ q_dst):
            return i

        seen_dst(q_dst.S) << True
        q_dst(~seen_dst.S, replace) << any_pair_bool(q_dst @ AT)
        if q_dst.nvals == 0:
            raise NoPath(f"No path between {source} and {target}.")
        if any_pair_bool(q_src @ q_dst):
            return i + 1

        seen_src(q_src.S) << True
    raise NoPath(f"No path between {source} and {target}.")
