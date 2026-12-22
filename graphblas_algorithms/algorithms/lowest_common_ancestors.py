from graphblas import binary, replace
from graphblas.semiring import any_pair

from ._bfs import walk

__all__ = ["lowest_common_ancestor"]


def lowest_common_ancestor(G, node1, node2, default=None):
    """A node with paths to both `node1` and `node2`, but to no other node that has them.

    Nodes are given and returned as labels, and the graph must have no cycles. A node has a path to
    itself, so the answer can be `node1` or `node2`. If several nodes qualify it is the first of
    them in row order, and if none does, `default`.
    """
    common_ancestors, other_ancestors = (
        walk(G, [G._key_to_id[node]], direction="in")[0] for node in (node1, node2)
    )
    common_ancestors << binary.pair(common_ancestors & other_ancestors)
    if common_ancestors.nvals == 0:
        return default
    # Take one BFS step along predecessors. The lowest common ancestor is one we don't visit.
    # An alternative strategy would be to walk along successors until there are no more.
    AT = G.get_property("AT")
    other_ancestors(common_ancestors.S, replace) << any_pair[bool](common_ancestors @ AT)
    common_ancestors(~other_ancestors.S, replace) << common_ancestors
    index = common_ancestors.to_coo(values=False)[0][0]
    # XXX: should we return index or key?
    return G.id_to_key[index]
