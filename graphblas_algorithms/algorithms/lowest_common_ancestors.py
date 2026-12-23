from graphblas import binary, replace
from graphblas.semiring import any_pair

from ._bfs import walk
from ._helpers import as_graph, axb_options
from .exceptions import Unbounded

__all__ = ["lowest_common_ancestor"]


def lowest_common_ancestor(G, node1, node2, default=None):
    """A common ancestor of `node1` and `node2` with no path to any other common ancestor of theirs.

    Nodes are given and returned as labels. A node is an ancestor of itself, so the answer can be
    `node1` or `node2`. If several nodes qualify it is the first of them in row order, and if there
    is no common ancestor, `default`. The graph should have no cycles: this raises Unbounded if they
    leave no node that qualifies, and a node with a self-loop never does.
    """
    G = as_graph(G)
    common_ancestors, other_ancestors = (
        walk(G, [G._key_to_id[node]], direction="in")[0] for node in (node1, node2)
    )
    common_ancestors << binary.pair(common_ancestors & other_ancestors)
    if common_ancestors.nvals == 0:
        return default
    # Take one BFS step along predecessors. The lowest common ancestor is one we don't visit.
    # An alternative strategy would be to walk along successors until there are no more.
    AT = G.get_property("AT")
    options = axb_options(common_ancestors.S)
    other_ancestors(common_ancestors.S, replace, **options) << any_pair[bool](common_ancestors @ AT)
    common_ancestors(~other_ancestors.S, replace) << common_ancestors
    if common_ancestors.nvals == 0:
        raise Unbounded("No common ancestor is the lowest: the graph has a cycle.")
    index = common_ancestors.to_coo(values=False)[0][0]
    return G.id_to_key[index]
