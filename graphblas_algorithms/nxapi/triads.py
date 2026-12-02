from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_directed_graph, to_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import can_run

__all__ = ["is_triad", "triadic_census"]


def is_triad(G):
    G = to_graph(G)
    return algorithms.is_triad(G)


def _nodeset(G, nodelist):
    """NetworkX's `set(G.nbunch_iter(nodelist))`, or None where `nbunch_iter` raises.

    A node of `G` is a one-node nodelist; otherwise each member is looked up in a dict, so an
    unhashable one raises, as in NetworkX.
    """
    if nodelist in G:
        return {nodelist}
    members = G._key_to_id if hasattr(G, "_key_to_id") else G._adj
    try:
        return {node for node in nodelist if node in members}
    except TypeError:
        return None


def _self_looped(G):
    if hasattr(G, "_key_to_id"):
        return set(G.list_to_keys(G._A.diag().to_coo(values=False)[0].tolist()))
    return {node for node, nbrs in G._adj.items() if node in nbrs}


def _nodelist_rule(bound):
    nodelist = bound["nodelist"]
    if nodelist is None:
        return None
    if not hasattr(nodelist, "__len__"):
        # NetworkX reads it, then asks its length.
        return "triadic_census with a `nodelist` that has no length raises in networkx"
    G = bound["G"]
    nodeset = _nodeset(G, nodelist)
    if nodeset is None:
        return "triadic_census with a `nodelist` networkx cannot read raises there"
    if len(nodelist) != len(nodeset) or len(nodeset) == len(G):
        return None  # a ValueError, raised here as there; or the census of every triad
    if not _self_looped(G) <= nodeset:
        # NetworkX counts the mutual pairs outside `nodelist` from each node's set of mutual
        # neighbors, where a self-loop is half a pair.
        return (
            "triadic_census with a self-loop outside `nodelist` counts it as half a mutual "
            "pair in networkx, which serves it"
        )
    return None


@can_run(_nodelist_rule)
@not_implemented_for("undirected")
def triadic_census(G, nodelist=None):
    if (reason := _nodelist_rule({"G": G, "nodelist": nodelist})) is not None:
        raise NotImplementedError(reason)
    G = to_directed_graph(G)
    ids = None
    if nodelist is not None:
        nodeset = _nodeset(G, nodelist)
        if len(nodelist) != len(nodeset):
            raise ValueError("nodelist includes duplicate nodes or nodes not in G")
        ids = [G._key_to_id[node] for node in nodeset]
    return algorithms.triadic_census(G, ids)
