from functools import partial

from graphblas import Vector
from graphblas.semiring import any_pair

from graphblas_algorithms.algorithms.neighborhood import project_ids
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, convert_only, no_data_to_lose, unsupported
from ..exception import NetworkXAlgorithmError

__all__ = [
    "collaboration_weighted_projected_graph",
    "generic_weighted_projected_graph",
    "overlap_weighted_projected_graph",
    "projected_graph",
    "weighted_projected_graph",
]


# NetworkX does not say that these results keep the data of the nodes
_no_node_data = partial(no_data_to_lose, edges=False)


def _project(G, nodes, method=None):
    """`project`, and as in NetworkX an edge to each other node that is two steps from `nodes`.

    There is none if `nodes` is one side of a bipartite graph.
    """
    ids = G.list_to_ids(dict.fromkeys(nodes))
    start = Vector.from_coo(ids, True, bool, size=len(G))
    near = any_pair[bool](start @ G._A).new()
    others = any_pair[bool](near @ G._A).new(mask=~start.S).to_coo(values=False)[0]
    P = project_ids(G, ids, method, others)
    for node in G.list_to_keys(others):
        for column in P._node_attrs.values():
            column.pop(node, None)  # NetworkX adds these nodes without their data
    return P


def _multigraph(bound):
    return "`multigraph=True` is not supported" if bound["multigraph"] else None


@can_run(_multigraph)
def projected_graph(B, nodes, multigraph=False):
    return _project(to_graph(B), nodes)


@can_run(_no_node_data)
def weighted_projected_graph(B, nodes, ratio=False):
    G = to_graph(B)
    nodes = list(nodes)
    G.list_to_ids(nodes)  # a node that `G` does not have is a KeyError first
    n_top = len(G) - len(nodes)
    if n_top < 1:
        raise NetworkXAlgorithmError(
            f"the size of the nodes to project onto ({len(nodes)}) is >= the graph size "
            f"({len(G)}).\nThey are either not a valid bipartite partition or contain duplicates"
        )
    P = _project(G, nodes, "shared")
    return P.subgraph_of((P._A / n_top).new()) if ratio else P


@can_run(_no_node_data)
def collaboration_weighted_projected_graph(B, nodes):
    return _project(to_graph(B), nodes, "collaboration")


@can_run(_no_node_data)
def overlap_weighted_projected_graph(B, nodes, jaccard=True):
    return _project(to_graph(B), nodes, "jaccard" if jaccard else "overlap")


@unsupported("weight_function")
def generic_weighted_projected_graph(B, nodes, weight_function=None):
    G = convert_only("generic_weighted_projected_graph", B, node_attrs=True)
    return _project(G, nodes, "shared")
