import numpy as np
from graphblas import Matrix, binary, select

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.contraction import sums_between
from graphblas_algorithms.classes._utils import PRESERVE
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, unsupported
from ..exception import NetworkXError, NetworkXException

__all__ = ["contracted_edge", "contracted_nodes", "identified_nodes", "quotient_graph"]


_UNSUPPORTED = ("edge_relation", "edge_data", "create_using")


def _in_one_attribute(bound):
    """The data of the result must fit, and so must that of the subgraphs in it."""
    import networkx as nx

    for name in _UNSUPPORTED:
        if bound[name] is not None:
            return f"`{name}` is not supported"
    G, weight = bound["G"], bound["weight"]
    if bound["node_data"] is None and isinstance(G, nx.Graph):
        kinds = {frozenset(data) for *_edge, data in G.edges(data=True)}
        kept = kinds <= {frozenset()} or kinds == {frozenset([weight])}
        if not kept or any(data for _node, data in G.nodes(data=True)):
            return "NetworkX does not hand over all the data that the blocks' subgraphs hold"
    return None


@can_run(_in_one_attribute)
@unsupported(*_UNSUPPORTED)
def quotient_graph(
    G,
    partition,
    edge_relation=None,
    node_data=None,
    edge_data=None,
    weight="weight",
    relabel=False,
    create_using=None,
):
    whole = G
    G = to_graph(G, weight=weight)
    if callable(partition):
        from networkx.algorithms.minors import equivalence_classes

        partition = equivalence_classes(G, partition)
    elif isinstance(partition, dict):
        partition = partition.values()
    partition = [list(block) for block in partition]
    nodes = [node for block in partition for node in block]
    if len(set(nodes)) < len(nodes) or not all(node in G for node in nodes):
        raise NetworkXException("each node must be in exactly one part of `partition`")

    blocks = list(dict.fromkeys(map(frozenset, partition)))  # several may be empty
    rows = np.repeat(np.arange(len(blocks)), [len(block) for block in blocks])
    ids = G.list_to_ids(node for block in blocks for node in block)
    members = Matrix.from_coo(rows, ids, True, nrows=len(blocks), ncols=len(G))
    A = select.offdiag(sums_between(G, members)).new()
    if G.is_directed():
        # NetworkX adds up the edges of both directions
        A = binary.plus(A | A.T).new(mask=A.S)
    names = None if relabel else blocks
    rv = type(G)(A, id_to_key=names, weight="weight", assume_symmetric=True)
    for name, block in zip(rv, blocks, strict=True):
        data = _subgraph_data(whole, block) if node_data is None else node_data(block)
        for key, value in data.items():
            rv._node_attrs.setdefault(key, {})[name] = value
    return rv


def _subgraph_data(G, block):
    from networkx import density

    S = G.subgraph(block)
    edges = S.number_of_edges()
    return {"graph": S, "nnodes": len(S), "nedges": edges, "density": density(S)}


def _in_place(bound):
    return None if bound["copy"] else "`copy=False` is not supported"


@can_run(_in_place)
def contracted_nodes(G, u, v, self_loops=True, copy=True, *, store_contraction_as="contraction"):
    if not copy:
        raise NotImplementedError("`copy=False` is not supported")
    G = to_graph(G, weight=PRESERVE)
    if v not in G:
        raise NetworkXError(f"Node {v} is not in the graph.")
    if u not in G or u == v:
        raise NotImplementedError("`u` must be another node of the graph")
    if store_contraction_as is not None and _merges_edges(G, u, v, self_loops):
        raise NotImplementedError(
            "Two edges become one here, and a GraphBLAS matrix cannot hold what "
            "`store_contraction_as` keeps of the second. Pass `store_contraction_as=None`"
        )
    rv = algorithms.contracted_nodes(G, u, v, self_loops=self_loops)
    if store_contraction_as is not None:
        column = rv._node_attrs.setdefault(store_contraction_as, {})
        column[u] = {**column.get(u, {}), v: dict(G.nodes[v])}
    return rv


identified_nodes = contracted_nodes  # NetworkX dispatches both as `contracted_nodes`


def _merges_edges(G, u, v, self_loops):
    """Whether an edge of `v` becomes one that is there already."""
    A = G._A
    i, j = G.list_to_ids([u, v]).tolist()
    between = [(i, j), (j, i)] if G.is_directed() else [(i, j)]
    # NetworkX reads a directed self-loop twice, as an edge in and an edge out
    loops = [(i, i), *(between if self_loops else []), *[(j, j)] * len(between)]
    if sum(edge in A for edge in loops) > 1:
        return True
    shared = [binary.pair(A[i, :].new() & A[j, :].new()).new()]
    if G.is_directed():
        shared.append(binary.pair(A[:, i].new() & A[:, j].new()).new())
    return any(set(ids.to_coo(values=False)[0].tolist()) - {i, j} for ids in shared)


@can_run(_in_place)
def contracted_edge(G, edge, self_loops=True, copy=True, *, store_contraction_as="contraction"):
    G = to_graph(G, weight=PRESERVE)
    u, v = edge[:2]
    if not G.has_edge(u, v):
        raise ValueError(f"Edge {edge} does not exist in graph G; cannot contract it")
    return contracted_nodes(G, u, v, self_loops, copy, store_contraction_as=store_contraction_as)
