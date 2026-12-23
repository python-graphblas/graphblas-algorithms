import numpy as np
from graphblas import Matrix, binary, select

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.contraction import sums_between
from graphblas_algorithms.classes._values import PRESERVE
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import Graph

from .._utils import can_run, should_run, unsupported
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


def _new_graph_of_two_nodes(bound):
    """What NetworkX does with its own graphs, and a graph of ours gets an error for."""
    G = bound["G"]
    if isinstance(G, Graph):
        return None
    if not bound["copy"]:
        return "only a converted copy would be changed"
    u, v = bound["edge"][:2] if "edge" in bound else (bound["u"], bound["v"])
    if u == v or u not in G:
        return "`u` must be another node of the graph"
    return None


def _stores_nothing(bound):
    """A graph of ours is served all the same, because it would get an error instead."""
    if bound["store_contraction_as"] is None:
        return None
    return "an edge does not keep the data of another that it takes in"


@can_run(_new_graph_of_two_nodes)
@should_run(_stores_nothing)
def contracted_nodes(G, u, v, self_loops=True, copy=True, *, store_contraction_as="contraction"):
    if not copy:
        # As for a frozen graph. NetworkX would replace the text of a NotImplementedError.
        raise NetworkXError(
            "A graph of graphblas_algorithms is never changed in place; use `copy=True`, which "
            "returns the contracted graph"
        )
    G = to_graph(G, weight=PRESERVE)
    if v not in G:
        raise NetworkXError(f"Node {v} is not in the graph.")
    if u not in G:
        raise NetworkXError(f"Node {u} is not in the graph.")
    if u == v:
        raise NetworkXError(f"Node {u} cannot be merged into itself; `u` and `v` must differ")
    rv = algorithms.contracted_nodes(G, u, v, self_loops=self_loops)
    if store_contraction_as is not None:
        column = rv._node_attrs.setdefault(store_contraction_as, {})
        column[u] = {**column.get(u, {}), v: dict(G.nodes[v])}
    return rv


identified_nodes = contracted_nodes  # NetworkX dispatches both as `contracted_nodes`


@can_run(_new_graph_of_two_nodes)
@should_run(_stores_nothing)
def contracted_edge(G, edge, self_loops=True, copy=True, *, store_contraction_as="contraction"):
    G = to_graph(G, weight=PRESERVE)
    u, v = edge[:2]
    if not G.has_edge(u, v):
        raise ValueError(f"Edge {edge} does not exist in graph G; cannot contract it")
    return contracted_nodes(G, u, v, self_loops, copy, store_contraction_as=store_contraction_as)
