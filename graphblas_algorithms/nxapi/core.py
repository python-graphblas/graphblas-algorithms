import numpy as np
from graphblas import Vector

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._values import PRESERVE
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import to_undirected_graph

from ._utils import in_graph, not_implemented_for
from .exception import NetworkXNotImplemented

__all__ = ["core_number", "k_core", "k_corona", "k_crust", "k_shell", "k_truss", "onion_layers"]


def _refuse_self_loops(G, *, has="has"):
    if G.get_property("has_self_edges"):
        raise NetworkXNotImplemented(
            f"Input graph {has} self loops which is not permitted; "
            "Consider using G.remove_edges_from(nx.selfloop_edges(G)), or "
            "G.without_self_loops() for a graphblas graph."
        )


@not_implemented_for("multigraph")
def core_number(G):
    G = to_graph(G)
    _refuse_self_loops(G)
    return G.vector_to_dict(algorithms.core_number(G))


@not_implemented_for("multigraph")
@not_implemented_for("directed")
def onion_layers(G):
    G = to_undirected_graph(G)
    _refuse_self_loops(G, has="contains")  # NetworkX's word here
    return G.vector_to_dict(algorithms.onion_layers(G))


def _k_and_numbers(G, k, core_number, less=0):
    """`k`, and core numbers by row number: the caller's if given, or `G`'s own."""
    if core_number is None:
        _refuse_self_loops(G)
        return k, algorithms.core_number(G)
    numbers = np.array(list(core_number.values()))
    if numbers.dtype.kind not in "biuf":
        raise TypeError("Core numbers must be integers or floats")
    if k is None:  # the largest, also if its node is not in `G`
        k = numbers.max().item() - less
    ids, here = in_graph(G, core_number)
    return k, Vector.from_coo(ids, numbers[here], size=len(G))


@not_implemented_for("multigraph")
def k_core(G, k=None, core_number=None):
    G = to_graph(G, weight=PRESERVE)
    return algorithms.k_core(G, *_k_and_numbers(G, k, core_number))


@not_implemented_for("multigraph")
def k_shell(G, k=None, core_number=None):
    G = to_graph(G, weight=PRESERVE)
    return algorithms.k_shell(G, *_k_and_numbers(G, k, core_number))


@not_implemented_for("multigraph")
def k_crust(G, k=None, core_number=None):
    G = to_graph(G, weight=PRESERVE)
    return algorithms.k_crust(G, *_k_and_numbers(G, k, core_number, less=1))


@not_implemented_for("multigraph")
def k_corona(G, k, core_number=None):
    G = to_graph(G, weight=PRESERVE)
    return algorithms.k_corona(G, *_k_and_numbers(G, k, core_number))


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def k_truss(G, k):
    # A subgraph keeps its values; a boolean dtype would make a direct call's all True.
    G = to_undirected_graph(G, weight=PRESERVE)
    _refuse_self_loops(G)
    return algorithms.k_truss(G, k)
