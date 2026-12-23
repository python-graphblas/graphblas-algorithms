import numpy as np
from graphblas import Vector

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._values import PRESERVE
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import to_undirected_graph

from ._utils import not_implemented_for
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


def _core_vector(G, core_number):
    """Core numbers by row number: the caller's if given, for the nodes `G` has, or `G`'s own."""
    if core_number is None:
        _refuse_self_loops(G)
        return algorithms.core_number(G)
    known = {key: number for key, number in core_number.items() if key in G}
    numbers = np.array(list(known.values()))
    if numbers.dtype.kind not in "biuf":
        raise TypeError("Core numbers must be integers or floats")
    return Vector.from_coo(G.list_to_ids(known), numbers, size=len(G))


@not_implemented_for("multigraph")
def k_core(G, k=None, core_number=None):
    G = to_graph(G, weight=PRESERVE)
    return algorithms.k_core(G, k, _core_vector(G, core_number))


@not_implemented_for("multigraph")
def k_shell(G, k=None, core_number=None):
    G = to_graph(G, weight=PRESERVE)
    return algorithms.k_shell(G, k, _core_vector(G, core_number))


@not_implemented_for("multigraph")
def k_crust(G, k=None, core_number=None):
    G = to_graph(G, weight=PRESERVE)
    return algorithms.k_crust(G, k, _core_vector(G, core_number))


@not_implemented_for("multigraph")
def k_corona(G, k, core_number=None):
    G = to_graph(G, weight=PRESERVE)
    return algorithms.k_corona(G, k, _core_vector(G, core_number))


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def k_truss(G, k):
    # A subgraph keeps its values; a boolean dtype would make a direct call's all True.
    G = to_undirected_graph(G, weight=PRESERVE)
    _refuse_self_loops(G)
    return algorithms.k_truss(G, k)
