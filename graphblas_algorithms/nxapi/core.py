from numbers import Real

import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.core import _induced
from graphblas_algorithms.classes._utils import PRESERVE
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import can_run
from .exception import NetworkXNotImplemented

__all__ = ["core_number", "k_core", "k_corona", "k_crust", "k_shell", "k_truss", "onion_layers"]

# NetworkX's messages: core_number's (and so the subgraph names'), then onion_layers'.
_HAS_SELF_LOOPS = (
    "Input graph has self loops which is not permitted; "
    "Consider using G.remove_edges_from(nx.selfloop_edges(G))."
)
_CONTAINS_SELF_LOOPS = (
    "Input graph contains self loops which is not permitted; "
    "Consider using G.remove_edges_from(nx.selfloop_edges(G))."
)


def _refuse_self_loops(G, message=_HAS_SELF_LOOPS):
    if G.get_property("has_self_edges"):
        raise NetworkXNotImplemented(message)


def _by_node(G, values):
    """`values`, indexed by id, as a dict of Python ints in `G`'s node order."""
    key_to_id = G._key_to_id
    ids = np.fromiter(key_to_id.values(), np.int64, len(key_to_id))
    return dict(zip(key_to_id, values[ids].tolist(), strict=True))


@not_implemented_for("multigraph")
def core_number(G):
    G = to_graph(G)
    _refuse_self_loops(G)
    return _by_node(G, algorithms.core_number(G).to_dense(fill_value=0))


@not_implemented_for("multigraph")
@not_implemented_for("directed")
def onion_layers(G):
    G = to_undirected_graph(G)
    _refuse_self_loops(G, _CONTAINS_SELF_LOOPS)
    layer, order = algorithms.onion_layers(G)
    id_to_key = G.id_to_key
    return {
        id_to_key[i]: value for i, value in zip(order.tolist(), layer[order].tolist(), strict=True)
    }


def _own_core_numbers(bound):
    # A caller's dict may name nodes the graph lacks and miss some it has, which NetworkX meets
    # with its own errors node by node.
    if bound.get("core_number") is not None:
        return "a precomputed `core_number` is not read here; networkx serves it"
    return None


# NetworkX's test of a node `v`, with core numbers `c` and neighbors `adj[v]`, for each name.
_TESTS = {
    "k_core": lambda adj, v, k, c: c[v] >= k,
    "k_shell": lambda adj, v, k, c: c[v] == k,
    "k_crust": lambda adj, v, k, c: c[v] <= k,
    "k_corona": lambda adj, v, k, c: c[v] == k and k == sum(1 for w in adj[v] if c[w] >= k),
}


def _by_networkx_s_test(name, G, k):
    """The subgraph whose nodes pass NetworkX's own test against a `k` that is not a number.

    NetworkX compares each core number with `k` in Python, so a `k` such as a string raises
    its TypeError, a Decimal compares as a number, and a null graph compares nothing.
    """
    core = _by_node(G, algorithms.core_number(G).to_dense(fill_value=0))
    test = _TESTS[name]
    adj = _Neighbors(G) if name == "k_corona" else None
    keep = np.zeros(len(G), bool)
    key_to_id = G._key_to_id
    for v in core:
        if test(adj, v, k, core):
            keep[key_to_id[v]] = True
    return _induced(G, keep)


class _Neighbors:
    """`G[v]` for NetworkX's k-corona test: the keys of `v`'s successors, by id."""

    def __init__(self, G):
        self._key_to_id = G._key_to_id
        self._id_to_key = G.id_to_key
        self._indptr, self._indices, _values = G._A.to_csr()

    def __getitem__(self, v):
        i = self._key_to_id[v]
        return [
            self._id_to_key[j]
            for j in self._indices[self._indptr[i] : self._indptr[i + 1]].tolist()
        ]


def _max_of_nothing():
    try:
        return max(())
    except ValueError as exc:
        return exc


def _check_subgraph_call(G, k):
    """Raise what NetworkX raises before it builds a subgraph: a self-loop, then no default k."""
    _refuse_self_loops(G)
    if k is None and len(G) == 0:
        # NetworkX takes the default k as `max(core.values())`, over no values here.
        raise ValueError(*_max_of_nothing().args)


def _refuse_what_can_run_declines(core_number):
    # A direct call does not pass through `can_run`.
    if (reason := _own_core_numbers({"core_number": core_number})) is not None:
        raise NotImplementedError(reason)


@can_run(_own_core_numbers)
@not_implemented_for("multigraph")
def k_core(G, k=None, core_number=None):
    _refuse_what_can_run_declines(core_number)
    G = to_graph(G, weight=PRESERVE)
    _check_subgraph_call(G, k)
    if k is not None and not isinstance(k, Real):
        return _by_networkx_s_test("k_core", G, k)
    return algorithms.k_core(G, k)


@can_run(_own_core_numbers)
@not_implemented_for("multigraph")
def k_shell(G, k=None, core_number=None):
    _refuse_what_can_run_declines(core_number)
    G = to_graph(G, weight=PRESERVE)
    _check_subgraph_call(G, k)
    if k is not None and not isinstance(k, Real):
        return _by_networkx_s_test("k_shell", G, k)
    return algorithms.k_shell(G, k)


@can_run(_own_core_numbers)
@not_implemented_for("multigraph")
def k_crust(G, k=None, core_number=None):
    _refuse_what_can_run_declines(core_number)
    G = to_graph(G, weight=PRESERVE)
    _check_subgraph_call(G, k)
    if k is not None and not isinstance(k, Real):
        return _by_networkx_s_test("k_crust", G, k)
    return algorithms.k_crust(G, k)


@can_run(_own_core_numbers)
@not_implemented_for("multigraph")
def k_corona(G, k, core_number=None):
    _refuse_what_can_run_declines(core_number)
    G = to_graph(G, weight=PRESERVE)
    _check_subgraph_call(G, k)
    if k is not None and not isinstance(k, Real):
        return _by_networkx_s_test("k_corona", G, k)
    return algorithms.k_corona(G, k)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def k_truss(G, k):
    # A subgraph keeps its values; a boolean dtype would make a direct call's all True.
    G = to_undirected_graph(G, weight=PRESERVE)
    if G.get_property("has_self_edges"):
        # A k-truss is defined on simple graphs; the message is NetworkX's.
        raise NetworkXNotImplemented(
            "Input graph has self loops which is not permitted; "
            "Consider using G.remove_edges_from(nx.selfloop_edges(G))."
        )
    return algorithms.k_truss(G, k)
