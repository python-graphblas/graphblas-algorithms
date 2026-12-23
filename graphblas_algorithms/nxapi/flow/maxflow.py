from itertools import pairwise

import numpy as np
from graphblas import binary, monoid

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.exceptions import Unbounded

from .._utils import can_run, convert_only
from ..exception import NetworkXError, NetworkXUnbounded

__all__ = ["maximum_flow", "maximum_flow_value", "minimum_cut", "minimum_cut_value"]


def _only_the_algorithm(bound):
    """Every `flow_func` of NetworkX's finds the same value; what else one can do is not here."""
    flow_func = bound.get("flow_func")
    if not callable(flow_func):
        return None  # the default, or an error
    from networkx.algorithms import flow

    if flow_func not in {
        flow.boykov_kolmogorov,
        flow.dinitz,
        flow.edmonds_karp,
        flow.preflow_push,
        flow.shortest_augmenting_path,
    }:
        return "`flow_func` must be a function of NetworkX's"
    if options := bound.get("kwargs"):
        return f"`{next(iter(options))}` is not supported"
    return None


@can_run(_only_the_algorithm)
def maximum_flow(flowG, _s, _t, capacity="capacity", flow_func=None, **kwargs):
    _check_options(flow_func, kwargs)
    G = convert_only("maximum_flow", flowG, {capacity: np.inf})
    value, flow = _solve(algorithms.maximum_flow, G, _s, _t, capacity)
    # 0 for each other edge. Integers, also if a capacity is inf and so all of them are floats
    flow = monoid.plus(binary.second[int](G._A, 0) | flow).new()
    names = G.keys_by_id()
    ends, ids, amounts = flow.to_csr()
    heads, amounts = names[ids].tolist(), amounts.tolist()
    rows = zip(names.tolist(), pairwise(ends.tolist()), strict=True)
    return value, {u: dict(zip(heads[i:j], amounts[i:j], strict=True)) for u, (i, j) in rows}


@can_run(_only_the_algorithm)
def maximum_flow_value(flowG, _s, _t, capacity="capacity", flow_func=None, **kwargs):
    _check_options(flow_func, kwargs)
    G = convert_only("maximum_flow_value", flowG, {capacity: np.inf})
    return _solve(algorithms.maximum_flow, G, _s, _t, capacity).value


@can_run(_only_the_algorithm)
def minimum_cut(flowG, _s, _t, capacity="capacity", flow_func=None, **kwargs):
    _check_options(flow_func, kwargs)
    G = convert_only("minimum_cut", flowG, {capacity: np.inf})
    value, source_side = _solve(algorithms.minimum_cut, G, _s, _t, capacity)
    source_side = G.vector_to_set(source_side)
    return value, (source_side, set(G) - source_side)


@can_run(_only_the_algorithm)
def minimum_cut_value(flowG, _s, _t, capacity="capacity", flow_func=None, **kwargs):
    _check_options(flow_func, kwargs)
    G = convert_only("minimum_cut_value", flowG, {capacity: np.inf})
    return _solve(algorithms.maximum_flow, G, _s, _t, capacity).value


def _check_options(flow_func, options):
    if flow_func is None and options:
        raise NetworkXError(
            "You have to explicitly set a flow_func if you need to pass parameters via kwargs."
        )
    if flow_func is not None and not callable(flow_func):
        raise NetworkXError("flow_func has to be callable.")
    reason = _only_the_algorithm({"flow_func": flow_func, "kwargs": options})
    if reason is not None:  # only for a call that did not go through NetworkX
        raise NotImplementedError(reason)


def _solve(func, G, source, target, capacity):
    for node in (source, target):
        if node not in G:
            raise NetworkXError(f"node {node} not in graph")
    if source == target:
        raise NetworkXError("source and sink are the same node")
    has_capacity = capacity is not None and G._weight == capacity
    named = G._weight
    if not has_capacity:
        # To NetworkX, an edge without the attribute has no limit
        G = G._of(binary.second(G._A, np.inf).new(float), "capacity", G._key_to_id)
    try:
        return func(G, source, target)
    except Unbounded as e:
        message = "Infinite capacity path, flow unbounded above."
        if not has_capacity:
            message += f" The edges have no attribute {capacity!r}, which makes them infinite"
            if named is not None:
                message += f". They have {named!r}: pass that as `capacity`"
        raise NetworkXUnbounded(message) from e
