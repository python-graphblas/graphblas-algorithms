"""Several nodes, edges or sets of nodes, given as something other than a list.

An iterator can be read once. Whoever looks into it first, such as a check of the nodes or a rule of
the dispatch, leaves nothing for the rest of the call, and an answer for nothing is no error.
"""

import inspect
import random
from collections.abc import Iterator
from functools import partial
from itertools import product

import networkx as nx
import pytest
from networkx.utils.backends import _registered_algorithms

from graphblas_algorithms.tests._approx import approx, comparable
from graphblas_algorithms.tests._dispatched import CALLS, call_args, dispatcher_functions

_PAIRS = [(0, 1), (0, 2)]
_LISTS = [[0, 2], _PAIRS, [{0, 1}, {2, 3, 4}]]
_KINDS = {
    "tuple": tuple,
    "set": set,
    "keys": lambda items: dict.fromkeys(items).keys(),
    "generator": lambda items: (item for item in items),
    "iterator": iter,
}
# These are one value, though NetworkX does not refuse a list; with one as `tol`, SciPy 1.18 crashes
_VALUES = {"default", "default_weight", "k", "tol", "weight"}


def _kinds(items):
    """`items`, a list, in each kind of collection; if they are sets, each of them too."""
    if not isinstance(items[0], set):
        yield from ((kind, partial(make, items)) for kind, make in _KINDS.items())
        return
    for (outer, make), (inner, of) in product(_KINDS.items(), {**_KINDS, "set": frozenset}.items()):
        if outer not in {"set", "keys"} or inner in {"set", "tuple"}:  # which can be hashed
            yield f"{outer} of {inner}", lambda make=make, of=of: make(map(of, items))


def _parameters(name):
    """The arguments of a call of `name` that may be lists, and the lists to try."""
    kind, args = CALLS[name]
    signature = inspect.signature(_registered_algorithms[name].orig_func)
    G, built = call_args(kind, args)
    bound = signature.bind(G, *built)
    bound.apply_defaults()
    _G, *given = bound.arguments.items()
    for parameter, value in given:
        if isinstance(value, list) and value:
            yield parameter, [value]
        elif parameter not in _VALUES and (value in (None, []) or type(value) is int):
            yield parameter, _LISTS


def _answer(name, parameter, value, *, weights=None, one_node=False, **backend):
    """What the call in `CALLS` returns with another `value`, or that it raises.

    With `one_node`, its other lists of nodes have one.
    """
    kind, args = CALLS[name]
    func = _registered_algorithms[name]
    G, built = call_args(kind, args)
    for graph in G if isinstance(G, list) else [G]:
        if kind != "plain":  # where some functions refuse a graph with data
            data = [(n, {"colour": "red", "community": 0, "size": n}) for n in graph]
            graph.add_nodes_from(data)
        if weights is not None:
            nx.set_edge_attributes(graph, weights, "weight")
    bound = inspect.signature(func.orig_func).bind(G, *built)
    if "seed" in bound.signature.parameters:
        bound.arguments["seed"] = random.Random(0)
    if weights is not None and "weight" in bound.signature.parameters:
        bound.arguments["weight"] = "weight"
    if one_node:
        for other, nodes in bound.arguments.items():
            if isinstance(nodes, list) and nodes and isinstance(nodes[0], int):
                bound.arguments[other] = nodes[:1]
    bound.arguments[parameter] = value
    try:
        return comparable(func(*bound.args, **bound.kwargs, **backend))
    except Exception as exc:
        return f"raised {type(exc).__name__}"


def _is_error(answer):
    return isinstance(answer, str)


@pytest.mark.parametrize("name", sorted(dispatcher_functions()))
def test_any_collection_is_as_good_as_a_list(name):
    """An error will do where NetworkX has no answer either, or not the one it has for the list."""
    for parameter, lists in _parameters(name):
        for items in lists:
            answers = [
                _answer(name, parameter, items, backend=b) for b in ("networkx", "graphblas")
            ]
            if any(map(_is_error, answers)):
                assert len(lists) > 1, name  # or a list is no way to call it
                continue
            for kind, make in _kinds(items):
                call = partial(_answer, name, parameter)
                in_order = [set(x) if isinstance(x, Iterator) else x for x in make()]
                got, expected = (call(x, backend="graphblas") for x in (make(), in_order))
                if got != approx(expected):
                    why = f"{name}({parameter}=), given a {kind}"
                    assert _is_error(got), why
                    theirs, for_list = (call(x, backend="networkx") for x in (make(), in_order))
                    assert _is_error(theirs) or theirs != approx(for_list), why


@pytest.mark.parametrize("name", sorted(dispatcher_functions()))
def test_an_iterator_is_whole_for_whoever_answers(name, backend_priority):
    """Whether a rule calls the nodes few or many, and if NetworkX has to answer after all.

    It does so for some functions if edges have the weight 0. From one source, NetworkX reads some
    lists once that it reads for each of several.
    """
    for (parameter, lists), weights, one_node in product(
        _parameters(name), [None, 0], [False, True]
    ):
        call = partial(_answer, name, parameter, weights=weights, one_node=one_node)
        for items in lists:
            for given in [items] if isinstance(items[0], set) else [items, items * 60]:
                expected = call(given, backend="networkx")
                if _is_error(expected) or call(iter(given), backend="networkx") != approx(expected):
                    continue  # NetworkX itself reads it twice
                with backend_priority("algos"), backend_priority("generators"):
                    got = call(iter(given))
                if got != approx(expected):
                    assert got == approx(call(given, backend="graphblas")), (name, parameter)
