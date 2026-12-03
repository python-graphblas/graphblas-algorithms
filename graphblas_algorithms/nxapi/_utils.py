from collections.abc import Iterator
from math import ceil
from numbers import Number

from .exception import NetworkXError

try:
    from itertools import pairwise  # Added in Python 3.10
except ImportError:

    def pairwise(it):
        it = iter(it)
        for prev in it:
            for cur in it:
                yield (prev, cur)
                prev = cur


BYTES_UNITS = {
    "": 1,
    "b": 1,
    "kb": 1000,
    "mb": 1000**2,
    "gb": 1000**3,
    "tb": 1000**4,
    "pb": 1000**5,
    "eb": 1000**6,
    "zb": 1000**7,
    "kib": 1024,
    "mib": 1024**2,
    "gib": 1024**3,
    "tib": 1024**4,
    "pib": 1024**5,
    "eib": 1024**6,
    "zib": 1024**7,
}


def normalize_chunksize(chunksize, itemsize=1, N=None):
    if chunksize is None:
        return None
    if not itemsize or N == 0:
        # Nothing to split: callers pass `len(G) * itemsize`, zero for a graph with no nodes.
        return None
    if isinstance(chunksize, Number):
        rv = int(chunksize)
        if rv <= 0 or N is not None and rv >= N:
            return None
        return rv
    if not isinstance(chunksize, str):
        raise TypeError(f"chunksize must be a number or a string; got {type(chunksize)}")
    chunkstring = chunksize.replace(" ", "").replace("_", "").lower()
    if not chunkstring or chunkstring == "all":
        return None
    for i, c in enumerate(reversed(chunkstring)):
        if c.isdigit():
            index = len(chunkstring) - i
            break
    else:
        chunkstring = f"1{chunkstring}"
        index = 1

    prefix = chunkstring[:index]
    suffix = chunkstring[index:]

    try:
        number = float(prefix)
    except ValueError as exc:
        raise ValueError(
            f"Bad chunksize: {chunksize!r}. Could not interpret {prefix!r} as a number."
        ) from exc

    if suffix in {"chunk", "chunks"}:
        if number <= 1:
            return None
        if N is None:
            raise TypeError(
                f"N argument is required to determine chunksize to split into {int(number)} chunks"
            )
        rv = ceil(N / number)
    else:
        scale = BYTES_UNITS.get(suffix)
        if scale is None:
            raise ValueError(
                f"Bad chunksize: {chunksize!r}. Could not interpret {suffix!r} as a bytes unit."
            )
        number *= scale
        if chunkstring[-1] == "b":
            number = max(1, number / itemsize)
        rv = int(round(number))
    if rv <= 0 or N is not None and rv >= N:
        return None
    return rv


def partition(chunksize, L, *, evenly=True):
    """Partition a list into chunks"""
    N = len(L)
    if N == 0:
        return
    chunksize = int(chunksize)
    if chunksize <= 0 or chunksize >= N:
        yield L
        return
    if chunksize == 1:
        yield from L
        return
    if evenly:
        k = ceil(len(L) / chunksize)
        if k * chunksize != N:
            yield from split_evenly(k, L)
            return
    for start, stop in pairwise(range(0, N + chunksize, chunksize)):
        yield L[start:stop]


def split_evenly(k, L):
    """Split a list into approximately-equal parts"""
    N = len(L)
    if N == 0:
        return
    k = int(k)
    if k <= 1:
        yield L
        return
    start = 0
    for i in range(1, k):
        stop = (N * i + k - 1) // k
        if stop != start:
            yield L[start:stop]
            start = stop
    if stop != N:
        yield L[stop:]


def can_run(*hooks):
    """Give the decorated wrapper `hooks` as its rule in `Dispatcher.can_run`.

    Each `hook(bound)` gets the call's arguments by NetworkX's parameter names, defaults
    applied, before anything is converted, so a graph may be a NetworkX graph or one of this
    backend's. It returns the reason to decline the call, or None to serve it; the first
    reason declines.
    """
    if len(hooks) == 1:
        [hook] = hooks
    else:

        def hook(bound):
            for rule in hooks:
                if (reason := rule(bound)) is not None:
                    return reason
            return None

    def decorator(func):
        func._can_run = hook
        return func

    return decorator


def reads_node_attribute(func):
    """Mark the decorated wrapper as one that answers from a node attribute.

    NetworkX asks the conversion for the attribute the call names (`node_attrs`), and the
    conversion carries it only for a wrapper marked so (`interface._with_node_attribute`).
    """
    func._reads_node_attribute = True
    return func


def iterators_read_before_sums(name, *parameters):
    """A rule declining a weighted call that passes a one-shot iterator in `parameters`.

    The wrapper reads these node arguments before its kernel can find that 64-bit sums of
    integer weights could overflow and raise IntegerOverflowError. NetworkX then answers with
    the arguments it was given, and would get such an iterator already spent: a wrong answer,
    with no error. Unweighted sums count edges or nodes, which cannot reach 2**63.
    """

    def rule(bound):
        if bound.get("weight") is None:
            return None
        for parameter in parameters:
            if isinstance(bound.get(parameter), Iterator):
                return (
                    f"{name} with `weight` reads an iterator `{parameter}` before it can find that "
                    "a sum would overflow, and NetworkX would then get it spent; networkx serves it"
                )
        return None

    return rule


def check_nodelist(G, nodelist, *, null_graph=True):
    """Refuse what NetworkX's `to_scipy_sparse_array` refuses, in the order it checks.

    The null graph (unless `null_graph` is False), an empty nodelist, a node `G` does not
    have, a repeated node. Each would otherwise give a matrix where NetworkX raises: a repeated
    id is a legal index, and an absent one fails below the wrapper with a bare KeyError.
    """
    if null_graph and len(G) == 0:
        raise NetworkXError("Graph has no nodes or edges")
    if nodelist is None:
        return
    if len(nodelist) == 0:
        raise NetworkXError("nodelist has no nodes")
    key_to_id = G._key_to_id
    for node in nodelist:
        try:
            present = node in key_to_id
        except TypeError:  # unhashable
            present = False
        if not present:
            raise NetworkXError(f"Node {node} in nodelist is not in G")
    if len(set(nodelist)) != len(nodelist):
        raise NetworkXError("nodelist contains duplicates.")


def check_dense_nodelist(G, nodelist):
    """Refuse what NetworkX's `to_numpy_array` refuses: absent nodes, then a repeated one."""
    if nodelist is None:
        return
    nodeset = set(nodelist)
    if missing := {node for node in nodeset if node not in G._key_to_id}:
        raise NetworkXError(f"Nodes {missing} in nodelist is not in G")
    if len(nodeset) < len(nodelist):
        raise NetworkXError("nodelist contains duplicates.")


def nbunch_keys(G, nbunch, *, unique=False):
    """The members of `nbunch` that `G` has, by NetworkX's `nbunch_iter` rules; None for None.

    A member `G` does not have is skipped. A non-iterable that is not a node, and an unhashable
    member, raise NetworkXError. A string is a sequence of characters. With `unique`, a
    repeated member is kept once, where it first appears.
    """
    if nbunch is None:
        return None
    if nbunch in G:
        return [nbunch]
    try:
        iterator = iter(nbunch)
    except TypeError:
        raise NetworkXError(f"Node {nbunch} is not in the graph.") from None
    key_to_id = G._key_to_id
    keys = []
    for node in iterator:
        try:
            present = node in key_to_id
        except TypeError:
            raise NetworkXError(f"Node {node} in sequence nbunch is not a valid node.") from None
        if present:
            keys.append(node)
    return list(dict.fromkeys(keys)) if unique else keys
