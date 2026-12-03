from math import ceil, inf
from numbers import Number

import numpy as np
from graphblas import monoid, select, unary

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


# A bound on a walk's levels read here as NetworkX reads it: an int (a bool too), a float no
# wider than a double, or a numpy integer. Others, such as a str, Decimal, Fraction or long
# double, compare by rules of their own, so NetworkX reads them.
_LEVEL_BOUND_TYPES = (int, float, np.integer, np.float16, np.float32)


def level_bound(param):
    """A `can_run` hook that leaves to NetworkX a `param` of a type it reads by other rules."""

    def hook(bound):
        value = bound.get(param)
        if value is None or isinstance(value, _LEVEL_BOUND_TYPES):
            return None
        return f"a {param} of type {type(value).__name__} is left to networkx"

    return hook


def check_level_bound(param, value):
    """Raise what `level_bound(param)` declines; a direct call does not pass through `can_run`."""
    if (reason := level_bound(param)({param: value})) is not None:
        raise NotImplementedError(reason)


def can_run(hook):
    """Give the decorated wrapper `hook` as its rule in `Dispatcher.can_run`.

    `hook(bound)` gets the call's arguments by NetworkX's parameter names, defaults applied,
    before anything is converted, so a graph may be a NetworkX graph or one of this
    backend's. It returns the reason to decline the call, or None to serve it.
    """

    def decorator(func):
        func._can_run = hook
        return func

    return decorator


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


def _read_apart(G):
    """`(nan, posinf, neginf)`: whether some weight of `G` is NaN, +inf or -inf; cached on `G`.

    NetworkX's shortest-path walks meet these by comparisons that differ from the sums here. The
    conversion of an undirected graph adds a self-loop's weight in twice and takes it out once,
    so a loop of weight inf or -inf is NaN on the diagonal: such a NaN may be -inf.
    """

    def find():
        A = G._A
        if A.nvals == 0 or A.dtype.np_type.kind != "f":
            return False, False, False
        _, _, values = A.to_coo(rows=False, columns=False)
        nan = bool(np.isnan(values).any())
        neginf = bool(np.isneginf(values).any())
        if nan and not neginf and not G.is_directed():
            _, loops = A.diag().to_coo()
            neginf = bool(np.isnan(loops).any())
        return nan, bool(np.isposinf(values).any()), neginf

    return G._cacheit("read_apart", find)


def _relaxable(G):
    A = select.valuelt(G._A, inf).new(name="relaxable")
    return type(G)(A, key_to_id=G._key_to_id, weight=G._weight)


def _heaviest_finite(G):
    """The largest absolute value of `G`'s finite float weights, or 0.0; cached on `G`."""

    def find():
        A = G._A
        if A.nvals == 0 or A.dtype.np_type.kind != "f":
            return 0.0
        if not any(_read_apart(G)):
            least = A.reduce_scalar(monoid.min).get(0)
            return float(max(-least, A.reduce_scalar(monoid.max).get(0)))
        _, _, values = A.to_coo(rows=False, columns=False)
        values = np.abs(values[np.isfinite(values)])
        return float(values.max()) if values.size else 0.0

    return G._cacheit("heaviest_finite", find)


def _lightest_finite(G):
    """The least absolute value of `G`'s nonzero finite float weights, or inf; cached on `G`."""

    def find():
        A = G._A
        if A.nvals == 0 or A.dtype.np_type.kind != "f":
            return inf
        magnitudes = unary.abs(A).new(name="magnitudes")
        # NaN is not greater than zero; inf is the least only where nothing else is left.
        magnitudes << select.valuegt(magnitudes, 0)
        return float(magnitudes.reduce_scalar(monoid.min).get(inf))

    return G._cacheit("lightest_finite", find)


def check_float_sums(G, name):
    """Raise NotImplementedError where a sum of float weights may overflow or lose a weight.

    The lengths of Bellman-Ford and Floyd-Warshall are sums of float weights. A length is the
    sum of a walk: of at most `n` edges here, and of at most `n * n` in NetworkX's Bellman-Ford,
    which queues each node fewer than `n` times before it reports a negative cycle; its
    Floyd-Warshall adds two lengths of paths. So no length passes `n * n` times the heaviest
    finite weight, doubled; doubling covers the rounding of such sums below 7e7 nodes.

    Weights are left to NetworkX where that bound reaches the largest float. A sum past it is
    inf or -inf: NetworkX relaxes no edge to a length of inf, which here is a length; and a
    length at -inf falls no further, so a negative cycle may go unfound, here as in NetworkX,
    where finding it then follows the order it walks (as for a -inf weight).

    A sum also loses a weight under half a unit in its last place: 1e300 - 1 is 1e300. NetworkX
    relaxes no edge where the length through it does not fall, so its Bellman-Ford finds no
    negative cycle whose weight is lost, where the check here reads a negative self-loop from its
    weight; and which cycles a walk finds then follows the order it adds, in either algorithm. A
    weight of at least 2**-53 times the bound is never lost, so weights with a negative one are
    left to NetworkX where the lightest nonzero one is less. Without a negative weight, a lost
    weight gives a length within rounding of NetworkX's. Integer weights have their own bound
    (`checked_sum_type`). Each fact is cached on `G`.
    """
    n = G._A.nrows
    # A product past the largest float is inf, which reaches it
    bound = _heaviest_finite(G) * n * n * 2
    if bound >= np.finfo(float).max:
        raise NotImplementedError(
            f"{name} with weights whose sums may overflow is left to networkx"
        )
    if G.get_property("has_negative_edges+") and bound >= _lightest_finite(G) * 2**53:
        raise NotImplementedError(
            f"{name} with weights so far apart that a sum may lose one is left to networkx"
        )


def bellman_ford_graph(G, name):
    """`G` as NetworkX's Bellman-Ford walks it; NotImplementedError where the walks differ.

    NetworkX relaxes an edge only where the length through it is less than the length its head
    has, or than inf for a head not yet reached. Through a NaN or +inf weight it never is: NaN
    compares false, inf is not less than inf, and -inf plus inf is NaN. Such an edge gives no
    length and no predecessor, so it is dropped. A -inf weight is left to NetworkX: no length
    falls below -inf, so the check here for a negative cycle, lengths that still fall after
    `n - 1` rounds, misses cycles NetworkX finds; and whether NetworkX's own checks find one
    follows the order it walks, as a node's length stops falling once it is -inf. So is a
    self-loop of an undirected graph that may weigh -inf (`_read_apart`), and so are weights
    whose sums may pass the largest float or lose a weight (`check_float_sums`).
    """
    nan, posinf, neginf = _read_apart(G)
    if neginf:
        raise NotImplementedError(f"{name} with a -inf weight is left to networkx")
    check_float_sums(G, name)
    if not (nan or posinf):
        return G
    return G._cacheit("relaxable", _relaxable, G)


def check_dijkstra_weights(G, name):
    """Raise NotImplementedError where NetworkX's Dijkstra walks `G`'s weights its own way.

    NetworkX answers these names with Dijkstra, which takes no weight to be negative. Given a
    negative one, whether it raises "Contradictory paths found", and the lengths it gives when
    it does not, follow the order it pops its heap; and a NaN length compares false with every
    other, so which nodes get one, and which lengths a NaN hides, follow that order too. The
    lengths here are least sums over every walk. Both facts are cached on `G`.
    """
    if _read_apart(G)[0] or G.get_property("has_negative_edges+"):
        raise NotImplementedError(f"{name} with a negative or NaN weight is left to networkx")


def check_finite_weights(G, name):
    """Raise NotImplementedError for a NaN or infinite weight, which NetworkX reads its own way.

    Its Floyd-Warshall keeps a NaN entry, since no sum compares less, and gives a predecessor to
    an edge of weight inf but to no walk through one; its NumPy version adds -inf to the inf of
    a missing edge and so fills NaN. Its `average_shortest_path_length` by Bellman-Ford skips the
    pairs that NaN and inf edges leave apart, though its test for a graph in pieces counts them.
    """
    if any(_read_apart(G)):
        raise NotImplementedError(f"{name} with a NaN or infinite weight is left to networkx")
