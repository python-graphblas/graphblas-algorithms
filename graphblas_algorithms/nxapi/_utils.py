import math
from collections.abc import Sized
from contextlib import contextmanager
from functools import partial
from itertools import pairwise

import networkx as nx
import numpy as np
from graphblas import binary
from graphblas import io as gb_io
from graphblas import select
from networkx.utils import create_py_random_state

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms import exceptions
from graphblas_algorithms.algorithms._chunks import normalize_chunksize
from graphblas_algorithms.algorithms.components._labels import largest_piece
from graphblas_algorithms.classes.digraph import DiGraph
from graphblas_algorithms.classes.graph import Graph

from .exception import (
    NetworkXError,
    NetworkXNoPath,
    NetworkXPointlessConcept,
    NetworkXUnbounded,
    NodeNotFound,
    PowerIterationFailedConvergence,
)


@contextmanager
def networkx_errors(no_path=None, *, dijkstra=False):
    """Raise NetworkX's error where the library raises its own; also as a decorator.

    `no_path` is the text if there is no path, by default the library's. `dijkstra` is for a
    function that uses Dijkstra's algorithm in NetworkX, which has its own error for a negative
    cycle. As a decorator, it does not reach into a generator.
    """
    try:
        yield
    except exceptions.Unbounded as e:
        if dijkstra:
            raise ValueError("Contradictory paths found:", "negative weights?") from e
        raise NetworkXUnbounded(*e.args) from e
    except exceptions.NoPath as e:
        raise NetworkXNoPath(no_path or str(e)) from e
    except exceptions.PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e
    except exceptions.ConvergenceFailure as e:
        raise PowerIterationFailedConvergence(e.iterations) from e
    except exceptions.GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e


@contextmanager
def left_to_networkx(error):
    """Where the library raises `error`, let NetworkX give the answer it has for its own graphs."""
    try:
        yield
    except error as e:
        raise NotImplementedError(*e.args) from e


def all_pairs_lengths(G, chunksize, *, weighted, cutoff=None):
    """Yield `(node, lengths)` for each node, by `distances` with these options.

    `chunksize` is how many nodes to start from at a time, or the memory for the lengths they find.
    """
    n = len(G)
    row = largest_piece(G) * G._A.dtype.np_type.itemsize
    chunksize = normalize_chunksize(chunksize, row, n) or max(n, 1)
    if chunksize == 1:
        for node in G:
            yield node, G.vector_to_dict(
                algorithms.distance_from(G, [node], weighted=weighted, cutoff=cutoff)
            )
        return
    names = G.keys_by_id()
    everyone = list(G)
    for first in range(0, n, chunksize):
        nodes = everyone[first : first + chunksize]
        ends, ids, lengths = algorithms.distances(
            G, nodes, weighted=weighted, cutoff=cutoff
        ).to_csr()
        # Not `D[i, :]`: a call for each row takes longer than finding a short one
        for node, (start, stop) in zip(nodes, pairwise(ends.tolist()), strict=True):
            found = names[ids[start:stop]].tolist()
            yield node, dict(zip(found, lengths[start:stop].tolist(), strict=True))


def convert_only(name, G, edge_attrs=None, *, node_attrs=False):
    """Convert `G` for a call of `name` that reads less than NetworkX's declaration of it says.

    `edge_attrs` is `{attribute: the value of an edge without it}`, and `node_attrs` whether to keep
    the data of nodes. NetworkX remembers the conversion, and warns when it uses it again. A graph
    of this backend stays as it is.
    """
    if isinstance(G, Graph):
        return G
    from networkx.utils.backends import _restore_dispatchable  # private, and few functions need it

    return _restore_dispatchable(name)._convert_graph(
        "graphblas",
        G,
        edge_attrs=edge_attrs,
        node_attrs=None,
        preserve_edge_attrs=False,
        preserve_node_attrs=node_attrs,
        preserve_graph_attrs=False,
        graph_name="G",
        use_cache=nx.config.cache_converted_graphs,
        mutations=None,
    )


def direction_of(G, orientation):
    """What the library calls the `orientation` of NetworkX's walks along edges."""
    if not G.is_directed():
        return "out"
    try:
        return {None: "out", "original": "out", "reverse": "in", "ignore": "both"}[orientation]
    except KeyError:
        raise NetworkXError("invalid orientation argument.") from None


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


def should_run(hook):
    """Give the decorated wrapper `hook` as its rule in `Dispatcher.should_run`.

    `hook(bound)` gets the arguments as `can_run`'s hook does. It returns why a conversion would
    cost more than it saves, which leaves the call to NetworkX, or None to serve it. Serving can
    lose a conversion, which is then kept, and more on graphs where NetworkX's search is faster.
    What declining can lose should be no more than a few conversions, so a search that can go on for
    long is served. So is a call for which NetworkX's version raises and ours does not.
    """

    def decorator(func):
        func._should_run = hook
        return func

    return decorator


def unsupported(*parameters):
    """`can_run` with a rule to decline any value of `parameters` other than None."""

    def hook(bound):
        for name in parameters:
            if bound.get(name) is not None:
                return f"`{name}` is not supported"
        return None

    return can_run(hook)


def undirected_only(bound):
    """The `can_run` rule of a function that NetworkX has for directed graphs too."""
    return "directed graphs are not supported" if bound["G"].is_directed() else None


def changes_no_copy(bound):
    """The `can_run` rule of a function that changes the graph itself, unless `copy` is true."""
    if bound.get("copy") or isinstance(bound["G"], Graph):
        return None
    return "only a converted copy would be changed"


def needs_positive_weights(bound, *, zero=False):
    """Decline a call whose weights are no resistances: NetworkX also has numbers for negative ones.

    `zero` is whether a 0 may be there. It may in a graph of this backend. An edge of strength 0 is
    as no edge, but NetworkX has numbers for its own graphs even if that disconnects them.
    """
    G, weight = bound["G"], bound["weight"]
    if weight is None or isinstance(G, Graph) and G._weight != weight:
        return None
    if isinstance(G, Graph):
        weights = G._A.to_coo(rows=False, columns=False)[2].tolist()
        zero = True
    else:
        weights = [data.get(weight, 1) for *_, data in G.edges(data=True)]
    try:
        usable = all(0 < w < math.inf or zero and w == 0 for w in weights)
    except TypeError:  # complex numbers have no order
        usable = False
    return None if usable else "the weights must be positive and finite"


def weights_of_0(bound):
    """The `should_run` rule where an edge of weight 0 is one for NetworkX and none here, or back.

    Some of its functions read the "weight" of an edge without a `weight` argument.
    """
    weight = bound.get("weight", "weight")
    if weight is not None and any(w == 0 for *_, w in bound["G"].edges(data=weight)):
        return "NetworkX may have another answer if an edge has the weight 0"
    return None


def without_zeros(G):
    """`G` without its edges of weight 0, which carry nothing if weights are strengths."""
    if G._weight is None:
        return G
    return G._of(select.valuene(G._A, 0).new(), G._weight, G._key_to_id)


def draw_seed(seed):
    """A seed for the library, from `seed` as NetworkX takes it: None reads Python's `random`."""
    # On Windows, a `RandomState` draws integers of 32 bits with a sign
    return create_py_random_state(seed).randrange(2**31)


def only_degrees(bound):
    """The `should_run` rule of a function that reads nothing but the nodes' degrees."""
    return "NetworkX has the degrees at hand, as the lengths of dicts"


def no_other_edges(bound):
    """The `should_run` rule of a function that reads no edges but those between its arguments."""
    return "NetworkX reads no edges but those between the nodes it is given"


def data_at_hand(bound):
    """The `should_run` rule of a function that only looks up the graph's data."""
    return "NetworkX reads the data where it is"


def one_pass(bound):
    """The `should_run` rule of a function that reads each edge about once."""
    return "NetworkX reads each edge about once, faster than the graph is converted"


def one_search(bound):
    """The `should_run` rule of a function that searches the graph once."""
    return "NetworkX searches a graph once faster than the graph is converted"


_FEW_NODES = 1000


def few_nodes(bound):
    """The `should_run` rule of a function that searches the graph once and reads no weights.

    With 1000 nodes of 3 edges each, NetworkX finishes most of these searches before the graph is
    converted. Later calls gain little: breadth-first searches and components are faster in NetworkX
    even then, and for the others it takes less than 1 ms. The most to lose is a depth-first search
    of a very dense graph: some 30 ms with 125 edges a node.
    """
    if len(bound["G"]) < _FEW_NODES:
        return f"NetworkX searches fewer than {_FEW_NODES} nodes faster than the graph is converted"
    return None


def not_one_pair(bound):
    """The `should_run` rule of a function that can be asked for the path between two nodes."""
    if bound.get("source") is not None and bound.get("target") is not None:
        return "NetworkX finds one path faster than the graph is converted"
    return None


def few_given(name, most=100):
    """The `should_run` rule of a function that reads only the edges of the nodes it is given.

    `name` is the parameter for the nodes. With 100 of them NetworkX took less time than a
    conversion, even where they had the most edges. Of pairs of nodes, 10 are few: many of them can
    have the same node, whose edges are read for each.
    """

    def hook(bound):
        given = bound.get(name)
        if isinstance(given, Sized) and len(given) <= most:
            return "NetworkX reads only the edges of the few nodes it is given"
        return None

    return hook


def few_steps(name):
    """The `should_run` rule of a search that ends after as many steps as `name` says."""

    def hook(bound):
        steps = bound.get(name)
        if steps is not None and steps <= 2:
            return "NetworkX finds what is so near faster than the graph is converted"
        return few_nodes(bound)

    return hook


def often_stops_early(bound):
    """The `should_run` rule of a question to which NetworkX soon finds that the answer is no."""
    return "NetworkX reads each edge about once, and few of them where the answer is no"


def no_data_to_lose(bound, *, edges=True, nodes=True):
    """The `can_run` rule where the result keeps the graphs' data and NetworkX does not say so.

    NetworkX then converts a graph without its data, so what is lost could not be seen later.
    `edges` and `nodes` say whose data the result keeps, but does not get.
    """
    for G in bound.values():
        if isinstance(G, nx.Graph) and (
            (edges and any(data for *_edge, data in G.edges(data=True)))
            or (nodes and any(data for _node, data in G.nodes(data=True)))
        ):
            return "NetworkX does not hand over the edge weights or node data that the result keeps"
    return None


no_node_data = partial(no_data_to_lose, edges=False)


def adds_bare_edges(bound):
    """The `should_run` rule of a function that adds edges to `G` and keeps its edges' data."""
    if any(data for _, _, data in bound["G"].edges(data=True)):
        return "the edges it adds would get a weight of 1, where NetworkX gives them no data"
    return None


def undeclared_weight(bound):
    """The `can_run` rule of a function that reads `weight` in NetworkX without declaring it.

    A NetworkX graph loses such weights when it is converted. One of our graphs has its own.
    """
    G = bound["G"]
    if not isinstance(G, Graph) and any(w != 1 for *_, w in G.edges(data="weight", default=1)):
        return "NetworkX does not pass the weights of this graph to a backend"
    return None


def writable(values):
    """The array `values`, or a copy if it is read-only, as GraphBLAS gives equal values."""
    return np.require(values, requirements="W")


def to_scipy(A):
    """The Matrix `A` as a SciPy CSR array that the caller can write to."""
    rv = gb_io.to_scipy_sparse(A)
    rv.data = writable(rv.data)
    return rv


def check_nodelist(G, nodelist):
    """Refuse what NetworkX's `to_scipy_sparse_array` refuses, in the order it checks."""
    if len(G) == 0:
        raise NetworkXError("Graph has no nodes or edges")
    if nodelist is None:
        return
    if len(nodelist) == 0:
        raise NetworkXError("nodelist has no nodes")
    try:  # `node in G` for each would add a fifth or more to the time of the call
        absent = [node for node in nodelist if node not in G._key_to_id]
    except TypeError:  # unhashable
        absent = [node for node in nodelist if node not in G]
    if absent:
        raise NetworkXError(f"Node {absent[0]} in nodelist is not in G")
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


def in_graph(G, nodes):
    """The ids of the `nodes` that `G` has, and their places among `nodes`."""
    ids = np.array([G._key_to_id.get(node, -1) for node in nodes], np.int64)
    [places] = np.nonzero(ids >= 0)
    return ids[places], places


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


def check_node(G, node):
    """Raise as NetworkX's `G.neighbors` does if `G` does not have `node`."""
    # The mapping, not `G`, so that an unhashable node raises TypeError, as in NetworkX.
    if node not in G._key_to_id:
        kind = "digraph" if G.is_directed() else "graph"
        raise NetworkXError(f"The node {node} is not in the {kind}.")


def check_ends(G, source, target):
    """Raise as NetworkX does for one path if `G` does not have one of its ends."""
    for kind, node in (("Source", source), ("Target", target)):
        if node not in G:
            raise NodeNotFound(f"{kind} {node} is not in G")


def class_to_make(create_using):
    """`Graph` or `DiGraph`, whichever a function that makes a graph is asked for."""
    if create_using is None or create_using in (nx.Graph, Graph):
        return Graph
    if create_using in (nx.DiGraph, DiGraph):
        return DiGraph
    raise NotImplementedError(
        f"Pass the class `nx.Graph` or `nx.DiGraph` as `create_using`, not {create_using!r}. There "
        "are no multigraphs here, and a graph that is given cannot be filled"
    )


def make_graph(constructor, source, target, values, *, weight, **kwargs):
    """Call `Graph.from_coo` or its like, where the last of several equal edges counts.

    `values` are those of the edge attribute `weight`; if they are None, the edges have no data.
    """
    if values is not None:
        if weight is None:
            raise NotImplementedError("Pass the name of the edge attribute, not None")
        kwargs.update(values=values, weight=weight, dup_op=binary.second)
    labels = kwargs.get("id_to_key")
    if labels is not None and any(label is None for label in labels):
        raise ValueError("None cannot be a node")
    try:
        return constructor(source, target, **kwargs)
    except (TypeError, ValueError) as exc:
        # A label that is missing, or a value that is not a number: NetworkX may take them.
        raise NotImplementedError(str(exc)) from exc
