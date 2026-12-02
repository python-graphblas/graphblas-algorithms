import itertools

from graphblas import binary, dtypes, unary

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes import _utils
from graphblas_algorithms.classes._utils import PRESERVE
from graphblas_algorithms.classes.digraph import to_graph

__all__ = ["edge_boundary", "node_boundary"]


def edge_boundary(G, nbunch1, nbunch2=None, data=False, keys=False, default=None):
    # TODO: handle multigraph
    is_multigraph = G.is_multigraph()
    if data is True:
        # NetworkX carries every edge attribute, under the input's own name.
        requested = PRESERVE
    elif not data:
        requested = None
    else:
        requested = data
    source = G
    G = to_graph(G, weight=requested)
    if data and G._weight is not None:
        if hasattr(source, "_adj"):
            # Called with a NetworkX graph, not through the dispatcher, which notes this itself.
            _utils.note_values(G, source, G._weight)
        # The values are yielded as they are, so they must come back from the matrix as given.
        if (reason := _utils.unexact(G, G._weight)) is not None:
            raise NotImplementedError(f"Edge attribute {G._weight!r} {reason}; networkx serves it")
    attribute = G._weight if data is True else requested
    # A graph with no values has none to yield: `data=True` gives an empty mapping per edge
    # and a named attribute the caller's default, as in NetworkX.
    reads_values = bool(is_multigraph or (data and G._weight is not None))
    v1 = G.set_to_vector(nbunch1, ignore_extra=True)
    v2 = G.set_to_vector(nbunch2, ignore_extra=True)
    result = algorithms.edge_boundary(G, v1, v2, is_weighted=reads_values)
    rows, cols, vals = result.to_coo(values=reads_values)
    # Python scalars: NetworkX rejects a numpy scalar in a result.
    id_to_key = G.id_to_key
    us = [id_to_key[row] for row in rows.tolist()]
    vs = [id_to_key[col] for col in cols.tolist()]
    values = None if vals is None else vals.tolist()
    if not data:
        it = zip(us, vs, strict=True)
    elif data is True:
        held = [{} for _ in us] if attribute is None else [{attribute: val} for val in values]
        it = zip(us, vs, held, strict=True)
    else:
        # A named attribute yields the value itself, not a mapping, and `default` for an edge
        # without it, as in NetworkX.
        held = [default] * len(us) if values is None else values
        if values is not None and (missing := _utils.missing(G, data)) is not None:
            present = unary.one[dtypes.BOOL](result).new()
            present(binary.pair(result & missing).new().S) << False
            flags = present.to_coo(rows=False, columns=False)[2].tolist()
            held = [value if has else default for value, has in zip(values, flags, strict=True)]
        it = zip(us, vs, held, strict=True)
    if is_multigraph:
        # Edge weights indicate number of times to repeat edges
        it = itertools.chain.from_iterable(
            itertools.starmap(itertools.repeat, zip(it, values, strict=True))
        )
    return it


def node_boundary(G, nbunch1, nbunch2=None):
    G = to_graph(G)
    v1 = G.set_to_vector(nbunch1, ignore_extra=True)
    if nbunch2 is not None:
        mask = G.set_to_vector(nbunch2, ignore_extra=True).S
    else:
        mask = None
    result = algorithms.node_boundary(G, v1, mask=mask)
    return G.vector_to_nodeset(result)
