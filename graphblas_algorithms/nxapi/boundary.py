from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._utils import PRESERVE
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import few_given, should_run

__all__ = ["edge_boundary", "node_boundary"]


@should_run(few_given("nbunch1"))
def edge_boundary(G, nbunch1, nbunch2=None, data=False, keys=False, default=None):
    if data is True:
        G = to_graph(G, weight=PRESERVE)  # every attribute, under the graph's own name
        attribute = G._weight
    else:
        # Any `data` but True and False names an attribute, None and 0 too
        attribute = None if data is False else data
        G = to_graph(G, weight=attribute)
    # A graph may still carry another attribute's values, if they are all 1
    has_values = attribute is not None and attribute == G._weight
    v1 = G.set_to_vector(nbunch1, ignore_extra=True)
    v2 = G.set_to_vector(nbunch2, ignore_extra=True)
    result = algorithms.edge_boundary(G, v1, v2, is_weighted=has_values)
    rows, cols, values = result.to_coo(values=has_values)
    # Python scalars: NetworkX rejects a numpy scalar in a result.
    id_to_key = G.id_to_key
    us = [id_to_key[row] for row in rows.tolist()]
    vs = [id_to_key[col] for col in cols.tolist()]
    values = None if values is None else values.tolist()
    if data is False:
        return zip(us, vs, strict=True)
    if data is True:
        held = [{attribute: val} for val in values] if has_values else [{} for _ in us]
        return zip(us, vs, held, strict=True)
    return zip(us, vs, values if has_values else [default] * len(us), strict=True)


@should_run(few_given("nbunch1"))
def node_boundary(G, nbunch1, nbunch2=None):
    G = to_graph(G)
    v1 = G.set_to_vector(nbunch1, ignore_extra=True)
    if nbunch2 is not None:
        mask = G.set_to_vector(nbunch2, ignore_extra=True).S
    else:
        mask = None
    result = algorithms.node_boundary(G, v1, mask=mask)
    return G.vector_to_nodeset(result)
