"""Keep the backend info in ``_nx_graphblas/__init__.py`` in step with the dispatcher.

Run ``python _nx_graphblas/__init__.py``, or ``make plugin-info``, after adding or removing
an algorithm. The generated blocks are delimited by ``BEGIN:``/``END:`` comments.
"""

import inspect
from pathlib import Path

# Backend protocol hooks on the Dispatcher; not algorithms.
_BACKEND_METHODS = {"convert_from_nx", "convert_to_nx", "on_start_tests", "can_run", "should_run"}

# NetworkX parameters newer than its oldest supported release. Absent from that release's
# signatures, they would count as extra there and not elsewhere, so the generated file would
# depend on which NetworkX ran the generator.
_NOT_EXTRA = {
    ("adjacency_matrix", "format"),
    ("closeness_centrality", "sp"),
    ("hits", "method"),
}

# Dispatched names newer than the oldest supported NetworkX, with the release that added each.
# The generated files list them on every version, so they do not depend on which NetworkX ran
# the generators; an older NetworkX never asks this backend for a name it does not have.
_ADDED_IN = {
    "is_cover": "3.7",
    "overlapping_modularity": "3.7",
}

# Docs for parameters beyond NetworkX's signature, keyed by ("function", "parameter") or by
# "parameter" alone; the specific key wins. The generator appends the live default.
_PARAM_DOCS = {
    ("betweenness_centrality", "chunksize"): (
        "chunksize : int or str, optional",
        (
            'Sources walked together, as a count or a memory budget such as "1 GiB" (about 64 '
            "bytes a node per source); a wider batch is faster and holds more memory."
        ),
    ),
    ("betweenness_centrality_subset", "chunksize"): (
        "chunksize : int or str, optional",
        (
            'Sources walked together, as a count or a memory budget such as "1 GiB" (about 64 '
            "bytes a node per source); a wider batch is faster and holds more memory."
        ),
    ),
    ("edge_betweenness_centrality", "chunksize"): (
        "chunksize : int or str, optional",
        (
            'Sources walked together, as a count or a memory budget such as "1 GiB" (about 128 '
            "bytes a node per source); a wider batch is faster and holds more memory."
        ),
    ),
    ("edge_betweenness_centrality_subset", "chunksize"): (
        "chunksize : int or str, optional",
        (
            'Sources walked together, as a count or a memory budget such as "1 GiB" (about 160 '
            "bytes a node per source); a wider batch is faster and holds more memory."
        ),
    ),
    "chunksize": (
        "chunksize : int or str, optional",
        "Split the computation into chunks; may specify size as string or number of rows.",
    ),
}

# NetworkX adds integer weights as Python integers; here they are 64-bit (`checked_sum_type`).
# Past these bounds the kernels raise IntegerOverflowError, which NetworkX's dispatcher takes as
# NotImplementedError, so it tries the next backend: NetworkX itself for a NetworkX graph.
_PATH_OVERFLOW = (
    "Integer weights are left to NetworkX where the number of nodes times the heaviest absolute\n"
    "weight reaches 2**62, as a length could then pass 2**63."
)
_SUM_OVERFLOW = (
    "Integer weights are left to NetworkX where their absolute values sum to 2**63 or more"
)
_NEGATIVE_EDGES = (
    "Lengths are Bellman-Ford's, so a negative edge without a negative cycle is answered where\n"
    'NetworkX\'s Dijkstra raises "Contradictory paths found".'
)

# The Wiener index and its relatives sum lengths, or terms of them, over each node's targets.
_LENGTH_SUM_OVERFLOW = (
    "Integer weights are left to NetworkX where the number of nodes times the heaviest absolute\n"
    "weight reaches 2**62, or where the sum over one node's targets could reach 2**63."
)

_ECCENTRICITY_BOUNDS = (
    "`usebounds` bounds the eccentricities on an undirected graph whose lengths are integers;\n"
    "elsewhere every one is computed. The null graph is left to NetworkX.\n"
    + _NEGATIVE_EDGES
    + "\n"
    + _PATH_OVERFLOW
)

_CORE_SUBGRAPH = (
    "A precomputed `core_number`, or a `k` that is not a real number, is left to NetworkX."
)

# The degree assortativity names add weights into weighted degrees.
_DEGREE_OVERFLOW = (
    "Integer weights are left to NetworkX where a weighted degree could reach 2**63: where the\n"
    "absolute values one node adds (a self-loop's twice) sum to that."
)
_NEIGHBOR_DEGREE_WEIGHTS = (
    "Complex weights are left to NetworkX. Float weights are added in another order than\n"
    "NetworkX's, so a value may differ from NetworkX's in its last bits. Integer weights are\n"
    "left to NetworkX where a node's weighted degree, or its sum of each weight times the\n"
    "neighbor's degree, could reach 2**63 (by the sum of the absolute values it adds)."
)
_DEGREES_AS_KEYS = (
    'On a directed graph, an `x` or `y` other than "in" or "out" is left to NetworkX, as are\n'
    "complex weights and float weights whose sums FP64 could round: the weighted degrees are\n"
    "keys, so the weights must all be multiples of one power of two whose sums stay below\n"
    "2**52 of it, so that each weighted degree is NetworkX's, bit for bit.\n" + _DEGREE_OVERFLOW
)
_DEGREE_TYPES = (
    "A weighted degree is an int where the weights are all integers, and a float where any is\n"
    "a float; NetworkX adds up an int for a node whose own weights are all integers, or that\n"
    "has none, so there an equal float stands for its int.\n"
)
_DEGREES_AS_FLOATS = (
    'On a directed graph, an `x` or `y` other than "in" or "out" is left to NetworkX, as are\n'
    "complex weights. Float weights are added in another order than NetworkX's, so a weighted\n"
    "degree may differ from NetworkX's in its last bits.\n" + _DEGREE_OVERFLOW
)

_NODE_ATTRIBUTE = (
    "The values are read from the graph as NetworkX's mixing reads them, a node without the\n"
    "attribute as None, and values a dict takes as one key are one value. Left to NetworkX:\n"
    "a graph class with its own `adjacency` or `nodes`, an `attribute` that is None,\n"
    "callable or unhashable, and values no dict can key."
)

_COMMUNITY = (
    "The triples come in NetworkX's order. A node without the community raises\n"
    "NetworkXAlgorithmError when the pair that looks it up is reached, as there. Left to\n"
    "NetworkX: a `community` that is None, callable or unhashable; communities other than\n"
    "ints, floats, complex numbers, strings, bytes, None and tuples or frozensets of them,\n"
    "numpy's values among them; a graph class with its own `adjacency` or `nodes`; and a\n"
    "first failing pair with two or more common neighbors without the community, of which\n"
    "NetworkX names the first in its sets' order (with every non-edge, a node with a community\n"
    "and two or more neighbors without one)."
)

# Prose NetworkX shows under a function's documentation, for behaviour its docstring does not
# describe.
_ADDITIONAL_DOCS = {
    "all_pairs_bellman_ford_path_length": _PATH_OVERFLOW,
    "average_shortest_path_length": (
        'A `method` other than None, "unweighted", "dijkstra" and "bellman-ford" is left to\n'
        'NetworkX. Lengths are Bellman-Ford\'s, with `method="dijkstra"` too, so a negative edge\n'
        "without a negative cycle is answered where NetworkX's Dijkstra raises\n"
        '"Contradictory paths found".'
    ),
    "attribute_assortativity_coefficient": (
        "Taken from the counted value pairs in float64; within rounding of NetworkX's.\n"
        + _NODE_ATTRIBUTE
    ),
    "attribute_mixing_dict": (
        "The keys come in another order than NetworkX's, which follows each node's adjacency.\n"
        + _NODE_ATTRIBUTE
    ),
    "attribute_mixing_matrix": (
        "Without `mapping`, NetworkX's numbering of the values is arbitrary; here they are\n"
        "numbered in the order nodes first hold them, None for a missing value last.\n"
        + _NODE_ATTRIBUTE
    ),
    "average_degree_connectivity": _NEIGHBOR_DEGREE_WEIGHTS
    + "\nWith `weight`, an iterator `nodes` is left to NetworkX.",
    "average_neighbor_degree": "`nodes` one node, which raises in NetworkX, is left to it.\n"
    + _NEIGHBOR_DEGREE_WEIGHTS,
    "bellman_ford_path": _PATH_OVERFLOW,
    "bellman_ford_path_length": _PATH_OVERFLOW,
    "betweenness_centrality": (
        "Unweighted: a call with `weight`, or with `k` short of every node, is left to NetworkX."
    ),
    "betweenness_centrality_subset": "Unweighted: a call with `weight` is left to NetworkX.",
    "bfs_edges": (
        "A breadth-first tree that may differ from NetworkX's, as may the order: a node's parent\n"
        "is its neighbor on the level above first in node order, and each level comes by parent,\n"
        "then child, in node order. `sort_neighbors` is left to NetworkX."
    ),
    "bfs_successors": (
        "The children in `bfs_edges`'s tree, which may differ from NetworkX's, as may the order.\n"
        "`sort_neighbors` is left to NetworkX."
    ),
    "center": _ECCENTRICITY_BOUNDS,
    "closeness_centrality": _NEGATIVE_EDGES,
    "cn_soundarajan_hopcroft": _COMMUNITY,
    "common_neighbor_centrality": (
        "An `alpha` other than a Python int or float, unless it equals 1, is left to NetworkX."
    ),
    "cut_size": _SUM_OVERFLOW + ".\nWith `weight`, an iterator `S` or `T` is left to NetworkX.",
    "degree_assortativity_coefficient": (
        "`nodes` one node, or an iterator, which NetworkX reads twice, is left to NetworkX.\n"
        "The coefficient is taken from the counts of degree pairs in closed form, not from\n"
        "NetworkX's dense matrix, so it may differ from NetworkX's in its last bits. Where every\n"
        "x-degree, or every y-degree, is the same it is nan, where NetworkX's 0 / 0 may round to\n"
        "an infinity; where integer weighted degrees pass 2**31, NetworkX squares them in 64-bit\n"
        "integers, which wrap, and here it is Pearson's r of the pairs, as\n"
        "`degree_pearson_correlation_coefficient` gives.\n" + _DEGREES_AS_FLOATS
    ),
    "degree_mixing_dict": (
        "The keys come in increasing order of degree, not in the order NetworkX meets them.\n"
        + _DEGREE_TYPES
        + _DEGREES_AS_KEYS
    ),
    "degree_mixing_matrix": (
        "Without `mapping`, the degrees are numbered in increasing order; NetworkX numbers\n"
        "them in the order a Python set of them iterates, which it documents as arbitrary.\n"
        + _DEGREES_AS_KEYS
    ),
    "degree_pearson_correlation_coefficient": (
        "SciPy's `pearsonr` of the same pairs in another order, so the value may differ from\n"
        "NetworkX's in its last bits; past 2**24 stored edges it is taken from the counts of\n"
        "degree pairs.\n"
        + _DEGREES_AS_FLOATS
        + "\nWith `weight`, an iterator `nodes` is left to NetworkX."
    ),
    "diameter": _ECCENTRICITY_BOUNDS,
    "eccentricity": "A precomputed `sp`, the null graph, and with `weight` an iterator `v`, are\n"
    "left to NetworkX.\n" + _NEGATIVE_EDGES + "\n" + _PATH_OVERFLOW,
    "edge_betweenness_centrality": (
        "Unweighted: a call with `weight`, or with `k` short of every node, is left to NetworkX.\n"
        "The edges come by their first ends in node order, then by their second ends in node\n"
        "order, which may differ from the order of `G.edges()`."
    ),
    "edge_betweenness_centrality_subset": (
        "Unweighted: a call with `weight` is left to NetworkX. The edges come by their first ends\n"
        "in node order, then by their second ends in node order, which may differ from the order\n"
        "of `G.edges()`."
    ),
    "ego_graph": (
        "With `distance`, lengths are Bellman-Ford's, so a negative edge without a negative\n"
        'cycle is answered where NetworkX\'s Dijkstra raises "Contradictory paths found", and\n'
        "integer weights are left to NetworkX where the number of nodes times the heaviest\n"
        "absolute weight reaches 2**62, as a length could then pass 2**63."
    ),
    "floyd_warshall": _PATH_OVERFLOW,
    "floyd_warshall_predecessor_and_distance": _PATH_OVERFLOW,
    "group_closeness_centrality": "Unweighted: a call with `weight` is left to NetworkX.",
    "gutman_index": 'A graph with a node named "weight" is left to NetworkX.\n'
    + _LENGTH_SUM_OVERFLOW,
    "harmonic_centrality": _NEGATIVE_EDGES,
    "harmonic_diameter": "A precomputed `sp` is left to NetworkX.\n" + _NEGATIVE_EDGES,
    "hits": (
        "A graph with nodes and no edges gets 0.0 for every node, where NetworkX's power\n"
        'iteration does not converge. `method="svd"` is left to NetworkX.'
    ),
    "hyper_wiener_index": _LENGTH_SUM_OVERFLOW,
    "k_core": _CORE_SUBGRAPH,
    "k_corona": _CORE_SUBGRAPH,
    "k_crust": _CORE_SUBGRAPH,
    "k_shell": _CORE_SUBGRAPH,
    "local_efficiency": (
        "The cost is the breadth-first levels times the chunks of walks, so a node whose\n"
        "neighbors induce long paths (the hub of a wheel) is no faster than in NetworkX; the\n"
        "memory stays bounded."
    ),
    "negative_edge_cycle": _PATH_OVERFLOW,
    "node_attribute_xy": (
        "The pairs come edge by edge as the matrix stores them, not along each node's\n"
        "adjacency as in NetworkX.\n" + _NODE_ATTRIBUTE
    ),
    "node_degree_xy": (
        "The pairs come by edge, both ends in node order, not in NetworkX's adjacency order.\n"
        "NetworkX's own `degree_mixing_dict` takes these degrees as keys.\n"
        + _DEGREE_TYPES
        + _DEGREES_AS_KEYS
    ),
    "numeric_assortativity_coefficient": (
        "The Pearson correlation of the pairs in float64, within rounding of NetworkX's. Where\n"
        "NetworkX squares ints past about 3e9 in int64, which wraps, this gives the true\n"
        "coefficient. Values that are not real numbers, an iterator `nodes`, which NetworkX\n"
        "reads twice, and a node in `nodes` that is not in the graph are left to NetworkX; a\n"
        "node without the attribute raises KeyError, as there.\n" + _NODE_ATTRIBUTE
    ),
    "periphery": _ECCENTRICITY_BOUNDS,
    "ra_index_soundarajan_hopcroft": (
        "The sums are added in another order than NetworkX's, so a score may differ from\n"
        "NetworkX's in its last bits.\n" + _COMMUNITY
    ),
    "radius": _ECCENTRICITY_BOUNDS,
    "schultz_index": 'A graph with a node named "weight" is left to NetworkX.\n'
    + _LENGTH_SUM_OVERFLOW,
    "single_source_bellman_ford_path_length": _PATH_OVERFLOW,
    "volume": _SUM_OVERFLOW + ", or to 2**63 over the most times `S` names one node.\n"
    "With `weight`, an iterator `S` is left to NetworkX.",
    "wiener_index": _NEGATIVE_EDGES + "\n" + _LENGTH_SUM_OVERFLOW,
    "within_inter_cluster": (
        "The ratios are NetworkX's to the last bit. A `delta` other than a Python float or an\n"
        "int below 2**52 is left to NetworkX.\n" + _COMMUNITY
    ),
}

# A graph these names return is rebuilt from one matrix, which holds its values in one type.
# full_join rebuilds its inputs too, but leaves a weighted graph to NetworkX.
_ONE_WEIGHT_TYPE = (
    "Edge weights come back in the one type their matrix holds: mixed ints and floats as\n"
    "floats (1 as 1.0), bools mixed with numbers as numbers (True as 1 or 1.0), and NumPy\n"
    "scalars as Python numbers. Weights that would hold an int past 2**53 as a float, such as\n"
    "one beside a float, or that are all ints held as floats, such as `np.uint64` beside a\n"
    "signed int, are left to NetworkX."
)
for _name in (
    "compose",
    "disjoint_union",
    "ego_graph",
    "k_core",
    "k_corona",
    "k_crust",
    "k_shell",
    "k_truss",
    "reverse",
    "union",
):
    _doc = _ADDITIONAL_DOCS.get(_name)
    _ADDITIONAL_DOCS[_name] = _ONE_WEIGHT_TYPE if _doc is None else f"{_doc}\n{_ONE_WEIGHT_TYPE}"


def get_functions():
    from graphblas_algorithms.interface import Dispatcher

    return {
        key: val
        for key, val in sorted(vars(Dispatcher).items())
        if callable(val) and not key.startswith("_") and key not in _BACKEND_METHODS
    }


def dq_repr(s):
    """Quote like black does: double quotes unless the string itself contains one."""
    rs = repr(s)
    if rs.startswith("'") and '"' not in rs:
        return f'"{rs[1:-1]}"'
    return rs


def _format_default(value):
    return f'"{value}"' if isinstance(value, str) else repr(value)


def get_extra_parameters(functions=None):
    """Parameters our signature accepts that the NetworkX signature does not.

    Returns the table, the parameters with no entry in `_PARAM_DOCS`, and the names NetworkX
    does not dispatch (left out of the table).
    """
    from networkx.utils.backends import _registered_algorithms

    if functions is None:
        functions = get_functions()
    rv = {}
    undocumented = []
    unregistered = []
    for name, func in functions.items():
        if name not in _registered_algorithms:
            unregistered.append(name)
            continue
        nx_params = set(inspect.signature(_registered_algorithms[name].orig_func).parameters)
        our_sig = inspect.signature(func)
        params = {}
        for pname in sorted(set(our_sig.parameters) - nx_params):
            if (name, pname) in _NOT_EXTRA:
                continue
            param = our_sig.parameters[pname]
            if param.kind in (param.VAR_KEYWORD, param.VAR_POSITIONAL):
                continue
            doc = _PARAM_DOCS.get((name, pname)) or _PARAM_DOCS.get(pname)
            if doc is None:
                header, prose = f"{pname} : optional", ""
                undocumented.append(f"{name}({pname})")
            else:
                header, prose = doc
            if param.default is inspect.Parameter.empty:
                params[header] = prose
            else:
                params[header] = f"{prose} Default {_format_default(param.default)}".lstrip()
        if params:
            rv[name] = params
    return rv, undocumented, unregistered


def get_additional_docs(functions=None):
    """The `_ADDITIONAL_DOCS` entries for dispatched names, and the keys that are not one."""
    if functions is None:
        functions = get_functions()
    rv = {name: doc for name, doc in _ADDITIONAL_DOCS.items() if name in functions}
    return rv, sorted(_ADDITIONAL_DOCS.keys() - functions.keys())


def update_text(text, lines_to_add, target, indent=" " * 4):
    begin = f"# BEGIN: {target}\n"
    end = f"# END: {target}\n"
    for marker in (begin, end):
        # `index` below raises on a missing marker; a duplicate would splice into the wrong block.
        if text.count(marker) != 1:
            raise ValueError(
                f"expected {marker.strip()!r} exactly once, found {text.count(marker)}"
            )
    start = text.index(begin)
    stop = text.index(end)
    to_add = "\n".join(f"{indent}{line}" for line in lines_to_add)
    return f"{text[:start]}{begin}{to_add}\n{indent}{text[stop:]}"


def main(filepath=None):
    filepath = Path(__file__).parent / "__init__.py" if filepath is None else Path(filepath)
    orig_text = filepath.read_text()

    functions = get_functions()
    text = update_text(orig_text, [f'"{name}",' for name in sorted(functions)], "functions")

    extra_params, undocumented, unregistered = get_extra_parameters(functions)
    lines = []
    for name in sorted(extra_params):
        params = extra_params[name]
        lines.append(f'"{name}": {{')
        lines.extend(f"    {dq_repr(h)}: {dq_repr(params[h])}," for h in sorted(params))
        lines.append("},")
    text = update_text(text, lines, "extra_parameters")

    additional_docs, undispatched = get_additional_docs(functions)
    lines = [f"{dq_repr(name)}: {dq_repr(doc)}," for name, doc in sorted(additional_docs.items())]
    text = update_text(text, lines, "additional_docs")

    if undispatched:
        print("In _ADDITIONAL_DOCS but not dispatched: " + ", ".join(undispatched))
    if undocumented:
        print("No description in _PARAM_DOCS for: " + ", ".join(sorted(undocumented)))
    if unregistered:
        print("Not dispatchable in this NetworkX, so not documented: " + ", ".join(unregistered))
    if text != orig_text:
        filepath.write_text(text)
        print(f"Updated {filepath}")
    else:
        print(f"No changes needed for {filepath}")
    return text
