import functools
from collections import namedtuple

from . import nxapi

#######
# NOTE: Remember to run `python scripts/maketree.py` when adding or removing algorithms
#       to automatically add it to README.md. You must still add algorithms below.
#######


_Declared = namedtuple(
    "_Declared",
    [
        "signature",
        "attribute_parameters",
        "rebuilds_input",
        "preserves_edge_attrs",
        "returns_graph",
    ],
)


@functools.cache
def _declared(name):
    """What the running NetworkX declares for `name`, read once from its dispatch registry.

    - `signature`: of the function NetworkX dispatches, to read a call's arguments by name.
    - `attribute_parameters`: the parameters that name an edge attribute to read.
    - `rebuilds_input`: the result is a graph that keeps its input's data.
    - `preserves_edge_attrs`: NetworkX asks the conversion to carry the input's edge data.
    - `returns_graph`: the result is a graph.

    The registry has every dispatchable name; the top-level namespace lacks some
    (`inter_community_edges`, `score_sequence`).
    """
    import inspect

    from networkx.utils.backends import _registered_algorithms

    func = _registered_algorithms.get(name)
    if func is None:
        return _Declared(None, (), False, False, False)
    preserve = func.preserve_edge_attrs
    edge_attrs = func.edge_attrs
    if isinstance(edge_attrs, str):
        edge_attrs = {edge_attrs: 1}
    # A parameter that also turns on preserving takes a bool on purpose (`edge_boundary`'s `data`).
    attribute_parameters = tuple(param for param in edge_attrs or () if param != preserve)
    if name == "ego_graph":
        # It keeps every edge attribute, so it declares none, yet `distance` names one.
        attribute_parameters = ("distance",)
    # NetworkX before 3.7 declares no preserve flags for `reverse`, whose result keeps its data.
    rebuilds_input = func._returns_graph and (bool(preserve) or name == "reverse")
    return _Declared(
        inspect.signature(func.orig_func),
        attribute_parameters,
        rebuilds_input,
        bool(preserve),
        func._returns_graph,
    )


def _bound_args(name, args, kwargs):
    """The arguments of a `can_run` call by parameter name, with NetworkX's defaults applied.

    NetworkX passes them as the caller wrote them, so one given positionally is not in
    `kwargs`. None when they do not bind, so that no rule acts on a guess.
    """
    signature = _declared(name).signature
    if signature is None:
        return None
    # A keyword NetworkX does not declare is this backend's own, such as `chunksize`.
    kwargs = {key: val for key, val in kwargs.items() if key in signature.parameters}
    try:
        bound = signature.bind_partial(*args, **kwargs)
    except TypeError:
        return None
    bound.apply_defaults()
    return bound.arguments


def _is_graph(obj):
    """True for an object that can answer the questions a backend asks of a graph.

    A graph class (`create_using=nx.MultiGraph`) has the same attributes as unbound methods.
    """
    return (
        not isinstance(obj, type) and hasattr(obj, "is_directed") and hasattr(obj, "is_multigraph")
    )


def _edge_value_problem(graph, attr):
    """Why the values of `attr` would not come back from a matrix as they were given, or None.

    A matrix holds a Python or numpy number or bool, with a Python int inside int64's range.
    Anything else reaches scipy as an object or string dtype and raises ValueError, which
    NetworkX does not fall back on; an int from 2**63 up to 2**64 converts, but to a float
    beside a smaller int, so it is refused too. The matrix holds every value in the one dtype
    numpy infers for them all, so where that is a float or complex, an int past 2**53 is
    refused as well, and so are values that are all ints (`_ints_held_as_floats` says why).
    A change of type alone is not refused: 1.0 for 1 beside a float, 1 for True beside an
    int. A numpy time and a long double are refused whatever they sit beside: GraphBLAS has
    neither type, and `int()` of a `timedelta64`, which subclasses `np.integer`, raises
    TypeError.
    """
    import numpy as np

    lo, hi = -(2**63), 2**63 - 1
    holdable = (float, complex, np.number, np.bool_)
    # numpy gives a long double its own type even where it is a double; guard against an alias
    long_doubles = tuple(
        t for t in (np.longdouble, np.clongdouble) if t not in (np.float64, np.complex128)
    )
    foreign = (np.timedelta64, np.datetime64, *long_doubles)
    unholdable = (
        "is not numeric, or is an int outside int64 or a long double, so it cannot be held in "
        "a GraphBLAS matrix"
    )
    big_int = False  # an int that a float64 might not hold exactly
    unsigned = False  # an np.uint64 beside a signed int makes ints floats
    real = False  # a float or complex: ints beside one are floats in NetworkX's sums too
    for _u, _v, datadict in graph.edges(data=True):
        if attr not in datadict:
            continue
        value = datadict[attr]
        if isinstance(value, int):  # bool subclasses int
            if not lo <= value <= hi:
                return unholdable
            big_int = big_int or abs(value) > 2**53
        elif isinstance(value, foreign):
            return unholdable
        elif isinstance(value, np.integer):
            big_int = big_int or abs(int(value)) > 2**53
            unsigned = unsigned or isinstance(value, np.unsignedinteger)
        elif not isinstance(value, holdable):
            return unholdable
        elif not isinstance(value, np.bool_):
            real = True
    if not (big_int or (unsigned and not real)):
        return None
    values = [datadict[attr] for _u, _v, datadict in graph.edges(data=True) if attr in datadict]
    held = np.array(values)  # the dtype the conversion gives the matrix
    if held.dtype.kind in "fc":
        return (_HELD_AS_FLOATS if real else _ALL_INTS_AS_FLOATS).format(held.dtype)
    return None


_HELD_AS_FLOATS = (
    "mixes ints past 2**53 with values that make its matrix {}, which would hold those ints as "
    "floats"
)
_ALL_INTS_AS_FLOATS = "has only ints, which its matrix would hold as floats ({})"


def _ints_held_as_floats(graph, attr, G):
    """Why `G`'s matrix, converted from `graph`'s `attr`, holds as floats ints NetworkX keeps.

    The matrix holds every value in the one dtype numpy infers for them all, and NetworkX adds
    and compares ints as Python ints, exactly, where a sum of floats rounds past 2**53. Two
    cases are marked on the conversion, and the names that add or compare the weights exactly
    decline them (`_ints_as_floats_guard`):
    - every value an int (a bool counts as one), held as floats all the same: an `np.uint64`
      beside a signed int, or an int from 2**63 up beside a smaller one. Small ones then add in
      floats too: 2**52 + 1 twice and np.uint64(5) do not sum exactly;
    - an int past 2**53 beside a float. It may come back as another number (2**53 + 1 as
      9007199254740992.0), and where it does not, it adds in floats (2**63 and 1 to 2**63).
    An int below 2**53 beside a float is not marked: NetworkX adds it in floats there too.
    The matrix's values pick what to read of the graph: every value whole, for the first case,
    read until a value given as a float; finite values of magnitude 2**53 or more, for the
    second, read at those entries only.
    """
    import numpy as np

    A = G._A
    if A.dtype.np_type.kind not in "fc" or A.nvals == 0:
        return None
    rows, cols, values = A.to_coo(sort=False)
    finite = np.isfinite(values)
    if values.dtype.kind == "f" and finite.all() and (values == np.trunc(values)).all():
        # NetworkX reads a missing attribute as the int 1.
        for _u, _v, value in graph.edges(data=attr, default=1):
            if not isinstance(value, int | np.integer | np.bool_):
                break
        else:
            return _ALL_INTS_AS_FLOATS.format(A.dtype.np_type)
    big = finite & (np.abs(values.real) >= 2**53)
    if big.any():
        id_to_key = G.id_to_key
        for i, j in zip(rows[big].tolist(), cols[big].tolist(), strict=True):
            value = graph.adj[id_to_key[i]][id_to_key[j]].get(attr, 1)
            if isinstance(value, bool | np.bool_ | np.timedelta64):
                continue
            if isinstance(value, int | np.integer) and abs(int(value)) > 2**53:
                return _HELD_AS_FLOATS.format(A.dtype.np_type)
    return None


_BIG_INTS = "has ints whose absolute values sum past 2**52, which it adds as floats"


def _float_sums_cancel(G, marked):
    """Whether float sums of `G`'s weights can cancel where NetworkX's exact int sums do not.

    The names in `_FLOAT_ANSWERS` add the weights as floats, where NetworkX adds ints exactly.
    A sum of floats of one sign, zeros either way, rounds by a few parts in 2**53 of its exact
    value; terms of both signs can cancel, and their sum rounds to anything, 0 included. These
    are weights of both signs, then: ints held as floats (`marked`), and ints whose absolute
    values, each counted twice, sum past 2**53. A sum of degrees counts a value at most twice,
    in and out or at both ends of a self-loop, and a sum of ints within that bound is exact as
    floats in any order. One int past 2**52 passes it, and so do many smaller ones: 2**52 + 1
    added three times as floats is 3 * 2**52 + 4. A complex value has no sign.
    """
    from .algorithms._helpers import _abs_sum

    A = G._A
    kind = A.dtype.np_type.kind
    if marked and kind == "c":
        return True
    if not marked and kind != "i":
        return False
    # A matrix with weights has values: one with no edges converts without them.
    lo, hi = (bound.get() for bound in G.get_properties("min_element+ max_element+"))
    return lo < 0 < hi and (marked or G._cacheit("abs_sum+", _abs_sum, A) > 2**52)


def _unrebuildable(graph, weight, preserve_edge_attrs, *, keeps_node_data=True):
    """Why a graph rebuilt from `graph` would not carry what NetworkX's own result does.

    Returns the attribute the rebuild would hold and the reason it cannot, or the attribute
    and None. A matrix holds one value per node pair: one numeric attribute that every edge
    carries, and no node data. A call that asks for the edge data but returns no graph
    (`edge_boundary(data=True)`) passes `keeps_node_data=False`: its answer has no nodes'
    data to lose.
    """
    attrs = set()
    has_bare_edge = False
    for nbrs in graph._adj.values():
        for datadict in nbrs.values():
            if datadict:
                attrs.update(datadict)
            else:
                has_bare_edge = True
    if weight not in attrs:
        weight = None  # NetworkX reads a missing attribute as 1: the unweighted graph
    if preserve_edge_attrs and len(attrs) == 1 and weight is None:
        [weight] = attrs  # NetworkX asked for whatever is there, and there is one of it
    unheld = attrs - ({weight} if weight is not None else set())
    if unheld:
        return weight, (
            "A GraphBLAS matrix holds one value per node pair, so a graph it "
            f"rebuilds cannot carry the edge attributes {sorted(unheld)}"
        )
    if weight is not None and has_bare_edge:
        return weight, (
            f"Some edges carry {weight!r} and some carry nothing; a GraphBLAS "
            "matrix has no value that means 'no attribute here'"
        )
    if weight is not None and (problem := _edge_value_problem(graph, weight)) is not None:
        return weight, f"Edge attribute {weight!r} {problem}"
    if keeps_node_data and any(datadict for _node, datadict in graph.nodes(data=True)):
        return weight, (
            "A GraphBLAS matrix holds no node data, so a graph it rebuilds cannot "
            "carry the input's node attributes"
        )
    return weight, None


def _rebuild_refusal(graph, preserve_edge_attrs):
    """`_unrebuildable`'s reason for `graph`, remembered in the graph's `__networkx_cache__`.

    The memo follows NetworkX's own cached conversions: NetworkX empties that cache whenever the
    graph is mutated, and with `cache_converted_graphs` off, or no cache, it scans each time.
    """
    import networkx as nx

    cache = getattr(graph, "__networkx_cache__", None) if nx.config.cache_converted_graphs else None
    memo = {} if cache is None else cache.setdefault("graphblas_rebuild", {})
    key = bool(preserve_edge_attrs)
    if key not in memo:
        graph = _materialize_virtual_adjacency(graph)
        memo[key] = _unrebuildable(graph, None, preserve_edge_attrs)[1]
    return memo[key]


def _materialize_virtual_adjacency(graph):
    """Snapshot a graph that reports a different adjacency from the one it stores.

    `gb.io.from_networkx` reads `_adj`. NetworkX's `_AntiGraph` stores a graph there and
    reports its complement through an overridden `adjacency`; every stock graph class
    inherits `adjacency`, so an ordinary graph is returned unchanged.
    """
    from collections.abc import Mapping

    import networkx as nx

    if getattr(type(graph), "adjacency", None) is nx.Graph.adjacency:
        return graph
    H = nx.DiGraph() if graph.is_directed() else nx.Graph()
    H.graph.update(graph.graph)
    H.add_nodes_from(graph.nodes(data=True))  # keeps the node order and the isolated nodes
    for u, nbrs in graph.adjacency():
        # A virtual adjacency may report a bare set of neighbors; `_AntiGraph`'s does.
        if isinstance(nbrs, Mapping):
            H.add_edges_from((u, v, datadict) for v, datadict in nbrs.items())
        else:
            H.add_edges_from((u, v) for v in nbrs)
    return H


def _with_node_attribute(cls, graph, node_attrs, name):
    """`graph` converted for `name`, carrying the one node attribute in `node_attrs`.

    Only a name whose wrapper reads a node attribute (`nxapi._utils.reads_node_attribute`)
    gets it; for any other the conversion is refused, as every one was before such names were
    served.
    """
    import networkx as nx

    from .classes._node_attributes import from_networkx_adjacency, read_node_attribute

    wrapper = getattr(Dispatcher, name, None) if isinstance(name, str) else None
    if not getattr(wrapper, "_reads_node_attribute", False):
        raise NotImplementedError(
            f"A conversion carries node attributes only for the names that read them here, "
            f"not for {name}"
        )
    [[attribute, default]] = node_attrs.items() if len(node_attrs) == 1 else [[None, None]]
    if attribute is None or default is not None:
        raise NotImplementedError(f"{name} reads one node attribute, with no default")
    cls_of = type(graph)
    if getattr(cls_of, "adjacency", None) is not nx.Graph.adjacency or (
        getattr(cls_of, "nodes", None) is not nx.Graph.nodes
    ):
        # `can_run` declines these; a direct call is refused here.
        raise NotImplementedError(
            f"{name} walks the adjacency and nodes {cls_of.__name__} reports, which networkx "
            "serves"
        )
    key_to_id = {key: i for i, key in enumerate(graph)}
    try:
        A = from_networkx_adjacency(graph, key_to_id)
        record = read_node_attribute(graph, attribute, len(key_to_id))
    except Exception as exc:
        # A value no dict can key (NetworkX's mixing raises on it too), or an adjacency whose
        # rows are not the graph's nodes: NetworkX answers, with its own error.
        raise NotImplementedError(
            f"Node attribute {attribute!r} of this graph cannot be read for {name}: {exc}"
        ) from exc
    G = cls.from_networkx(graph) if A is None else cls(A, key_to_id=key_to_id)
    G._node_attributes[attribute] = record
    return G


class Dispatcher:
    # Begin auto-generated code: dispatch
    mod = nxapi.assortativity
    # =======================
    average_degree_connectivity = mod.connectivity.average_degree_connectivity
    attribute_assortativity_coefficient = mod.correlation.attribute_assortativity_coefficient
    degree_assortativity_coefficient = mod.correlation.degree_assortativity_coefficient
    degree_pearson_correlation_coefficient = mod.correlation.degree_pearson_correlation_coefficient
    numeric_assortativity_coefficient = mod.correlation.numeric_assortativity_coefficient
    attribute_mixing_dict = mod.mixing.attribute_mixing_dict
    attribute_mixing_matrix = mod.mixing.attribute_mixing_matrix
    degree_mixing_dict = mod.mixing.degree_mixing_dict
    degree_mixing_matrix = mod.mixing.degree_mixing_matrix
    average_neighbor_degree = mod.neighbor_degree.average_neighbor_degree
    node_attribute_xy = mod.pairs.node_attribute_xy
    node_degree_xy = mod.pairs.node_degree_xy

    mod = nxapi.boundary
    # ==================
    edge_boundary = mod.edge_boundary
    node_boundary = mod.node_boundary

    mod = nxapi.centrality
    # ====================
    betweenness_centrality = mod.betweenness.betweenness_centrality
    edge_betweenness_centrality = mod.betweenness.edge_betweenness_centrality
    betweenness_centrality_subset = mod.betweenness_subset.betweenness_centrality_subset
    edge_betweenness_centrality_subset = mod.betweenness_subset.edge_betweenness_centrality_subset
    closeness_centrality = mod.closeness.closeness_centrality
    degree_centrality = mod.degree_alg.degree_centrality
    in_degree_centrality = mod.degree_alg.in_degree_centrality
    out_degree_centrality = mod.degree_alg.out_degree_centrality
    eigenvector_centrality = mod.eigenvector.eigenvector_centrality
    group_closeness_centrality = mod.group.group_closeness_centrality
    group_degree_centrality = mod.group.group_degree_centrality
    group_in_degree_centrality = mod.group.group_in_degree_centrality
    group_out_degree_centrality = mod.group.group_out_degree_centrality
    harmonic_centrality = mod.harmonic.harmonic_centrality
    katz_centrality = mod.katz.katz_centrality

    mod = nxapi.cluster
    # =================
    average_clustering = mod.average_clustering
    clustering = mod.clustering
    generalized_degree = mod.generalized_degree
    square_clustering = mod.square_clustering
    transitivity = mod.transitivity
    triangles = mod.triangles

    mod = nxapi.community
    # ===================
    is_cover = mod.community_utils.is_cover
    is_partition = mod.community_utils.is_partition
    inter_community_edges = mod.quality.inter_community_edges
    intra_community_edges = mod.quality.intra_community_edges
    modularity = mod.quality.modularity
    overlapping_modularity = mod.quality.overlapping_modularity
    partition_quality = mod.quality.partition_quality

    mod = nxapi.components
    # ====================
    connected_components = mod.connected.connected_components
    is_connected = mod.connected.is_connected
    node_connected_component = mod.connected.node_connected_component
    number_connected_components = mod.connected.number_connected_components
    is_weakly_connected = mod.weakly_connected.is_weakly_connected
    number_weakly_connected_components = mod.weakly_connected.number_weakly_connected_components
    weakly_connected_components = mod.weakly_connected.weakly_connected_components

    mod = nxapi.core
    # ==============
    core_number = mod.core_number
    k_core = mod.k_core
    k_corona = mod.k_corona
    k_crust = mod.k_crust
    k_shell = mod.k_shell
    k_truss = mod.k_truss
    onion_layers = mod.onion_layers

    mod = nxapi.cuts
    # ==============
    boundary_expansion = mod.boundary_expansion
    conductance = mod.conductance
    cut_size = mod.cut_size
    edge_expansion = mod.edge_expansion
    mixing_expansion = mod.mixing_expansion
    node_expansion = mod.node_expansion
    normalized_cut_size = mod.normalized_cut_size
    volume = mod.volume

    mod = nxapi.dag
    # =============
    ancestors = mod.ancestors
    descendants = mod.descendants

    mod = nxapi.distance_measures
    # ===========================
    center = mod.center
    diameter = mod.diameter
    eccentricity = mod.eccentricity
    harmonic_diameter = mod.harmonic_diameter
    periphery = mod.periphery
    radius = mod.radius

    mod = nxapi.dominating
    # ====================
    is_dominating_set = mod.is_dominating_set

    mod = nxapi.efficiency_measures
    # =============================
    efficiency = mod.efficiency
    global_efficiency = mod.global_efficiency
    local_efficiency = mod.local_efficiency

    mod = nxapi.generators
    # ====================
    ego_graph = mod.ego.ego_graph

    mod = nxapi.isolate
    # =================
    is_isolate = mod.is_isolate
    isolates = mod.isolates
    number_of_isolates = mod.number_of_isolates

    mod = nxapi.isomorphism
    # =====================
    fast_could_be_isomorphic = mod.isomorph.fast_could_be_isomorphic
    faster_could_be_isomorphic = mod.isomorph.faster_could_be_isomorphic

    mod = nxapi.linalg
    # ================
    bethe_hessian_matrix = mod.bethehessianmatrix.bethe_hessian_matrix
    adjacency_matrix = mod.graphmatrix.adjacency_matrix
    laplacian_matrix = mod.laplacianmatrix.laplacian_matrix
    normalized_laplacian_matrix = mod.laplacianmatrix.normalized_laplacian_matrix
    directed_modularity_matrix = mod.modularitymatrix.directed_modularity_matrix
    modularity_matrix = mod.modularitymatrix.modularity_matrix

    mod = nxapi.link_analysis
    # =======================
    hits = mod.hits_alg.hits
    google_matrix = mod.pagerank_alg.google_matrix
    pagerank = mod.pagerank_alg.pagerank

    mod = nxapi.link_prediction
    # =========================
    adamic_adar_index = mod.adamic_adar_index
    cn_soundarajan_hopcroft = mod.cn_soundarajan_hopcroft
    common_neighbor_centrality = mod.common_neighbor_centrality
    jaccard_coefficient = mod.jaccard_coefficient
    preferential_attachment = mod.preferential_attachment
    ra_index_soundarajan_hopcroft = mod.ra_index_soundarajan_hopcroft
    resource_allocation_index = mod.resource_allocation_index
    within_inter_cluster = mod.within_inter_cluster

    mod = nxapi.lowest_common_ancestors
    # =================================
    lowest_common_ancestor = mod.lowest_common_ancestor

    mod = nxapi.operators
    # ===================
    compose = mod.binary.compose
    difference = mod.binary.difference
    disjoint_union = mod.binary.disjoint_union
    full_join = mod.binary.full_join
    intersection = mod.binary.intersection
    symmetric_difference = mod.binary.symmetric_difference
    union = mod.binary.union
    complement = mod.unary.complement
    reverse = mod.unary.reverse

    mod = nxapi.reciprocity
    # =====================
    overall_reciprocity = nxapi.overall_reciprocity
    reciprocity = nxapi.reciprocity

    mod = nxapi.regular
    # =================
    is_k_regular = mod.is_k_regular
    is_regular = mod.is_regular

    mod = nxapi.shortest_paths
    # ========================
    floyd_warshall = mod.dense.floyd_warshall
    floyd_warshall_numpy = mod.dense.floyd_warshall_numpy
    floyd_warshall_predecessor_and_distance = mod.dense.floyd_warshall_predecessor_and_distance
    average_shortest_path_length = mod.generic.average_shortest_path_length
    has_path = mod.generic.has_path
    all_pairs_shortest_path_length = mod.unweighted.all_pairs_shortest_path_length
    single_source_shortest_path_length = mod.unweighted.single_source_shortest_path_length
    single_target_shortest_path_length = mod.unweighted.single_target_shortest_path_length
    all_pairs_bellman_ford_path_length = mod.weighted.all_pairs_bellman_ford_path_length
    bellman_ford_path = mod.weighted.bellman_ford_path
    bellman_ford_path_length = mod.weighted.bellman_ford_path_length
    negative_edge_cycle = mod.weighted.negative_edge_cycle
    single_source_bellman_ford_path_length = mod.weighted.single_source_bellman_ford_path_length

    mod = nxapi.simple_paths
    # ======================
    is_simple_path = mod.is_simple_path

    mod = nxapi.smetric
    # =================
    s_metric = mod.s_metric

    mod = nxapi.structuralholes
    # =========================
    mutual_weight = mod.mutual_weight

    mod = nxapi.tournament
    # ====================
    is_tournament = mod.is_tournament
    score_sequence = mod.score_sequence
    tournament_matrix = mod.tournament_matrix

    mod = nxapi.traversal
    # ===================
    bfs_edges = mod.breadth_first_search.bfs_edges
    bfs_layers = mod.breadth_first_search.bfs_layers
    bfs_successors = mod.breadth_first_search.bfs_successors
    descendants_at_distance = mod.breadth_first_search.descendants_at_distance

    mod = nxapi.tree
    # ==============
    is_arborescence = mod.recognition.is_arborescence
    is_branching = mod.recognition.is_branching
    is_forest = mod.recognition.is_forest
    is_tree = mod.recognition.is_tree

    mod = nxapi.triads
    # ================
    is_triad = mod.is_triad

    mod = nxapi.wiener
    # ================
    gutman_index = mod.gutman_index
    hyper_wiener_index = mod.hyper_wiener_index
    schultz_index = mod.schultz_index
    wiener_index = mod.wiener_index

    del mod
    # End auto-generated code: dispatch

    @staticmethod
    def convert_from_nx(
        graph,
        edge_attrs=None,
        node_attrs=None,
        preserve_edge_attrs=False,
        preserve_node_attrs=False,
        preserve_graph_attrs=False,
        name=None,
        graph_name=None,
    ):
        from .classes import DiGraph, Graph

        # Each refusal is a NotImplementedError, the one exception NetworkX falls back on here.
        if not hasattr(graph, "is_directed") or not hasattr(graph, "adj"):
            raise NotImplementedError(
                f"Cannot build a GraphBLAS matrix from {type(graph).__name__}: not a graph"
            )
        if graph.is_multigraph():
            raise NotImplementedError(
                "graphblas-algorithms does not support multigraphs: a GraphBLAS matrix "
                "holds one value per node pair, so parallel edges would be combined"
            )
        if node_attrs:
            if edge_attrs or preserve_edge_attrs:
                raise NotImplementedError(
                    f"{name} reads node attributes with edge data, which no name here does"
                )
            G = _with_node_attribute(
                DiGraph if graph.is_directed() else Graph, graph, node_attrs, name
            )
            if preserve_graph_attrs:
                G.graph.update(graph.graph)
            return G
        graph = _materialize_virtual_adjacency(graph)

        weight = None
        if edge_attrs:
            if len(edge_attrs) > 1:
                raise NotImplementedError(
                    "Multiple edge attributes is not implemented (bad value for edge_attrs)"
                )
            [[weight, default]] = edge_attrs.items()
            if default is not None and default != 1:
                raise NotImplementedError(f"edge default != 1 is not implemented; got {default}")

        declared = _declared(name)
        if preserve_edge_attrs or declared.rebuilds_input:
            # `can_run` asks the same before a dispatched call; a direct caller is asked here.
            weight, reason = _unrebuildable(
                graph, weight, preserve_edge_attrs, keeps_node_data=declared.rebuilds_input
            )
            if reason is not None:
                raise NotImplementedError(reason)
        elif weight is not None and not any(
            weight in datadict for nbrs in graph._adj.values() for datadict in nbrs.values()
        ):
            # NetworkX reads a missing attribute as 1, so this is the unweighted graph; naming
            # the attribute would write it into every edge of a graph rebuilt from this one.
            weight = None
        # Ask the graph, not its class: `PlanarEmbedding` subclasses `DiGraph` but is undirected.
        cls = DiGraph if graph.is_directed() else Graph
        try:
            G = cls.from_networkx(graph, weight=weight)
        except ValueError as exc:
            # scipy refuses the values' dtype: a string, None, an int beyond int64 and uint64.
            # A rebuild was scanned for these above; a call that only reads the values is not.
            if weight is None:
                raise
            raise NotImplementedError(
                f"Edge attribute {weight!r} has values a GraphBLAS matrix cannot hold: {exc}"
            ) from exc
        # Kept and marked, so that NetworkX caches a conversion the names with float answers
        # can use; a refusal here would leave NetworkX's failed mark for every name. The names
        # that add or compare the weights exactly decline at their call, before reading any
        # argument, on this conversion or a cached one. The names with float answers decline
        # weights whose float sums can cancel, which is recorded here too.
        if weight is not None:
            if problem := _ints_held_as_floats(graph, weight, G):
                G._ints_as_floats = problem = f"edge attribute {weight!r} {problem}"
            if _float_sums_cancel(G, marked=problem is not None):
                G._float_sums_cancel = problem or f"edge attribute {weight!r} {_BIG_INTS}"
        # A rebuilt graph keeps the graph attributes too, which NetworkX before 3.7 does not
        # ask for on `reverse` when its conversion cache is off.
        if preserve_graph_attrs or declared.rebuilds_input:
            G.graph.update(graph.graph)
        return G

    @staticmethod
    def convert_to_nx(obj, *, name=None):
        from .classes import Graph

        if isinstance(obj, Graph):
            obj = obj.to_networkx()
        return obj

    @staticmethod
    def can_run(name, args, kwargs):
        """True if this backend serves `name` with these arguments, else the reason it does not.

        NetworkX asks before it converts the graph, so a decline here falls back to NetworkX
        where a refusal after the conversion would reach the caller as an error. A wrapper's
        own rule is its `_can_run` attribute, set with `nxapi._utils.can_run`.
        """
        if args and not _is_graph(args[0]):
            # Every dispatched name takes its graph first; the converter would refuse this.
            return f"{name} takes a graph as its first argument, not {type(args[0]).__name__}"
        # Every graph argument: the two-graph operators take a second one.
        graphs = [arg for arg in (*args, *kwargs.values()) if _is_graph(arg)]
        if any(graph.is_multigraph() for graph in graphs):
            return "graphblas-algorithms does not support multigraphs"
        if not graphs:
            return True

        declared = _declared(name)
        if declared.returns_graph:
            import networkx as nx

            # NetworkX builds a graph result with its first graph's class (`G.__class__()`);
            # this backend's converts back to a plain Graph or DiGraph.
            G = args[0] if args else kwargs.get(next(iter(declared.signature.parameters)))
            if isinstance(G, nx.Graph) and type(G) not in {nx.Graph, nx.DiGraph}:
                return (
                    f"NetworkX returns {name} of a {type(G).__name__} as a {type(G).__name__}, "
                    "and this backend returns a plain graph; networkx serves it"
                )
        if declared.rebuilds_input:
            # Here and not only in the converter, which a cached conversion skips.
            for graph in graphs:
                if not hasattr(graph, "_adj"):
                    continue  # a backend graph already holds its data in a matrix
                reason = _rebuild_refusal(graph, declared.preserves_edge_attrs)
                if reason is not None:
                    return f"{reason}; networkx serves it"

        bound = _bound_args(name, args, kwargs)
        if bound is None:
            return True
        for parameter in declared.attribute_parameters:
            value = bound.get(parameter)
            # A matrix holds numbers read from one attribute, and NetworkX reads a bool as
            # an attribute name.
            if callable(value) or isinstance(value, bool):
                return (
                    f"{name} reads `{parameter}` into a numeric matrix and can express "
                    "neither a weight function nor a non-string attribute name; networkx "
                    "serves it"
                )
        hook = getattr(getattr(Dispatcher, name, None), "_can_run", None)
        if hook is not None and (reason := hook(bound)) is not None:
            return reason
        return True

    @staticmethod
    def on_start_tests(items):
        """Mark the tests in NetworkX's suite that this backend cannot pass; the table is empty.

        A call this backend would answer wrongly is declined in `can_run` rather than marked here.
        """
        try:
            import pytest
        except ImportError:  # pragma: no cover (import)
            return

        def key(testpath):
            filename, path = testpath.split(":")
            *names, testname = path.split(".")
            if names:
                [classname] = names
                return (testname, frozenset({classname, filename}))
            return (testname, frozenset({filename}))

        xfail = {}
        for item in items:
            kset = set(item.keywords)
            # `test_foo[bar]` is marked by an entry naming `test_foo`.
            base_name = item.name.split("[")[0]
            for (test_name, keywords), reason in xfail.items():
                if base_name == test_name and keywords.issubset(kset):
                    item.add_marker(pytest.mark.xfail(reason=reason))


# The names that read weights and answer in floats that NetworkX computes from them in floats
# too, or from exact sums whose rounding as floats stays within a float's: a few parts in
# 2**53 for each weight, where the weights are of one sign and so cannot cancel. They are served
# on ints held as floats too, and decline weights whose float sums can cancel: ints held as
# floats of both signs, or ints of both signs large enough to sum past 2**53
# (`_float_sums_cancel`). The other names that read weights or carry edge data answer with
# integer sums, compare weights, or give the weights back, and decline ints held as floats
# whatever their signs (`_ints_as_floats_guard`).
_FLOAT_ANSWERS = frozenset(
    {
        "adjacency_matrix",
        "average_clustering",
        "average_neighbor_degree",
        "average_shortest_path_length",
        "closeness_centrality",
        "clustering",
        "conductance",
        "degree_assortativity_coefficient",
        "degree_pearson_correlation_coefficient",
        "directed_modularity_matrix",
        "edge_expansion",
        "eigenvector_centrality",
        "google_matrix",
        "group_closeness_centrality",
        "harmonic_centrality",
        "harmonic_diameter",
        "hits",
        "katz_centrality",
        "laplacian_matrix",
        "mixing_expansion",
        "modularity",
        "modularity_matrix",
        "normalized_cut_size",
        "normalized_laplacian_matrix",
        "overlapping_modularity",
        "pagerank",
        "tournament_matrix",
    }
)


def _ints_as_floats_guard(name, func, *, float_answer=False):
    """`func`, declining a graph whose matrix holds as floats ints NetworkX keeps exact.

    The conversion keeps such a graph and marks it (`_ints_held_as_floats`), so that NetworkX's
    cache holds one for the names in `_FLOAT_ANSWERS`. This declines each call given one: the
    call that made it, a later one NetworkX serves from its cache, or a call on a graph of this
    backend's that came from one. With `float_answer`, the graph declined is instead one whose
    float sums of its weights can cancel, as the conversion recorded (`_float_sums_cancel`):
    ints held as floats of both signs, or ints of both signs large enough to sum past 2**53.
    """
    if float_answer:
        attr, does = "_float_sums_cancel", "adds weights of both signs, which can cancel"
    else:
        attr, does = "_ints_as_floats", "adds or compares weights as NetworkX's exact ints"

    @functools.wraps(func)
    def call(*args, **kwargs):
        for arg in (*args, *kwargs.values()):
            if (problem := getattr(arg, attr, None)) is not None:
                raise NotImplementedError(f"{name} {does}, and the {problem}; networkx serves it")
        return func(*args, **kwargs)

    return call


def _guard_exact_names():
    """Guard every name that reads weights or gives edge data back; `_FLOAT_ANSWERS` by sign.

    What a name reads is what the running NetworkX declares for it, so a name added later is
    guarded unless it is listed. A rebuilt graph is declined before conversion
    (`_rebuild_refusal`).
    """
    for name, func in list(vars(Dispatcher).items()):
        if not callable(func):
            continue
        if name in _FLOAT_ANSWERS:
            setattr(Dispatcher, name, _ints_as_floats_guard(name, func, float_answer=True))
            continue
        declared = _declared(name)
        if declared.attribute_parameters or declared.preserves_edge_attrs:
            setattr(Dispatcher, name, _ints_as_floats_guard(name, func))


_guard_exact_names()
