import functools
from collections import namedtuple

from . import nxapi

#######
# NOTE: Remember to run `python scripts/maketree.py` when adding or removing algorithms
#       to automatically add it to README.md. You must still add algorithms below.
#######


_Declared = namedtuple("_Declared", ["signature", "attribute_parameters"])


@functools.cache
def _declared(name):
    """What the running NetworkX declares for `name`, read from its dispatch registry.

    - `signature`: of the function NetworkX dispatches, to read a call's arguments by name.
    - `attribute_parameters`: the parameters that name an edge attribute to read.
    """
    import inspect

    from networkx.utils.backends import _registered_algorithms

    func = _registered_algorithms.get(name)
    if func is None:
        return _Declared(None, ())
    edge_attrs = func.edge_attrs
    if isinstance(edge_attrs, str):
        edge_attrs = {edge_attrs: 1}
    # A parameter that also turns on preserving takes a bool on purpose (`edge_boundary`'s `data`).
    attribute_parameters = tuple(
        param for param in edge_attrs or () if param != func.preserve_edge_attrs
    )
    if name == "ego_graph":
        # It keeps every edge attribute, so it declares none, yet `distance` names one.
        attribute_parameters = ("distance",)
    return _Declared(inspect.signature(func.orig_func), attribute_parameters)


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


class Dispatcher:
    # Begin auto-generated code: dispatch
    mod = nxapi.bipartite
    # ===================
    color = mod.basic.color
    density = mod.basic.density
    is_bipartite = mod.basic.is_bipartite
    is_bipartite_node_set = mod.basic.is_bipartite_node_set
    sets = mod.basic.sets
    bipartite_average_clustering = mod.cluster.average_clustering
    butterflies = mod.cluster.butterflies
    latapy_clustering = mod.cluster.latapy_clustering
    robins_alexander_clustering = mod.cluster.robins_alexander_clustering
    node_redundancy = mod.redundancy.node_redundancy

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
    dag_longest_path = mod.dag_longest_path
    dag_longest_path_length = mod.dag_longest_path_length
    descendants = mod.descendants
    has_cycle = mod.has_cycle
    is_directed_acyclic_graph = mod.is_directed_acyclic_graph
    topological_generations = mod.topological_generations
    topological_sort = mod.topological_sort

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

    mod = nxapi.euler
    # ===============
    eulerian_circuit = mod.eulerian_circuit
    eulerian_path = mod.eulerian_path
    has_eulerian_path = mod.has_eulerian_path
    is_eulerian = mod.is_eulerian
    is_semieulerian = mod.is_semieulerian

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
    common_neighbor_centrality = mod.common_neighbor_centrality
    jaccard_coefficient = mod.jaccard_coefficient
    preferential_attachment = mod.preferential_attachment
    resource_allocation_index = mod.resource_allocation_index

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
    constraint = mod.constraint
    effective_size = mod.effective_size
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
    triadic_census = mod.triadic_census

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
        """Convert a NetworkX graph, or raise NotImplementedError if one matrix cannot hold it.

        NetworkX answers the call itself after a NotImplementedError, unless the caller asked for
        this backend by name. Any other exception reaches the caller.
        """
        import networkx as nx

        from .classes import DiGraph, Graph
        from .classes._utils import PRESERVE

        if not _is_graph(graph):
            raise NotImplementedError(
                f"Cannot build a GraphBLAS matrix from {type(graph).__name__}: not a graph"
            )
        if graph.is_multigraph():
            raise NotImplementedError(
                "graphblas-algorithms does not support multigraphs: a GraphBLAS matrix "
                "holds one value per node pair, so parallel edges would be combined"
            )
        if type(graph).adjacency is not nx.Graph.adjacency:
            # The conversion reads `_adj`. NetworkX's `_AntiGraph` stores a graph there and
            # reports its complement.
            raise NotImplementedError(
                f"{type(graph).__name__} overrides `adjacency`, so its edges may not be the ones "
                "it stores"
            )
        if node_attrs or (preserve_node_attrs and any(data for _n, data in graph.nodes(data=True))):
            raise NotImplementedError("A GraphBLAS matrix holds no node attributes")

        weight = None
        if preserve_edge_attrs:
            weight = PRESERVE
        elif edge_attrs:
            if len(edge_attrs) > 1:
                raise NotImplementedError(
                    "Multiple edge attributes is not implemented (bad value for edge_attrs)"
                )
            [[weight, default]] = edge_attrs.items()
            if default is not None and default != 1:
                raise NotImplementedError(f"edge default != 1 is not implemented; got {default}")

        # Ask the graph, not its class: `PlanarEmbedding` subclasses `DiGraph` but is undirected.
        cls = DiGraph if graph.is_directed() else Graph
        try:
            G = cls.from_networkx(graph, weight=weight)
        except (TypeError, ValueError) as exc:
            # The values have no GraphBLAS type: strings, None, dates, ints beyond 64 bits.
            raise NotImplementedError(
                f"The edges have values a GraphBLAS matrix cannot hold: {exc}"
            ) from exc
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

        NetworkX asks before it converts anything. What a graph's data rules out is left to
        `convert_from_nx`, so that no call pays for a pass over the edges here. A wrapper's own
        rule is its `_can_run` attribute, set with `nxapi._utils.can_run`.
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

        bound = _bound_args(name, args, kwargs)
        if bound is None:
            return True
        for parameter in _declared(name).attribute_parameters:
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
    def should_run(name, args, kwargs):
        """True if a call of `name` is worth a conversion, else the reason it is not.

        NetworkX asks after `can_run`, only where it would convert a NetworkX graph on its own
        accord. A wrapper's rule is its `_should_run` attribute, set with `nxapi._utils.should_run`.
        """
        hook = getattr(getattr(Dispatcher, name, None), "_should_run", None)
        if hook is None or (bound := _bound_args(name, args, kwargs)) is None:
            return True
        reason = hook(bound)
        return True if reason is None else reason

    @staticmethod
    def on_start_tests(items):
        """Mark the tests in NetworkX's suite that this backend does not pass.

        A call this backend would answer wrongly is declined in `can_run` rather than marked here.
        """
        import networkx as nx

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

        xfail = {
            key("test_dag.py:TestDAG.test_topological_sort6"): (
                "the sort is found at once, so a change to the graph while reading is not noticed"
            ),
            key(
                "test_betweenness_centrality_subset.py:"
                "TestEdgeSubsetBetweennessCentrality.test_diamond_multi_path"
            ): (
                "NetworkX divides the paths through a node that is not a target equally among its "
                "incoming edges, not by the number of paths each carries"
            ),
            **{
                key(f"test_structuralholes.py:test_constraint_isolated_node_with_selfloop{name}"): (
                    "a node with no edge but a self-loop is isolated, as NetworkX has it without "
                    "`nodes`"
                )
                for name in ["_using_nodes_kwarg", "_weighted_using_nodes_kwarg"]
            },
        }
        if nx.__version__.startswith("3.6"):
            xfail[key("test_distance_measures.py:TestDistance.test_eccentricity")] = (
                "raises on the null graph, as NetworkX 3.7 does"
            )
        for item in items:
            kset = set(item.keywords)
            # `test_foo[bar]` is marked by an entry naming `test_foo`.
            base_name = item.name.split("[")[0]
            for (test_name, keywords), reason in xfail.items():
                if base_name == test_name and keywords.issubset(kset):
                    item.add_marker(pytest.mark.xfail(reason=reason))
