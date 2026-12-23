import functools
import sys
from collections import namedtuple
from inspect import isfunction

from . import nxapi

# NetworkX hands these every edge attribute, though they read one or none. Only the call says which,
# so they get the NetworkX graph, and convert it with `nxapi._utils.convert_only`.
_READ_LESS = {
    "generic_weighted_projected_graph",
    "is_weighted",
    "maximum_flow",
    "maximum_flow_value",
    "minimum_cut",
    "minimum_cut_value",
}

_Declared = namedtuple(
    "_Declared", ["signature", "attribute_parameters", "graph_lists", "takes_graph"]
)


@functools.cache
def _declared(name):
    """What the running NetworkX declares for `name`, read from its dispatch registry.

    - `signature`: of the function NetworkX dispatches, to read a call's arguments by name.
    - `attribute_parameters`: the parameters that name an edge attribute to read.
    - `graph_lists`: the parameters that take a list of graphs.
    - `takes_graph`: False for a function such as `from_pandas_edgelist`.
    """
    import inspect

    from networkx.utils.backends import _registered_algorithms

    func = _registered_algorithms.get(name)
    if func is None:
        return _Declared(None, (), (), True)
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
    return _Declared(
        inspect.signature(func.orig_func), attribute_parameters, func.list_graphs, bool(func.graphs)
    )


def _bound_args(name, args, kwargs):
    """The arguments of a `can_run` call by parameter name, with NetworkX's defaults applied.

    NetworkX passes them as the caller wrote them, so one given positionally is not in
    `kwargs`. None when they do not bind, so that no rule acts on a guess.
    """
    signature = _declared(name).signature
    if signature is None:
        return None
    if not any(param.kind is param.VAR_KEYWORD for param in signature.parameters.values()):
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


def _conversions(graph):
    """`{backend: {what was asked for: the conversion}}`, as NetworkX remembers them for `graph`."""
    return (getattr(graph, "__networkx_cache__", None) or {}).get("backends", {})


def _do_not_remember(graph):
    """Keep the conversion that NetworkX is waiting for from later calls.

    NetworkX will put it into a dict that it already holds. The graph gets a copy of that dict.
    """
    if "graphblas" in (conversions := _conversions(graph)):
        conversions["graphblas"] = conversions["graphblas"].copy()


class Dispatcher:
    """What NetworkX loads as this backend: the hooks below, and every algorithm in `nxapi`."""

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
        from .classes._networkx import convert_networkx
        from .classes._values import PRESERVE

        if not _is_graph(graph):
            raise NotImplementedError(
                f"Cannot build a GraphBLAS matrix from {type(graph).__name__}: not a graph"
            )
        if graph.is_multigraph():
            raise NotImplementedError(
                "graphblas-algorithms does not support multigraphs: a GraphBLAS matrix "
                "holds one value per node pair, so parallel edges would be combined"
            )
        if preserve_edge_attrs and name in _READ_LESS:
            _do_not_remember(graph)  # as a conversion that has every attribute
            return graph
        if hasattr(graph, "_graph"):
            # A view. NetworkX does not empty its cache when the graph under it changes, so ask
            # it not to keep this conversion.
            graph.__networkx_cache__ = None
        if type(graph).adjacency is not nx.Graph.adjacency:
            # The conversion reads `_adj`. NetworkX's `_AntiGraph` stores a graph there and
            # reports its complement.
            raise NotImplementedError(
                f"{type(graph).__name__} overrides `adjacency`, so its edges may not be the ones "
                "it stores"
            )
        weight, default = None, 1
        if preserve_edge_attrs:
            weight = PRESERVE
        elif edge_attrs:
            if len(edge_attrs) > 1:
                raise NotImplementedError(
                    "Multiple edge attributes is not implemented (bad value for edge_attrs)"
                )
            [[weight, default]] = edge_attrs.items()
            if name == "kruskal_mst_edges" and default is None:
                # NetworkX declares None, and reads 1. For `edge_boundary` it means None.
                default = 1
                _do_not_remember(graph)

        # Ask the graph, not its class: `PlanarEmbedding` subclasses `DiGraph` but is undirected.
        cls = DiGraph if graph.is_directed() else Graph
        try:
            return convert_networkx(
                cls,
                graph,
                weight,
                node_attrs=bool(preserve_node_attrs) or node_attrs or (),
                default=default,
            )
        except (TypeError, ValueError) as exc:
            # The values have no GraphBLAS type: strings, None, dates, ints beyond 64 bits.
            raise NotImplementedError(
                f"The edges have values a GraphBLAS matrix cannot hold: {exc}"
            ) from exc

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
        if not _declared(name).takes_graph:
            # It makes a graph. If it cannot, it raises: NetworkX does not show a reason given here.
            # A `can_run` rule of its own would not be asked.
            return True
        values = [*args, *kwargs.values()]
        if _declared(name).graph_lists:
            # `union_all` and its kin take a list of graphs, which NetworkX has made a list.
            values = [G for value in values if isinstance(value, list) for G in value]
        elif args and not _is_graph(args[0]):
            # Every other dispatched name takes its graph first; the converter refuses the rest.
            return f"{name} takes a graph as its first argument, not {type(args[0]).__name__}"
        # Every graph argument: the two-graph operators take a second one.
        graphs = [arg for arg in values if _is_graph(arg)]
        if any(graph.is_multigraph() for graph in graphs):
            return "graphblas-algorithms does not support multigraphs"
        if name in _READ_LESS or name == "kruskal_mst_edges":
            # The graph may have failed to convert for a call that reads more of it. NetworkX
            # remembers that, as a string, and would not try again.
            for graph in graphs:
                conversions = _conversions(graph).get("graphblas", {})
                for key, value in list(conversions.items()):
                    if isinstance(value, str):
                        conversions.pop(key, None)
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
        It is not asked if one of two graphs is ours, which NetworkX would convert back.
        """
        from .classes import Graph

        hook = getattr(getattr(Dispatcher, name, None), "_should_run", None)
        if hook is None or (bound := _bound_args(name, args, kwargs)) is None:
            return True
        if any(isinstance(G, Graph) for G in bound.get("graphs", bound.values())):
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

        xfail = {
            (
                "test_correlation.py:TestDegreeMixingCorrelation."
                "test_degree_pearson_assortativity_selfloop_only_graph"
            ): "returns nan, but without the warning that SciPy gives for a constant input",
            "test_cycles.py:TestCycles.test_cycle_basis": (
                "a basis, but of other cycles: some go round two of the test's three"
            ),
            (
                "test_strongly_connected.py:"
                "TestStronglyConnected.test_condensation_mapping_and_members"
            ): "numbers the components in the order NetworkX's own walk finds them",
            "test_dfs.py:TestDFS.test_dfs_labeled_edges": (
                "takes neighbors in node order, not in the order their edges were added"
            ),
            "test_steinertree.py:TestSteinerTree.test_steiner_tree[mehlhorn]": (
                "finds another tree of the same weight, which the test accepts, but this mode "
                "compares it with NetworkX's"
            ),
            **{
                f"test_smallworld.py:{name}": (
                    "makes another random graph than NetworkX does with the same seed, and this "
                    "mode compares the two"
                )
                for name in ["test_random_reference", "test_omega"]
            },
            "test_gml.py:TestGraph.test_special_float_label": (
                "`relabel_nodes` keeps NaN weights, but this mode compares graphs with `==`"
            ),
            "test_dominating_set.py:TestMinWeightDominatingSet.test_min_edge_dominating_set": (
                "looks for only the first node of each edge in the matching, and with another "
                "maximal matching it can be the second that is there"
            ),
            "test_dag.py:TestDAG.test_topological_sort6": (
                "the sort is found at once, so a change to the graph while reading is not noticed"
            ),
            (
                "test_betweenness_centrality_subset.py:"
                "TestEdgeSubsetBetweennessCentrality.test_diamond_multi_path"
            ): (
                "NetworkX divides the paths through a node that is not a target equally among its "
                "incoming edges, not by the number of paths each carries"
            ),
            "test_richclub.py:test_rich_club_zero_division_error": (
                "expects a seed whose one random graph has no edge between the two hubs, and that "
                "seed makes another graph here"
            ),
            **{
                f"test_contraction.py:{name}": (
                    "an edge does not keep the data of another that it takes in"
                )
                for name in [
                    "test_contract_loop_graph",
                    "test_directed_node_contraction[True-True-c]",
                    "test_directed_node_contraction[True-True-contraction]",
                ]
            },
            **{
                f"test_structuralholes.py:test_constraint_isolated_node_with_selfloop{name}": (
                    "a node with no edge but a self-loop is isolated, as NetworkX has it without "
                    "`nodes`"
                )
                for name in ["_using_nodes_kwarg", "_weighted_using_nodes_kwarg"]
            },
            **{
                f"test_cycles.py:TestMinimumCycleBasis.{name}": (
                    "a basis found with this backend's `shortest_path` is as short, but the test "
                    "expects each cycle from one node on and in one direction"
                )
                for name in [
                    "test_gh6787_and_edge_attribute_names",
                    "test_petersen_graph",
                    "test_unweighted_diamond",
                    "test_weighted_diamond",
                ]
            },
        }
        if nx.__version__.startswith("3.6"):
            xfail["test_distance_measures.py:TestDistance.test_eccentricity"] = (
                "raises on the null graph, as NetworkX 3.7 does"
            )
            for name in ["test_K5", "test_random_seed"]:
                xfail[f"test_mis.py:{name}"] = "returns a set, as NetworkX 3.7 does"
        for item in items:
            names = item.nodeid.split("::")[1:]  # whose path is empty if pytest gets one module
            test = f"{item.path.name}:{'.'.join(names)}"
            # `test_foo[bar]` is marked by an entry naming it, or one naming `test_foo`.
            if reason := xfail.get(test) or xfail.get(test.partition("[")[0]):
                item.add_marker(pytest.mark.xfail(reason=reason))


def _algorithms():
    """The public functions that public `nxapi` modules define."""
    return [
        func
        for modname, module in list(sys.modules.items())
        if modname.startswith(f"{nxapi.__name__}.")
        and not any(part.startswith(("_", "tests")) for part in modname.split("."))
        for name, func in vars(module).items()
        # An alias, such as `clustering = latapy_clustering`, has another name than its function
        if isfunction(func)
        and func.__module__ == modname
        and func.__name__ == name
        and not name.startswith("_")
    ]


for _func in _algorithms():
    _name = getattr(_func, "_dispatch_name", _func.__name__)
    if hasattr(Dispatcher, _name):
        # NetworkX asks for a function by name; adding this one would replace the other.
        raise RuntimeError(
            f"Two functions to dispatch are named {_name!r}. If NetworkX registers one of them "
            "under another name, set that as the function's `_dispatch_name`"
        )
    setattr(Dispatcher, _name, _func)
