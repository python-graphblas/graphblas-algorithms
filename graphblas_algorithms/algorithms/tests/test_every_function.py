"""Every function of the library, on inputs it may not have been written for.

The functions are found by their first parameter, so a new one is tested here from the start. If it
has a required parameter with a name that is not in `ARGUMENTS`, add one there.
"""

import contextlib
import inspect
import re

import graphblas as gb
import numpy as np
import pytest
from graphblas import Matrix, Vector, binary

from graphblas_algorithms import DiGraph, Graph, algorithms, generators, linalg
from graphblas_algorithms.algorithms._helpers import rowwise
from graphblas_algorithms.algorithms.exceptions import GraphBlasAlgorithmException
from graphblas_algorithms.tests._approx import Unordered

N = 6
SET = Vector.from_coo([0, 1], True, size=N)
NUMBERS = Vector.from_dense([0, 1, 0, 1, 2, 2])
EDGES = Matrix.from_coo([0, 1], [1, 0], True, nrows=N, ncols=N)
COMMUNITIES = Matrix.from_coo(range(N), [0, 1, 0, 1, 2, 2], True)
OTHER = Matrix.from_coo([0, 1, 4], [1, 4, 0], [3.0, 1.0, 2.0], nrows=N, ncols=N)

ARGUMENTS = {
    "G2": OTHER,
    "H": OTHER,
    "S": SET,
    "cover": EDGES,
    "distance": 1,
    "groups": NUMBERS,
    "k": 2,
    "labels": NUMBERS,
    "length": 3,
    "matching": EDGES,
    "n": 0,
    "node": 0,
    "node1": 0,
    "node2": 3,
    "nodes": [0, 1],
    "pairs": [(0, 3)],
    "seeds": [0, 4],
    "size": 3,
    "source": 0,
    "sources": [0],
    "target": 3,
    "targets": [3],
    "terminals": [0, 3],
    "u": 0,
    "v": 3,
    "values": NUMBERS,
    "within": EDGES,
}
PAIR = {"u": [0], "v": [3]}
PARTITION = {"S": COMMUNITIES}
SPECIAL = {
    "adamic_adar_index": PAIR,
    "cn_soundarajan_hopcroft": PAIR,
    "common_neighbor_centrality": PAIR,
    "effective_resistance": PAIR,
    "inter_community_edges": PARTITION,
    "intra_community_edges": PARTITION,
    "is_cover": PARTITION,
    "is_partition": PARTITION,
    "jaccard_coefficient": PAIR,
    "minimum_spanning_forest_per_group": {"groups": COMMUNITIES.T.new()},
    "modularity": PARTITION,
    "overlapping_modularity": PARTITION,
    "partition_quality": PARTITION,
    "preferential_attachment": PAIR,
    "ra_index_soundarajan_hopcroft": PAIR,
    "resource_allocation_index": PAIR,
    "within_inter_cluster": PAIR,
}

# Real results also for complex weights: only one triangle of a matrix taken to be Hermitian is read
READ_ONE_TRIANGLE = {
    "bethe_hessian_spectrum",
    "laplacian_spectrum",
    "magnetic_spectrum",
    "normalized_laplacian_spectrum",
}

# What a function may raise: the errors of the library, and these when the message says what to do
MESSAGES = [
    "Expected an undirected graph",
    "Expected a directed graph",
    "`root` must be provided",
    "`bipartite.maximum_matching` finds the most pairs",
    "`isolates` finds those without any edge",
]


FUNCTIONS = {
    name: func
    for module in [linalg, generators, algorithms.bipartite, algorithms]
    for name, func in sorted(vars(module).items())
    if inspect.isfunction(func) and not name.startswith("_")
}


def is_required(p):
    return p.default is p.empty and p.kind not in {p.VAR_KEYWORD, p.VAR_POSITIONAL}


def parameters(name):
    first, *rest = inspect.signature(FUNCTIONS[name]).parameters.values()
    return first, rest


def required(name):
    """A value for each parameter without a default, but for the graph."""
    names = [p.name for p in parameters(name)[1] if is_required(p)]
    unknown = [x for x in names if x not in ARGUMENTS]
    assert not unknown, f"add a value to `ARGUMENTS` for each of these, which `{name}` requires"
    return {x: SPECIAL.get(name, {}).get(x, ARGUMENTS[x]) for x in names}


GRAPH_ONLY = [name for name in FUNCTIONS if not any(map(is_required, parameters(name)[1]))]


def plain(x):
    """`x` in a form that `==` compares, but for the rounding of floats.

    A Vector or Matrix must have a name that says what it is, as it is printed with it: not "M_12",
    which is what python-graphblas calls one without a name, or "h_prev".
    """
    if isinstance(x, Graph):
        return type(x).__name__, list(x), plain(x.matrix.dup(name="matrix"))
    if isinstance(x, Vector | Matrix):
        assert not re.match("[A-Za-z](_|$)", x.name), x.name
        x = rowwise(x) if isinstance(x, Matrix) else x
        return x.shape, [plain(part) for part in x.to_coo()]
    if isinstance(x, dict):
        return {key: plain(value) for key, value in x.items()}
    if isinstance(x, np.ndarray) and x.ndim == 1 and x.dtype.kind == "c":
        return Unordered(x)  # the spectra that LAPACK gives in no set order
    if isinstance(x, np.ndarray | np.generic):
        return plain(x.tolist())
    if isinstance(x, float | complex):
        return pytest.approx(x, nan_ok=True)
    if isinstance(x, list | tuple | map | zip) or inspect.isgenerator(x):
        return [plain(part) for part in x]
    return x


def outcome(name, G, *messages, weighted=True):
    """What the function returns for `G`, or the error it raises if that is one to expect."""
    first, rest = parameters(name)
    kwargs = required(name)
    for p in rest:
        if p.name == "weighted":
            kwargs[p.name] = weighted
        elif p.name == "seed":
            kwargs[p.name] = 0
    try:
        return plain(FUNCTIONS[name]([G] if first.name == "graphs" else G, **kwargs))
    except GraphBlasAlgorithmException as exc:
        return type(exc).__name__, str(exc)
    except (TypeError, ValueError) as exc:
        if not any(message in str(exc) for message in [*MESSAGES, *messages]):
            raise
        return type(exc).__name__, str(exc)
    except ZeroDivisionError:
        return "ZeroDivisionError"


# Their time or memory grows with the square of the number of nodes, or faster.
FOR_SMALL_GRAPHS = """
adjacency_spectrum all_pairs_effective_resistance all_pairs_lengths_and_paths
effective_graph_resistance kemeny_constant
all_pairs_shortest_path average_shortest_path_length bethe_hessian_spectrum betweenness_centrality
center closeness_centrality closeness_vitality communicability
communicability_betweenness_centrality complement current_flow_betweenness_centrality
current_flow_closeness_centrality diameter directed_laplacian_matrix distances eccentricity
edge_betweenness_centrality edge_current_flow_betweenness_centrality estrada_index
floyd_warshall_predecessor_and_distance global_efficiency
global_reaching_centrality google_matrix gutman_index harmonic_centrality harmonic_diameter
hyper_wiener_index laplacian_spectrum load_centrality lowest_common_ancestors magnetic_spectrum
minimum_weight_full_matching modularity_matrix modularity_spectrum normalized_laplacian_spectrum
number_of_spanning_trees number_of_walks periphery radius schultz_index sigma simrank_similarity
subgraph_centrality transitive_closure wiener_index
"""


def test_what_is_for_small_graphs_says_so():
    """Anything else should finish on a graph of a million edges."""
    says = set()
    for name, func in FUNCTIONS.items():
        first_lines = inspect.getdoc(func).split("\nParameters\n")[0]
        if "small graph" in " ".join(first_lines.split()):
            says.add(name)
    listed = set(FOR_SMALL_GRAPHS.split())
    assert says == listed, (
        "Add to `FOR_SMALL_GRAPHS` the functions whose docstrings say 'small graphs': "
        f"{sorted(says - listed)}. Take out of it, or say so in the first part of the docstring: "
        f"{sorted(listed - says)}"
    )


def test_options_are_spelled_one_way():
    by_name = {"cutoff", "mask", "max_iter", "nstart", "seed", "tol", "weighted"}
    for name in FUNCTIONS:
        rest = {p.name: p.kind for p in parameters(name)[1]}
        assert not rest.keys() & {"copy", "is_weighted", "name", "node_ids"}, name
        for option in rest.keys() & by_name:
            assert rest[option] is inspect.Parameter.KEYWORD_ONLY, (name, option)


NODES = [
    (name, p.name)
    for name in FUNCTIONS
    for p in parameters(name)[1]
    if p.name in {"ends", "nodes", "sources", "targets", "terminals"} and name != "is_simple_path"
]


@pytest.mark.parametrize("cls", [Graph, DiGraph])
@pytest.mark.parametrize(("name", "parameter"), NODES)
def test_nodes_are_labels_or_a_vector_by_row(name, parameter, cls):
    edges = ACYCLIC if cls is DiGraph or name in vars(algorithms.bipartite) else CIRCUITS
    G = cls(matrix(edges, both_ways=cls is Graph), id_to_key=[3, 0, 1, 2, 4, 5])

    kwargs = required(name) | {p.name: 0 for p in parameters(name)[1] if p.name == "seed"}

    def answer(nodes):
        return plain(FUNCTIONS[name](G, **{**kwargs, parameter: nodes}))

    try:
        expected = answer([0, 2])
    except (GraphBlasAlgorithmException, TypeError) as exc:
        pytest.skip(str(exc))  # the other kind of graph has an answer
    rows = np.array([1, 3])
    assert answer(np.array([0, 2])) == answer({0, 2}) == answer(iter([0, 2])) == expected
    assert answer(Vector.from_coo(rows, True, size=N)) == expected
    assert answer(Vector.from_dense(np.isin(np.arange(N), rows))) == expected
    assert answer(Vector.from_coo(rows, 0, size=N)) == expected  # such as distances
    with pytest.raises(ValueError, match="size 5, but the graph has 6 nodes"):
        answer(Vector.from_coo(rows, True, size=N - 1))


@pytest.mark.parametrize("label", ["ab", ("a", "b"), frozenset("ab")], ids=type)
@pytest.mark.parametrize("cls", [Graph, DiGraph])
@pytest.mark.parametrize(
    ("name", "parameter"),
    [*NODES, *((name, "S") for name in FUNCTIONS if name.startswith("group_"))],
)
def test_one_node_is_not_a_list_of_nodes(name, parameter, cls, label):
    """Its items are nodes too, which would be used without an error."""
    if name == "bfs_layers":
        pytest.skip("takes one node as well")
    edges = ACYCLIC if cls is DiGraph or name in vars(algorithms.bipartite) else CIRCUITS
    G = cls(matrix(edges, both_ways=cls is Graph), id_to_key=[0, "a", 3, "b", label, 5])

    def call(nodes):
        lists = {"sources": ["a"], "targets": ["b"], "terminals": ["a"]}
        kwargs = {key: lists.get(key, value) for key, value in required(name).items()}
        return plain(FUNCTIONS[name](G, **{**kwargs, parameter: nodes}))

    try:
        call(["a", "b"])
    except (GraphBlasAlgorithmException, TypeError) as exc:
        pytest.skip(str(exc))  # the other kind of graph has an answer
    message = f"Expected a list of nodes; got {label!r}. For one node, give [{label!r}]"
    with pytest.raises(TypeError, match=re.escape(message)):
        call(label)


ENDS = [("u", "v"), ("source", "target")]
TWO_NODES = [
    (name, ends) for name in FUNCTIONS for ends in ENDS if required(name).keys() >= set(ends)
]


@pytest.mark.parametrize(("name", "ends"), TWO_NODES)
def test_pairs_need_an_order(name, ends):
    """A set of nodes would be paired in the order of the rows, or in no order at all."""
    G = Graph(matrix(CIRCUITS, both_ways=True), id_to_key=[3, 0, 1, 2, 4, 5])

    def answer(*nodes):
        kwargs = required(name) | dict(zip(ends, nodes, strict=True))
        return plain(FUNCTIONS[name](G, **kwargs))

    u, v = [4, 3], [0, 2]
    try:
        expected = answer(u, v)
    except TypeError:
        assert name not in SPECIAL
        pytest.skip("takes one pair")
    pairs = dict(zip(u, v, strict=True))
    assert answer(np.array(u), tuple(v)) == answer(iter(u), iter(v)) == expected
    assert answer(pairs.keys(), pairs.values()) == expected
    message = f"{ends[0]} and {ends[1]} are read as pairs, in order: give lists"
    for unordered in (set, frozenset, G.list_to_vector):
        for pair in [(unordered(u), v), (u, unordered(v)), (unordered(u), unordered(v))]:
            with pytest.raises(TypeError, match=message):
                answer(*pair)
    if name in SPECIAL:  # one label has a score with each node of a set
        assert answer(5, G.list_to_vector([2, 3])) == answer(5, [3, 2])
        assert answer(G.list_to_vector([2, 3]), 5) == answer([3, 2], 5)


CIRCUITS = ([0, 1, 2, 2, 3, 4, 5], [1, 2, 0, 3, 4, 5, 2])
ACYCLIC = ([0, 0, 1, 2, 3, 3], [1, 2, 3, 3, 4, 5])


def matrix(edges, dtype=float, *, both_ways=False):
    rows, cols = map(np.array, edges)
    values = np.arange(1, len(rows) + 1)
    if both_ways:
        rows, cols, values = np.r_[rows, cols], np.r_[cols, rows], np.r_[values, values]
    return Matrix.from_coo(rows, cols, values, dtype, nrows=N, ncols=N)


@pytest.mark.parametrize("edges", [CIRCUITS, ACYCLIC], ids=["circuits", "acyclic"])
@pytest.mark.parametrize("name", FUNCTIONS)
def test_a_matrix_is_a_directed_graph(name, edges):
    A = matrix(edges)
    expected = outcome(name, DiGraph(A))
    assert outcome(name, A) == expected
    assert outcome(name, A.T.new().T) == expected


# Without many equal weights, the order of the entries would seldom matter
MANY = ([4, 0, 2, 5, 1, 3, 0, 2, 4, 1], [5, 3, 1, 2, 4, 0, 5, 4, 0, 0])


@pytest.mark.parametrize(
    "weights", [np.arange(10) % 3 + 1.0, np.ones(10, bool)], ids=["weights", "none"]
)
@pytest.mark.parametrize("cls", [Graph, DiGraph])
@pytest.mark.parametrize("name", FUNCTIONS)
def test_a_matrix_stored_by_column(name, cls, weights, monkeypatch):
    """As one of a SciPy `csc_array` is, and by an option of SuiteSparse:GraphBLAS every new one."""
    if name == "fast_random_projection":
        pytest.skip("adds random numbers in FP32, and what is left near 0 depends on their order")
    rows, cols = MANY
    A = Matrix.from_coo(rows, cols, weights, nrows=N, ncols=N)
    if cls is Graph:
        A = binary.max(A | A.T).new()
    expected = outcome(name, cls(A))
    C = A.dup()
    C.ss.config["format"] = "by_col"
    assert outcome(name, cls(C)) == expected
    monkeypatch.setitem(gb.ss.config, "format", "by_col")
    assert outcome(name, cls(A)) == expected


SYMMETRIC = (
    "A Matrix is read as directed, even if symmetric. For an undirected graph pass `Graph(A)`."
)
# These need no such sentence: their edges, one way each or both, show how the matrix was read
GIVE_EDGES = """
bfs_labeled_edges contract edge_bfs line_graph strongest_neighbors transitive_closure
"""


def test_who_says_how_a_symmetric_matrix_is_read():
    """Whatever gives another answer for it than for the undirected graph, and no error."""
    differ = set()
    star = ([0] * 5, [1, 2, 3, 4, 5])  # a tree, which no walk covers
    for name, func in FUNCTIONS.items():
        first, rest = parameters(name)
        options = {"weighted": True, "seed": 0, "k": ARGUMENTS["k"]}
        kwargs = required(name) | {p.name: options[p.name] for p in rest if p.name in options}
        for edges in [CIRCUITS, ACYCLIC, star]:
            A = matrix(edges, both_ways=True)
            try:
                got, expected = (
                    plain(func([G] if first.name == "graphs" else G, **kwargs))
                    for G in [A, Graph(A)]
                )
            except (GraphBlasAlgorithmException, TypeError, ValueError):
                continue
            if isinstance(expected, tuple) and expected[0] == "Graph":
                got, expected = got[1:], expected[1:]  # the kind of graph tells, and does no harm
            if got != expected:
                differ.add(name)
    says = {name for name, func in FUNCTIONS.items() if SYMMETRIC in " ".join(func.__doc__.split())}
    need = differ - set(GIVE_EDGES.split())
    assert says == need, f"those on the right lack in their docstring: {SYMMETRIC}"


@pytest.mark.parametrize(
    ("cls", "edges"), [(Graph, CIRCUITS), (DiGraph, CIRCUITS), (DiGraph, ACYCLIC)]
)
@pytest.mark.parametrize("name", FUNCTIONS)
def test_complex_weights(name, cls, edges):
    """A function that uses the weights refuses complex ones or keeps their imaginary parts."""
    A = matrix(edges, both_ways=cls is Graph)
    rows, cols, values = A.to_coo()
    G = cls(Matrix.from_coo(rows, cols, values + values**2 * 1j, nrows=N, ncols=N))
    answer = repr(outcome(name, G, "must be real numbers, not complex"))
    if name not in READ_ONE_TRIANGLE:
        uses_weights = outcome(name, cls(A)) != outcome(name, cls((A**2).new()))
        assert not uses_weights or re.search(r"\dj|not complex", answer), (
            f"`{name}` uses the weights but loses the imaginary parts of complex ones. Refuse "
            "them with `check_real` or, if the result is real because only one triangle of a "
            "matrix that is taken to be Hermitian is read, add the name to `READ_ONE_TRIANGLE`"
        )


# What is about the weights themselves, and what returns a graph with the weights that it was given
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("name", FUNCTIONS)
def test_infinite_and_nan_weights_give_no_warning(name):
    """NumPy warns of inf - inf and inf / inf, which tells a user nothing they can do."""
    inf, nan = np.inf, np.nan
    for weights in [[-inf, 1, inf, 1, 1, inf], [1, inf, 1, 1, inf, 1], [nan] * 6]:
        rows, cols = ACYCLIC
        for cls in [Graph, DiGraph]:
            both_ways = [rows + cols, cols + rows, 2 * weights]
            edges = both_ways if cls is Graph else [rows, cols, weights]
            with contextlib.suppress(ValueError, NotImplementedError):  # that they must be finite
                outcome(name, cls(Matrix.from_coo(*edges, nrows=N, ncols=N)))


READ_WEIGHTS = """
maximum_flow maximum_spanning_forest minimum_cut minimum_spanning_forest strongest_neighbors
tournament_matrix

cartesian_product compose compose_all contract contracted_nodes disjoint_union disjoint_union_all
ego_graph k_core k_corona k_shell k_truss lexicographic_product moral_graph reverse steiner_tree
union_all
"""


@pytest.mark.parametrize(
    ("cls", "edges"), [(Graph, CIRCUITS), (DiGraph, CIRCUITS), (DiGraph, ACYCLIC)]
)
@pytest.mark.parametrize("name", [name for name in FUNCTIONS if name not in READ_WEIGHTS.split()])
def test_weights_can_be_left_out(name, cls, edges):
    """With `weighted=False` or, where there is no such option, always."""
    G = cls(matrix(edges, both_ways=cls is Graph))
    rows, cols, _ = G.matrix.to_coo(values=False)
    without = cls.from_coo(rows, cols, nodes=range(N))
    assert outcome(name, G, weighted=False) == outcome(name, without, weighted=False)


@pytest.mark.parametrize("dtype", [bool, int, float])
@pytest.mark.parametrize("cls", [Graph, DiGraph])
@pytest.mark.parametrize("name", FUNCTIONS)
def test_no_edges(name, cls, dtype):
    outcome(name, cls(Matrix(dtype, N, N)), "must not contain infs or NaNs")


@pytest.mark.parametrize("cls", [Graph, DiGraph])
@pytest.mark.parametrize("name", GRAPH_ONLY)
def test_no_nodes(name, cls):
    outcome(name, cls(Matrix(float, 0, 0)), "Without nodes there is no largest core number")


# Each parameter with a Vector or a Matrix for the nodes of the graph
OPTIONAL = {"T", "core", "dangling", "nstart", "personalization", "source_values"}
GRAPHS_AND_EDGES = {"G2", "H", "cover", "matching"}
SIZED = [
    (name, p.name)
    for name in FUNCTIONS
    for p in parameters(name)[1]
    if p.name in OPTIONAL
    or (p.name not in GRAPHS_AND_EDGES and isinstance(required(name).get(p.name), Vector | Matrix))
]
BIPARTITE = Graph(matrix(ACYCLIC, both_ways=True))  # for the function that looks


@pytest.mark.parametrize("value", [[1, 1, 0, 0, 0, 1], dict.fromkeys(range(N), 1)], ids=type)
@pytest.mark.parametrize(("name", "parameter"), SIZED)
def test_neither_a_list_nor_a_dict(name, parameter, value):
    if name.startswith("group_"):
        pytest.skip("takes a list of labels too")
    message = rf"^(`{parameter}` must be|Expected) .*(Vector|Matrix)"
    with pytest.raises(TypeError, match=message):
        FUNCTIONS[name](BIPARTITE, **{**required(name), parameter: value})


@pytest.mark.parametrize("n", [N - 1, N + 1])
@pytest.mark.parametrize(("name", "parameter"), SIZED)
def test_a_vector_or_matrix_for_another_graph(name, parameter, n):
    kwargs = {parameter: NUMBERS, **required(name)}
    kwargs[parameter] = value = kwargs[parameter].dup()
    value.resize(*(n if size == N else size for size in value.shape))
    message = rf"^`{parameter}` has (size|nrows|ncols) {n}, but the graph has {N} nodes$"
    with pytest.raises(ValueError, match=message):
        FUNCTIONS[name](BIPARTITE, **kwargs)


@pytest.mark.parametrize("name", [name for name, parameter in SIZED if parameter == "within"])
def test_within_needs_a_row_for_each_node(name):
    kwargs = required(name)
    kwargs["within"] = within = kwargs["within"].dup()
    within.resize(N + 1, N)
    with pytest.raises(ValueError, match=f"^`within` has nrows {N + 1}, but the graph has {N} "):
        FUNCTIONS[name](BIPARTITE, **kwargs)


@pytest.mark.parametrize("weighted", [False, True])
def test_a_kind_of_degree_that_there_is_not(weighted):
    G = DiGraph(matrix(CIRCUITS))
    for name in ["average_neighbor_degree", "average_degree_connectivity"]:
        for parameter in ["source", "target"]:
            with pytest.raises(ValueError, match="got 'nope'"):
                FUNCTIONS[name](G, **{parameter: "nope"}, weighted=weighted)
    for parameter in ["x", "y"]:
        with pytest.raises(ValueError, match="got 'nope'"):
            algorithms.degree_mixing(G, **{parameter: "nope"}, weighted=weighted)
