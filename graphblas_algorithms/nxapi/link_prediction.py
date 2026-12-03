from itertools import islice, repeat
from math import log
from operator import eq

import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._node_attributes import MISSING
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import can_run, reads_node_attribute
from .assortativity.mixing import carrying, check_rule, node_attribute, node_attribute_rule
from .exception import NetworkXAlgorithmError, NodeNotFound

__all__ = [
    "adamic_adar_index",
    "cn_soundarajan_hopcroft",
    "common_neighbor_centrality",
    "jaccard_coefficient",
    "preferential_attachment",
    "ra_index_soundarajan_hopcroft",
    "resource_allocation_index",
    "within_inter_cluster",
]

# Each function returns a generator of `(u, v, score)`, as NetworkX's do: `ebunch` is checked
# when the function is called and scored when the generator is first read, and a pair that
# cannot be scored raises when the generator reaches it. The pairs of a list `ebunch`, and the
# graph, are taken when the function is called, where NetworkX reads them again as its
# generator is read.


def _check(G, ebunch):
    """NetworkX's check of `ebunch`, in its order: each pair's u, then its v."""
    for u, v in ebunch:
        if u not in G:
            raise NodeNotFound(f"Node {u} not in G.")
        if v not in G:
            raise NodeNotFound(f"Node {v} not in G.")


def _nothing():
    yield from ()


def _predict(G, ebunch, score, triples, check=None):
    """The triples for the pairs of `ebunch`, or of every non-edge when it is None.

    `score` is the kernel, over node ids; `triples` turns its scores into what NetworkX yields.
    `check(G, uids, vids)`, given, is called on the call with the pairs' ids, or with None for
    every non-edge, to raise NotImplementedError for pairs left to NetworkX.
    """
    if ebunch is None:
        if check is not None:
            check(G, None, None)
        return _non_edges(G, score, triples)
    if iter(ebunch) is ebunch:
        # NetworkX reads `ebunch` twice, to check it and then to score it, so an iterator that
        # can be read once is used up by the check and nothing is scored.
        _check(G, ebunch)
        return _nothing()
    key_to_id = G._key_to_id
    try:
        us = [u for u, _ in ebunch]
        vs = [v for _, v in ebunch]
        uids = np.fromiter(map(key_to_id.__getitem__, us), np.int64, len(us))
        vids = np.fromiter(map(key_to_id.__getitem__, vs), np.int64, len(vs))
    except Exception as exc:
        error = exc
    else:
        if check is not None:
            check(G, uids, vids)
        return _pairs(G, us, vs, uids, vids, score, triples)
    _check(G, ebunch)  # raises what NetworkX raises first
    raise error


def _pairs(G, us, vs, uids, vids, score, triples):
    yield from triples(us, vs, score(G, uids, vids), uids, vids)


def _non_edges(G, score, triples):
    """Every pair of nodes without an edge, in the order of NetworkX's `non_edges`.

    Its set operations are repeated over the same keys, built in the same order, so the sets
    hand out the nodes in the same order. Each node's pairs are scored together.
    """
    key_to_id = G._key_to_id
    id_to_key = G.id_to_key
    keys = [id_to_key[i] for i in range(len(G))]
    indptr, cols, _ = G._A.to_csr()
    nodes = set(G)
    while nodes:
        u = nodes.pop()
        i = key_to_id[u]
        neighbors = set(map(keys.__getitem__, cols[indptr[i] : indptr[i + 1]].tolist()))
        others = nodes - neighbors
        if not others:
            continue
        vids = np.fromiter(map(key_to_id.__getitem__, others), np.int64, len(others))
        yield from triples(repeat(u, len(others)), others, score(G, i, vids), i, vids)


def _python(values, zero):
    """`values` as a list of Python numbers, with the int 0 where `zero` is True."""
    if not zero.any():
        return values.tolist()
    rv = np.zeros(len(values), object)  # int zeros
    keep = ~zero
    rv[keep] = values[keep]
    return rv.tolist()


def _until(us, vs, values, stop, error):
    """The triples before position `stop`, then `error` raised; all of them if `stop` is None."""
    if stop is None:
        yield from zip(us, vs, values, strict=True)
        return
    yield from islice(zip(us, vs, values, strict=True), stop)
    raise error


def _first(mask):
    return int(np.argmax(mask)) if mask.any() else None


def _sums(us, vs, values, uids, vids):
    # A sum over no common neighbors is NetworkX's `sum(())`, the int 0.
    return zip(us, vs, _python(values, values == 0), strict=True)


def _log_one_division():
    """The error of NetworkX's `1 / log(degree)` at degree 1, in this Python's words."""
    try:
        1 / log(1)
    except ZeroDivisionError as exc:
        return ZeroDivisionError(*exc.args)


def _adamic_adar_sums(us, vs, values, uids, vids):
    # inf marks a common neighbor of degree 1, where NetworkX divides by log(1).
    stop = _first(np.isinf(values))
    error = _log_one_division() if stop is not None else None
    return _until(us, vs, _python(values, values == 0), stop, error)


def _ratios(us, vs, values, uids, vids):
    # NaN marks two nodes without neighbors, which NetworkX scores as the int 0.
    return zip(us, vs, _python(values, np.isnan(values)), strict=True)


def _products(us, vs, values, uids, vids):
    return zip(us, vs, values.tolist(), strict=True)


def _centralities(us, vs, values, uids, vids):
    stop = _first(uids == vids)
    error = NetworkXAlgorithmError("Self loops are not supported")
    return _until(us, vs, values.tolist(), stop, error)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def resource_allocation_index(G, ebunch=None):
    G = to_undirected_graph(G)
    return _predict(G, ebunch, algorithms.resource_allocation_index, _sums)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def jaccard_coefficient(G, ebunch=None):
    G = to_undirected_graph(G)
    return _predict(G, ebunch, algorithms.jaccard_coefficient, _ratios)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def adamic_adar_index(G, ebunch=None):
    G = to_undirected_graph(G)
    return _predict(G, ebunch, algorithms.adamic_adar_index, _adamic_adar_sums)


def _plain_alpha(bound):
    # NetworkX computes with `alpha` as given, so another type of number gives another type of
    # answer, such as a numpy scalar; any `alpha` equal to 1 counts common neighbors instead.
    alpha = bound["alpha"]
    if type(alpha) in {int, float, bool} or alpha == 1:
        return None
    return "common_neighbor_centrality computes with an int or float `alpha`; networkx serves it"


@can_run(_plain_alpha)
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def common_neighbor_centrality(G, ebunch=None, alpha=0.8):
    # A direct call does not pass through `can_run`.
    if (reason := _plain_alpha({"alpha": alpha})) is not None:
        raise NotImplementedError(reason)
    G = to_undirected_graph(G)

    def score(G, u, v):
        return algorithms.common_neighbor_centrality(G, u, v, alpha=alpha)

    return _predict(G, ebunch, score, _centralities)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def preferential_attachment(G, ebunch=None):
    G = to_undirected_graph(G)
    return _predict(G, ebunch, algorithms.preferential_attachment, _products)


# The community names read a node attribute, which the conversion carries (`reads_node_attribute`).
# NetworkX looks up the community of `u`, then of `v`, and only where the two are equal those of
# the common neighbors; a node without the attribute raises NetworkXAlgorithmError there, when
# the generator reaches the pair.

# Types whose `==` is a dict's equality of keys, as the conversion numbers the values, and never
# raises. NumPy's values are not among them: `np.bool_(True) == 2**70` raises OverflowError.
_PLAIN = frozenset({int, bool, float, complex, str, bytes, type(None)})


def _plain(value):
    cls = type(value)
    if cls in _PLAIN:
        return True
    if cls is tuple or cls is frozenset:
        return all(map(_plain, value))
    return False


def _communities(G, community, name):
    """Each node's community as NetworkX compares them (`algorithms.Communities`).

    NetworkX compares two communities with `==`. For the plain types above that is the
    equality by which the conversion numbered the values, but for a value not equal to itself
    (NaN), which NetworkX finds equal to nothing. Other values are left to NetworkX.
    """
    record = node_attribute(G, community, name)

    def compute():
        # The types in the order nodes first hold them, so that the same one is named each time.
        for cls in dict.fromkeys(map(type, record.objects)):
            if cls is type(MISSING) or cls in _PLAIN:
                continue
            held = (value for value in record.objects if type(value) is cls)
            if cls in {tuple, frozenset} and all(map(_plain, held)):
                continue
            raise NotImplementedError(
                f"{name} compares communities such as {cls.__name__} values with `==`, which "
                "may differ from how a dict compares keys, or raise; networkx serves it"
            )
        codes = record.codes.to_dense(fill_value=-1, dtype=np.int64)
        # NaN: NetworkX's `==` finds it equal to nothing, itself included.
        unequal = [code for code, value in enumerate(record.values) if not eq(value, value)]
        if unequal:
            codes[np.isin(codes, unequal)] = -2
        return algorithms.communities(G, codes)

    return G._cacheit(("communities", community), compute)


def _no_community(node, community):
    """NetworkX's error for `node` without the attribute, raised from its KeyError."""
    error = NetworkXAlgorithmError(f"No community information available for Node {node}")
    error.__cause__ = KeyError(community)
    return error


def _one_missing_named(communities, community, name):
    """The `check` of `_predict`: which node NetworkX names must follow from the pairs.

    Where two or more common neighbors of a pair lack the attribute, NetworkX names the first
    in the order of a set it builds from its adjacency, which a matrix does not keep; such a
    pair, if it is the first that raises, is left to NetworkX. With every non-edge, so is any
    node with a community and two or more neighbors without one, which such a pair needs.
    """
    reason = (
        f"{name} may meet two nodes without community {community!r} in one pair, and which "
        "NetworkX names follows the order of its sets; networkx serves it"
    )

    def check(G, uids, vids):
        if communities.missing is None:
            return
        if uids is None:
            if algorithms.missing_neighbors(G, communities).max(initial=0) > 1:
                raise NotImplementedError(reason)
            return
        misses = algorithms.community_misses(G, uids, vids, communities)
        stop = _first(misses != 0)
        if stop is not None and misses[stop] > 1:
            raise NotImplementedError(reason)

    return check


def _community_triples(G, communities, community, convert):
    """The `triples` of a community name, stopped where NetworkX raises for a missing value.

    `convert(values, uids, vids)` gives the Python numbers NetworkX yields from the scores.
    """

    def triples(us, vs, values, uids, vids):
        misses = algorithms.community_misses(G, uids, vids, communities)
        stop = None if misses is None else _first(misses != 0)
        if stop is None:
            return zip(us, vs, convert(values, uids, vids), strict=True)
        us = list(us)
        vs = list(vs)
        if misses[stop] == -1:
            node = us[stop]
        elif misses[stop] == -2:
            node = vs[stop]
        else:
            uid = uids if np.ndim(uids) == 0 else uids[stop]
            wid = algorithms.missing_common_neighbor(G, uid, vids[stop], communities)
            node = G.id_to_key[wid]
        error = _no_community(node, community)
        return _until(us, vs, convert(values, uids, vids), stop, error)

    return triples


def _community_predict(name, G, ebunch, community, kernel, convert):
    """The triples of a community name for the converted `G`."""
    communities = _communities(G, community, name)

    def score(G, u, v):
        return kernel(G, u, v, communities)

    def numbers(values, uids, vids):
        return convert(communities, values, uids, vids)

    triples = _community_triples(G, communities, community, numbers)
    return _predict(G, ebunch, score, triples, _one_missing_named(communities, community, name))


def _counts(communities, values, uids, vids):
    return values.tolist()


def _community_sums(communities, values, uids, vids):
    # An empty sum, or a pair of two communities, is NetworkX's int 0.
    return _python(values, values == 0)


def _cluster_ratios(communities, values, uids, vids):
    # A pair of two communities is NetworkX's int 0; else a float, 0.0 included.
    return _python(values, ~algorithms.same_community(communities, uids, vids))


_cn_rule = node_attribute_rule("cn_soundarajan_hopcroft", param="community")


@can_run(_cn_rule)
@reads_node_attribute
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def cn_soundarajan_hopcroft(G, ebunch=None, community="community"):
    name = "cn_soundarajan_hopcroft"
    check_rule(_cn_rule, G=G, community=community)
    G = to_undirected_graph(carrying(G, community, name))
    kernel = algorithms.cn_soundarajan_hopcroft
    return _community_predict(name, G, ebunch, community, kernel, _counts)


_ra_rule = node_attribute_rule("ra_index_soundarajan_hopcroft", param="community")


@can_run(_ra_rule)
@reads_node_attribute
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def ra_index_soundarajan_hopcroft(G, ebunch=None, community="community"):
    name = "ra_index_soundarajan_hopcroft"
    check_rule(_ra_rule, G=G, community=community)
    G = to_undirected_graph(carrying(G, community, name))
    kernel = algorithms.ra_index_soundarajan_hopcroft
    return _community_predict(name, G, ebunch, community, kernel, _community_sums)


def _plain_delta(bound):
    # NetworkX adds `delta` to a count and divides by the sum: in float64 for a float, and
    # exactly for an int, which float64 matches below 2**52. Another type of number gives
    # another type of answer.
    delta = bound["delta"]
    if type(delta) in {float, bool} or type(delta) is int and delta < 2**52:
        return None
    return (
        "within_inter_cluster computes with a float `delta`, or an int below 2**52; networkx "
        "serves it"
    )


_within_rule = node_attribute_rule("within_inter_cluster", param="community")


@can_run(_within_rule, _plain_delta)
@reads_node_attribute
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def within_inter_cluster(G, ebunch=None, delta=0.001, community="community"):
    name = "within_inter_cluster"
    check_rule(_within_rule, G=G, community=community)
    check_rule(_plain_delta, delta=delta)
    if delta <= 0:
        raise NetworkXAlgorithmError("Delta must be greater than zero")
    G = to_undirected_graph(carrying(G, community, name))

    def kernel(G, u, v, communities):
        return algorithms.within_inter_cluster(G, u, v, communities, delta)

    return _community_predict(name, G, ebunch, community, kernel, _cluster_ratios)
