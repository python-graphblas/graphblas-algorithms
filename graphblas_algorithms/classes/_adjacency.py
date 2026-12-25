"""A graph's matrix in the shape that NetworkX's views and algorithms read: dicts of dicts."""

from bisect import bisect_left
from collections.abc import Mapping


class Data(dict):
    """The data of a node or an edge, which refuses changes: they would not reach the graph."""

    __slots__ = ()

    def _refuse(self, *args, **kwargs):
        raise TypeError(
            "the data of a ga.Graph is read-only here. For another weight of an edge, make a new "
            "graph: `G = G.with_edges([u], [v], [weight])`. To change a node's data, use "
            "nx.set_node_attributes, and G.to_networkx() for a graph that can be changed"
        )

    __setitem__ = __delitem__ = __ior__ = _refuse
    clear = pop = popitem = setdefault = update = _refuse

    def __reduce__(self):
        return dict, (dict(self),)  # a copy is an ordinary dict


NO_DATA = Data()


class Nodes(Mapping):
    """`{node: {attribute: value}}`, from `node_attrs`, `{attribute: {node: value}}`."""

    def __init__(self, key_to_id, node_attrs):
        self._key_to_id = key_to_id
        self._node_attrs = node_attrs

    def __iter__(self):
        return iter(self._key_to_id)

    def __len__(self):
        return len(self._key_to_id)

    def __getitem__(self, node):
        self._key_to_id[node]  # the KeyError of an absent node
        if not self._node_attrs:
            return NO_DATA
        return Data({name: col[node] for name, col in self._node_attrs.items() if node in col})


class Adjacency(Nodes):
    """`{node: {neighbor: edge data}}`, one row of `A` for each node.

    It copies `A`, since reading a row out of a Matrix takes many times longer than out of an array.
    """

    def __init__(self, G, A):
        super().__init__(G._key_to_id, {})
        self._id_to_key = G.id_to_key
        self._weight = G._weight
        self._indptr, self._cols, self._values = A.to_csr()  # sorted by column
        if self._weight is None:
            self._values = None

    def __getitem__(self, node):
        i = self._key_to_id[node]
        return Neighbors(self, int(self._indptr[i]), int(self._indptr[i + 1]))


class Neighbors(Mapping):
    """`{neighbor: edge data}`, the entries `start` to `stop` of an `Adjacency`."""

    __slots__ = ("_adj", "_start", "_stop")

    def __init__(self, adj, start, stop):
        self._adj = adj
        self._start = start
        self._stop = stop

    def __len__(self):
        return self._stop - self._start

    def __iter__(self):
        cols = self._adj._cols[self._start : self._stop].tolist()
        return map(self._adj._id_to_key.__getitem__, cols)

    def __getitem__(self, node):
        adj = self._adj
        i = adj._key_to_id[node]
        k = bisect_left(adj._cols, i, self._start, self._stop)
        if k == self._stop or adj._cols[k] != i:
            raise KeyError(node)
        return NO_DATA if adj._weight is None else Data({adj._weight: adj._values[k].item()})

    def copy(self):
        return dict(self.items())

    # Mapping's look up each neighbor in turn
    def items(self):
        return dict(zip(self, self.values(), strict=True)).items()

    def values(self):
        weight = self._adj._weight
        if weight is None:
            return [NO_DATA] * len(self)
        return [Data({weight: val}) for val in self._adj._values[self._start : self._stop].tolist()]

    def __repr__(self):
        return repr(dict(self.items()))
