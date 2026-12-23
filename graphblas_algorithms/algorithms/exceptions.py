from math import isfinite


class GraphBlasAlgorithmException(Exception):
    """What the other exceptions here are too, so `except` with this one catches them all."""


class ConvergenceFailure(GraphBlasAlgorithmException):
    """An iteration took `max_iter` steps and its last change was still not below `tol`.

    Or it came to a stop at something that is not an answer, such as all zeros.

    `iterations` is the number of steps allowed, `change` the size of the last one, `result` what
    the function would have returned had it stopped there, and `hint` what may be the reason. The
    last three may be None.
    """

    def __init__(self, iterations, change=None, result=None, hint=None):
        super().__init__(iterations, change, result, hint)
        self.iterations = iterations
        self.change = change
        self.result = result
        self.hint = hint

    def __str__(self):
        message = f"did not converge in {self.iterations} iterations"
        if self.change is not None and isfinite(self.change):
            message += f"; the last one changed the result by {self.change:.3g}"
        return f"{message}. {self.hint}" if self.hint else message


class EmptyGraphError(GraphBlasAlgorithmException):
    """The graph has no edges, and without any there is no answer."""


class PointlessConcept(GraphBlasAlgorithmException):
    """The question has no meaning for this graph, mostly as it has no nodes."""


class NoPath(GraphBlasAlgorithmException):
    """No path leads from one node to another, or no walk takes every edge once."""


class NotBipartite(GraphBlasAlgorithmException):
    """The nodes cannot be divided in two sets so that every edge goes from one to the other."""


class NotDistanceRegular(GraphBlasAlgorithmException):
    """The graph has no intersection array; see `intersection_array`."""


class NotIndependent(GraphBlasAlgorithmException):
    """Two of the given nodes are neighbors, or one has a self-loop."""


class Unbounded(GraphBlasAlgorithmException):
    """There is no end to it: a cycle can be taken again and again, or a flow has no limit."""
