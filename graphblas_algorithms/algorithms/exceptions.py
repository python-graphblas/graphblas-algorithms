from math import isfinite


class GraphBlasAlgorithmException(Exception):
    pass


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
    pass


class PointlessConcept(GraphBlasAlgorithmException):
    pass


class NoPath(GraphBlasAlgorithmException):
    pass


class NotBipartite(GraphBlasAlgorithmException):
    pass


class NotIndependent(GraphBlasAlgorithmException):
    pass


class Unbounded(GraphBlasAlgorithmException):
    pass
