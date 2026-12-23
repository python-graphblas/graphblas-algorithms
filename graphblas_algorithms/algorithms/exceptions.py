class GraphBlasAlgorithmException(Exception):
    pass


class ConvergenceFailure(GraphBlasAlgorithmException):
    """An iteration took `max_iter` steps and its last change was still not below `tol`.

    Or it came to a stop at something that is not an answer, such as all zeros.

    `iterations` is the number of steps taken, `change` the size of the last one, and `result`
    what the function would have returned had it stopped there. The last two may be None.
    """

    def __init__(self, iterations, change=None, result=None):
        super().__init__(iterations, change, result)
        self.iterations = iterations
        self.change = change
        self.result = result

    def __str__(self):
        message = f"did not converge in {self.iterations} iterations"
        if self.change != self.change:  # NaN
            message += "; the result is NaN, as a weight that is NaN, inf or very large can make it"
        elif self.change is not None:
            message += f"; the last one changed the result by {self.change:.3g}"
        return message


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
