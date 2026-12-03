class GraphBlasAlgorithmException(Exception):
    pass


class ConvergenceFailure(GraphBlasAlgorithmException):
    pass


class EmptyGraphError(GraphBlasAlgorithmException):
    pass


class PointlessConcept(GraphBlasAlgorithmException):
    pass


class NoPath(GraphBlasAlgorithmException):
    pass


class Unbounded(GraphBlasAlgorithmException):
    pass


class IntegerOverflowError(OverflowError, NotImplementedError):
    """A sum of 64-bit integers could reach 2**63, where it would wrap.

    NetworkX adds integer weights as Python integers, which do not wrap. To a direct caller this
    is an OverflowError. NetworkX's dispatcher takes it as NotImplementedError and tries the next
    backend it is configured to, which answers exactly when it is NetworkX.
    """
