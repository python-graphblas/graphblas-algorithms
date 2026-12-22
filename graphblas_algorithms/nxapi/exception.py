try:
    import networkx as nx
except ImportError:

    class AmbiguousSolution(Exception):
        pass

    class ExceededMaxIterations(Exception):
        pass

    class NetworkXAlgorithmError(Exception):
        pass

    class NetworkXError(Exception):
        pass

    class NetworkXException(Exception):
        pass

    class NetworkXNoCycle(Exception):
        pass

    class NetworkXNotImplemented(Exception):
        pass

    class NetworkXNoPath(Exception):
        pass

    class NetworkXPointlessConcept(Exception):
        pass

    class NetworkXUnbounded(Exception):
        pass

    class NetworkXUnfeasible(Exception):
        pass

    class NodeNotFound(Exception):
        pass

    class PowerIterationFailedConvergence(Exception):
        pass

else:
    from networkx import (
        AmbiguousSolution,
        ExceededMaxIterations,
        NetworkXAlgorithmError,
        NetworkXError,
        NetworkXException,
        NetworkXNoCycle,
        NetworkXNoPath,
        NetworkXNotImplemented,
        NetworkXPointlessConcept,
        NetworkXUnbounded,
        NetworkXUnfeasible,
        NodeNotFound,
        PowerIterationFailedConvergence,
    )
