try:
    import networkx as nx
except ImportError:

    class NetworkXError(Exception):
        pass

    class NetworkXException(Exception):
        pass

    class NetworkXNotImplemented(Exception):
        pass

    class NetworkXNoPath(Exception):
        pass

    class NetworkXPointlessConcept(Exception):
        pass

    class NetworkXUnbounded(Exception):
        pass

    class NodeNotFound(Exception):
        pass

    class PowerIterationFailedConvergence(Exception):
        pass

else:
    from networkx import (
        NetworkXError,
        NetworkXException,
        NetworkXNoPath,
        NetworkXNotImplemented,
        NetworkXPointlessConcept,
        NetworkXUnbounded,
        NodeNotFound,
        PowerIterationFailedConvergence,
    )
