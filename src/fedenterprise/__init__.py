"""fedenterprise: federated learning and secure aggregation for enterprise decision systems."""
from .fedsim import Client, FedResult, aggregate, make_demo_clients, run_federated
from .secagg import SecAggSession, secure_sum

__version__ = "0.1.0"
__all__ = [
    "Client", "FedResult", "aggregate", "make_demo_clients", "run_federated",
    "SecAggSession", "secure_sum",
]
