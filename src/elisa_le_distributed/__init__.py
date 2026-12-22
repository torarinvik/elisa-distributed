"""Train Elisa Learn networks across processes, machines and devices."""

from ._environment import DEFAULT_PORT, Placement, device_from_environment, placement_from_environment
from ._group import DEFAULT_TIMEOUT, GroupError, ProcessGroup
from ._shards import shard_bounds

__all__ = ["DEFAULT_PORT", "DEFAULT_TIMEOUT", "DataParallelNetwork", "DistributedPopulation", "GroupError", "Placement",
           "ProcessGroup", "TrainingCancelled", "device_from_environment", "placement_from_environment", "shard_bounds"]


def __getattr__(name):
    """Import the classes that train with Elisa Learn when first asked for, so that the process group
    and the launcher work without it."""
    if name == "DistributedPopulation":
        from ._population import DistributedPopulation
        return DistributedPopulation
    if name == "DataParallelNetwork":
        from ._data_parallel import DataParallelNetwork
        return DataParallelNetwork
    if name == "TrainingCancelled":
        from ._shared_blocks import TrainingCancelled
        return TrainingCancelled
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
