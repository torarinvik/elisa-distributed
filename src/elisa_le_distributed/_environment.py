"""Where this process stands in its group, read from the environment its launcher set."""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

# The port rank 0 listens on when the environment names none, the one PyTorch's launchers use too.
DEFAULT_PORT: Final = 29500


@dataclass(frozen=True)
class Placement:
    """This process's rank among `size` processes, its rank among those on its own machine, and where rank 0
    listens."""
    rank: int
    size: int
    local_rank: int
    address: str
    port: int


def placement_from_environment(environment: Mapping[str, str] | None = None) -> Placement:
    """The placement that RANK, WORLD_SIZE, LOCAL_RANK, MASTER_ADDR and MASTER_PORT describe.

    These are the variables `python -m elisa_le_distributed.launch`, PyTorch's
    launchers and Kubernetes training operators set. With none of them, the
    process is a group of its own. MASTER_ADDR may be left out only then.
    """
    environment = os.environ if environment is None else environment
    if "RANK" not in environment and "WORLD_SIZE" not in environment:
        return Placement(rank=0, size=1, local_rank=0, address=environment.get("MASTER_ADDR", "127.0.0.1"),
                         port=_number(environment, "MASTER_PORT", DEFAULT_PORT))
    for name in ("RANK", "WORLD_SIZE"):
        if name not in environment:
            raise ValueError(f"{name} is missing: RANK and WORLD_SIZE name a process's place together")
    rank, size = _number(environment, "RANK"), _number(environment, "WORLD_SIZE")
    if size < 1 or not 0 <= rank < size:
        raise ValueError(f"RANK must lie from 0 below WORLD_SIZE, and WORLD_SIZE must be at least 1; "
                         f"found RANK={rank} and WORLD_SIZE={size}")
    if size > 1 and "MASTER_ADDR" not in environment:
        raise ValueError("MASTER_ADDR is missing: every process of a group of more than one must know where rank 0 "
                         "listens; under Slurm, set it to the first host of the job, for example "
                         "MASTER_ADDR=$(scontrol show hostnames \"$SLURM_JOB_NODELIST\" | head -n 1)")
    return Placement(rank=rank, size=size, local_rank=_number(environment, "LOCAL_RANK", 0),
                     address=environment.get("MASTER_ADDR", "127.0.0.1"),
                     port=_number(environment, "MASTER_PORT", DEFAULT_PORT))


def device_from_environment(default: str = "cpu", environment: Mapping[str, str] | None = None) -> str:
    """The device this process trains on: the one ELISA_DEVICE names, which `launch --devices` sets for each
    process, or `default` where it is unset. A group's processes may each train on a device of their own."""
    environment = os.environ if environment is None else environment
    return environment.get("ELISA_DEVICE") or default


def secret_from_environment(environment: Mapping[str, str] | None = None) -> str | None:
    """The secret that every process of the group knows, from ELISA_GROUP_SECRET, or None where it is unset or empty."""
    return (os.environ if environment is None else environment).get("ELISA_GROUP_SECRET") or None


def listens_everywhere(environment: Mapping[str, str] | None = None) -> bool:
    """Whether ELISA_GROUP_EVERYWHERE asks the group to listen at every address of its machines without a secret."""
    return bool(_number(os.environ if environment is None else environment, "ELISA_GROUP_EVERYWHERE", 0))


def _number(environment: Mapping[str, str], name: str, default: int | None = None) -> int:
    """The whole number the variable `name` holds, or `default` where it is unset. Without a default it must be set."""
    if default is not None and name not in environment:
        return default
    try:
        return int(environment[name])
    except ValueError:
        raise ValueError(f"{name} must be a whole number, not {environment[name]!r}") from None
