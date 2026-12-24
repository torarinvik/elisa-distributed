"""Where this process stands in its group, which the library reads from the environment its launcher set."""
from __future__ import annotations

import os
from ctypes import Structure, byref, c_uint32, create_string_buffer
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from ._transport_library import transport

if TYPE_CHECKING:
    from collections.abc import Mapping

# The port rank 0 listens on when the environment names none, the one PyTorch's launchers use too.
DEFAULT_PORT: Final = 29500
# Room for the longest name of a machine with its closing zero, and for a refusal.
_ADDRESS_BYTES: Final = 4096
_MESSAGE_BYTES: Final = 512


@dataclass(frozen=True)
class Placement:
    """This process's rank among `size` processes, its rank among those on its own machine, and where rank 0
    listens."""
    rank: int
    size: int
    local_rank: int
    address: str
    port: int


class _Place(Structure):
    """A place as the library writes it."""
    _fields_ = (("rank", c_uint32), ("size", c_uint32), ("local_rank", c_uint32), ("port", c_uint32), ("everywhere", c_uint32))


def placement_from_environment(environment: Mapping[str, str] | None = None) -> Placement:
    """The placement that RANK, WORLD_SIZE, LOCAL_RANK, MASTER_ADDR and MASTER_PORT describe.

    These are the variables `python -m elisa_le_distributed.launch`, PyTorch's
    launchers and Kubernetes training operators set. With none of them, the
    process is a group of its own. MASTER_ADDR may be left out only then. A
    variable that is empty counts as one that is not there.
    """
    return place_and_openness(environment)[0]


def place_and_openness(environment: Mapping[str, str] | None = None) -> tuple[Placement, bool]:
    """The placement, and whether ELISA_GROUP_EVERYWHERE asks the group to listen at every address of its machines
    without a secret."""
    # The library reads this process's own environment where it is lent none. One empty entry says that there are no variables.
    entries = b"" if environment is None else b"\0".join(
        os.fsencode(f"{name}={value}") for name, value in environment.items()) + b"\0"
    place, address, message = _Place(), create_string_buffer(_ADDRESS_BYTES), create_string_buffer(_MESSAGE_BYTES)
    if not transport().elisa_group_place(entries or None, len(entries), byref(place), address, len(address), message,
                                         len(message)):
        raise ValueError(message.value.decode())
    return (Placement(place.rank, place.size, place.local_rank, os.fsdecode(address.value), place.port),
            bool(place.everywhere))


def device_from_environment(default: str = "cpu", environment: Mapping[str, str] | None = None) -> str:
    """The device this process trains on: the one ELISA_DEVICE names, which `launch --devices` sets for each
    process, or `default` where it is unset. A group's processes may each train on a device of their own."""
    environment = os.environ if environment is None else environment
    return environment.get("ELISA_DEVICE") or default


def secret_from_environment(environment: Mapping[str, str] | None = None) -> str | None:
    """The secret that every process of the group knows, from ELISA_GROUP_SECRET, or None where it is unset or empty."""
    return (os.environ if environment is None else environment).get("ELISA_GROUP_SECRET") or None
