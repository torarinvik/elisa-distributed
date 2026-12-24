"""How the networks of a population are shared out among the processes of a group, as the library does it."""
from __future__ import annotations

from ctypes import Structure, byref, c_uint64
from operator import index
from typing import TYPE_CHECKING

from ._transport_library import transport

if TYPE_CHECKING:
    from typing import SupportsIndex


class _Share(Structure):
    """A share as the library writes it."""
    _fields_ = (("first", c_uint64), ("count", c_uint64))


def shard_bounds(count: SupportsIndex, size: SupportsIndex, rank: SupportsIndex) -> range:
    """The networks process `rank` of `size` trains, of a population of `count`, as a range of their positions.

    Each process takes a run of neighbouring networks, in rank order, and
    the runs differ in length by at most one: the first `count % size`
    processes take one more. Every process takes at least one, so a
    population needs at least as many networks as the group has processes.
    """
    count, size, rank = index(count), index(size), index(rank)
    if size < 1 or not 0 <= rank < size:
        raise ValueError(f"rank must lie from 0 below size, and size must be at least 1; found rank {rank} of {size}")
    if count < size:
        raise ValueError(f"a population of {count} networks cannot be shared by {size} processes; "
                         f"each process needs at least one network")
    share = _Share()
    transport().elisa_group_share(count, size, rank, byref(share))
    return range(share.first, share.first + share.count)


def owner_of(position: int, count: int, size: int) -> int:
    """The rank of the process that trains network `position` of a population of `count`."""
    return transport().elisa_group_owner(count, size, position)
