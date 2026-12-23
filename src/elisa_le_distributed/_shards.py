"""How the networks of a population are shared out among the processes of a group."""
from __future__ import annotations

from operator import index
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import SupportsIndex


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
    share, extra = divmod(count, size)
    first = rank * share + min(rank, extra)
    return range(first, first + share + (1 if rank < extra else 0))
