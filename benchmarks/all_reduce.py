"""How long a sum of one large buffer takes through the star and round the ring.

Run it as a group through the launcher, for example four processes summing
64 MB of FP32 numbers:

    python -m elisa_le_distributed.launch --processes 4 benchmarks/all_reduce.py --megabytes 64

The routes take turns, round after round, so that neither gets a warmer
machine or connections whose buffers have grown further, and a few sums
through each warm the connections up first. A sum is as slow as its
slowest process, so for each sum the benchmark keeps the longest time any
process measured. Rank 0 prints one line of JSON per route with the median
of those times, the fastest of them, and the rounds the route won: those
in which its sum took less time than the other route's sum just beside it.
On a machine busy with other work a sum mostly measures how long the
processes waited for a processor, and that wait drifts over a run; the two
sums of one round see nearly the same wait, so the rounds won say most
about the routes themselves.

Processes the launcher starts on one machine meet through Unix-domain
sockets; `--tcp` makes them meet over TCP, as processes of several
machines do.
"""
from __future__ import annotations

import argparse
from array import array
import json
import statistics
import time
from typing import Final, Literal

from elisa_le_distributed import ProcessGroup

Route = Literal["star", "ring"]
ROUTES: Final[tuple[Route, ...]] = ("star", "ring")
WARM_UP_SUMS = 3


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Time a sum of one large buffer through the star and the ring.")
    parser.add_argument("--megabytes", type=int, default=64, help="the size of the buffer each process sums")
    parser.add_argument("--repeats", type=int, default=9, help="how many sums to time per route")
    parser.add_argument("--tcp", action="store_true", help="meet over TCP even on one machine")
    return parser.parse_args()


def timed(group: ProcessGroup, buffer: array[float], route: Route) -> float:
    """The seconds this process took for one sum through `route`, started together with the others."""
    group.barrier()
    start = time.perf_counter()
    group.all_reduce_sum_into(buffer, method=route)
    return time.perf_counter() - start


def main() -> None:
    settings = options()
    with ProcessGroup.from_environment(unix_sockets=not settings.tcp) as group:
        buffer = array("f", [1.0]) * (settings.megabytes * 1024 * 1024 // 4)
        for _ in range(WARM_UP_SUMS):
            for route in ROUTES:
                group.all_reduce_sum_into(buffer, method=route)
        seconds: dict[Route, list[float]] = {route: [] for route in ROUTES}
        for _ in range(settings.repeats):
            for route in ROUTES:
                seconds[route].append(timed(group, buffer, route))
        slowest = {route: [max(times) for times in zip(*group.all_gather_objects(seconds[route]))]
                   for route in ROUTES}
        for route, other in zip(ROUTES, reversed(ROUTES)):
            won = sum(mine < theirs for mine, theirs in zip(slowest[route], slowest[other]))
            if group.is_root:
                print(json.dumps({"route": route, "megabytes": settings.megabytes, "processes": group.size,
                                  "unix_sockets": group.unix_sockets,
                                  "seconds": round(statistics.median(slowest[route]), 4),
                                  "fastest": round(min(slowest[route]), 4), "rounds": settings.repeats,
                                  "rounds_won": won}), flush=True)


if __name__ == "__main__":
    main()
