"""The ring beats the star at what it is for: four processes summing 64 MB.

The routes are compared round by round: the ring must be the faster of the
two sums in most rounds. A sum waits for all four processes, so on a
machine that other programs keep busy its time mostly measures how long
the processes waited for a processor. That wait drifts over a run, so the
median or the fastest sum of a run can follow the machine's load rather
than the route, while the two sums of one round, taken one after the
other, see nearly the same wait."""
import json
import unittest

from harness import REPOSITORY, launched

BENCHMARK = REPOSITORY / "benchmarks" / "all_reduce.py"


class BenchmarkTest(unittest.TestCase):
    def test_the_ring_sums_64_megabytes_over_four_processes_faster_than_the_star(self) -> None:
        finished = launched(4, BENCHMARK, "--megabytes", 64)
        self.assertEqual(finished.returncode, 0, finished.stderr)
        lines = [json.loads(line) for line in finished.stdout.splitlines()]
        self.assertTrue(all(line["unix_sockets"] for line in lines),
                        "processes of one machine meet through Unix-domain sockets")
        ring = next(line for line in lines if line["route"] == "ring")
        self.assertGreater(ring["rounds_won"], ring["rounds"] / 2, lines)


if __name__ == "__main__":
    unittest.main()
