"""The ring beats the star at what it is for: four processes summing 64 MB.

The routes are compared by their fastest sums. A sum waits for all four
processes, so on a machine that other programs keep busy its time mostly
measures how long the processes waited for a processor, and the median
then follows that machine's load rather than the route."""
import json
import unittest

from harness import REPOSITORY, launched

BENCHMARK = REPOSITORY / "benchmarks" / "all_reduce.py"


class BenchmarkTest(unittest.TestCase):
    def test_the_ring_sums_64_megabytes_over_four_processes_faster_than_the_star(self):
        finished = launched(4, BENCHMARK, "--megabytes", 64)
        self.assertEqual(finished.returncode, 0, finished.stderr)
        lines = [json.loads(line) for line in finished.stdout.splitlines()]
        self.assertTrue(all(line["unix_sockets"] for line in lines),
                        "processes of one machine meet through Unix-domain sockets")
        fastest = {line["route"]: line["fastest"] for line in lines}
        self.assertLess(fastest["ring"], fastest["star"], lines)


if __name__ == "__main__":
    unittest.main()
