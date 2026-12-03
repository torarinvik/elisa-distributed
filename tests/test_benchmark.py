"""The ring beats the star at what it is for: four processes summing 64 MB."""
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
        seconds = {line["route"]: line["seconds"] for line in lines}
        self.assertLess(seconds["ring"], seconds["star"], seconds)


if __name__ == "__main__":
    unittest.main()
