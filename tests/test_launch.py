"""The launcher starts one process per rank, tells each its place, and stops them all once one fails."""
import json
from pathlib import Path
import tempfile
import time
import unittest

from harness import launched

# Each process writes its place in the group to a file named after its rank.
REPORT = ("import json, os, sys; "
          "names = ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'MASTER_ADDR', 'MASTER_PORT'); "
          "open(os.path.join(sys.argv[1], os.environ['RANK']), 'w').write(json.dumps({n: os.environ[n] for n in names}))")


class LaunchTest(unittest.TestCase):
    def test_every_process_learns_its_place(self):
        with tempfile.TemporaryDirectory() as folder:
            finished = launched(3, "-c", REPORT, folder)
            self.assertEqual(finished.returncode, 0, finished.stderr)
            places = [json.loads((Path(folder) / str(rank)).read_text()) for rank in range(3)]
        self.assertEqual([place["RANK"] for place in places], ["0", "1", "2"])
        self.assertEqual({(place["WORLD_SIZE"], place["MASTER_ADDR"], place["MASTER_PORT"]) for place in places},
                         {("3", "127.0.0.1", places[0]["MASTER_PORT"])})

    def test_a_failure_stops_the_others_and_gives_its_status(self):
        started = time.monotonic()
        finished = launched(2, "-c", "import os, sys, time; time.sleep(60) if os.environ['RANK'] == '1' else sys.exit(3)")
        self.assertEqual(finished.returncode, 3)
        self.assertIn("rank 0 exited with status 3", finished.stderr)
        self.assertLess(time.monotonic() - started, 30)

    def test_a_module_runs_with_its_own_options(self):
        finished = launched(2, "-m", "json.tool", "--help")
        self.assertEqual(finished.returncode, 0, finished.stderr)
        self.assertEqual(finished.stdout.count("usage: python -m json.tool"), 2)


if __name__ == "__main__":
    unittest.main()
