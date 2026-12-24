"""Where a process stands in its group, from its environment, and which networks it trains."""
import os
import unittest
from unittest import mock

from elisa_le_distributed import (DEFAULT_PORT, Placement, ProcessGroup, device_from_environment,
                                  placement_from_environment, shard_bounds)


class PlacementTest(unittest.TestCase):
    def test_no_variables_make_a_group_of_one(self) -> None:
        self.assertEqual(placement_from_environment({}), Placement(0, 1, 0, "127.0.0.1", DEFAULT_PORT))

    def test_an_empty_variable_counts_as_one_that_is_not_there(self) -> None:
        self.assertEqual(placement_from_environment({"RANK": "", "WORLD_SIZE": "", "MASTER_PORT": ""}),
                         Placement(0, 1, 0, "127.0.0.1", DEFAULT_PORT))

    def test_this_process_has_its_own_environment_read(self) -> None:
        own = {"RANK": "1", "WORLD_SIZE": "2", "MASTER_ADDR": "node-2", "MASTER_PORT": "4001", "LOCAL_RANK": ""}
        with mock.patch.dict(os.environ, own):
            self.assertEqual(placement_from_environment(), Placement(1, 2, 0, "node-2", 4001))

    def test_no_message_and_no_text_holds_the_secret(self) -> None:
        secret = {"ELISA_GROUP_SECRET": "known-to-the-group-only"}
        self.assertNotIn("known-to", repr(placement_from_environment(secret)))
        with self.assertRaises(ValueError) as refused:
            placement_from_environment({**secret, "RANK": "one", "WORLD_SIZE": "2", "MASTER_ADDR": "a"})
        self.assertNotIn("known-to", str(refused.exception))
        with ProcessGroup.from_environment(environment=secret) as group:
            self.assertNotIn("known-to", repr(group))

    def test_a_launchers_variables_are_read(self) -> None:
        environment = {"RANK": "3", "WORLD_SIZE": "8", "LOCAL_RANK": "1", "MASTER_ADDR": "node-1", "MASTER_PORT": "4000"}
        self.assertEqual(placement_from_environment(environment), Placement(3, 8, 1, "node-1", 4000))

    def test_the_device_is_named_by_the_launcher_or_defaults(self) -> None:
        self.assertEqual(device_from_environment(environment={"ELISA_DEVICE": "cuda:1"}), "cuda:1")
        self.assertEqual(device_from_environment("metal", environment={}), "metal")
        self.assertEqual(device_from_environment(environment={"ELISA_DEVICE": ""}), "cpu")

    def test_misfits_are_explained(self) -> None:
        for environment, pattern in (({"RANK": "0"}, "WORLD_SIZE is missing"),
                                     ({"RANK": "2", "WORLD_SIZE": "2", "MASTER_ADDR": "a"}, "RANK must lie"),
                                     ({"RANK": "1", "WORLD_SIZE": "2"}, "MASTER_ADDR is missing"),
                                     ({"RANK": "one", "WORLD_SIZE": "2"}, "RANK must be a whole number"),
                                     ({"MASTER_PORT": "65536"}, "MASTER_PORT must be a whole number from 1 to 65535"),
                                     ({"ELISA_GROUP_EVERYWHERE": "yes"}, "ELISA_GROUP_EVERYWHERE must be a whole number")):
            with self.subTest(environment=environment), self.assertRaisesRegex(ValueError, pattern):
                placement_from_environment(environment)


class ShardTest(unittest.TestCase):
    def test_shards_cover_the_population_in_rank_order_and_differ_by_at_most_one(self) -> None:
        for count in range(1, 12):
            for size in range(1, count + 1):
                shards = [shard_bounds(count, size, rank) for rank in range(size)]
                with self.subTest(count=count, size=size):
                    self.assertEqual([network for shard in shards for network in shard], list(range(count)))
                    self.assertLessEqual(max(map(len, shards)) - min(map(len, shards)), 1)
                    self.assertGreaterEqual(len(shards[0]), len(shards[-1]))

    def test_every_process_needs_a_network(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot be shared by 3 processes"):
            shard_bounds(2, 3, 0)

    def test_the_rank_must_belong_to_the_group(self) -> None:
        with self.assertRaisesRegex(ValueError, "rank must lie"):
            shard_bounds(4, 2, 2)


if __name__ == "__main__":
    unittest.main()
