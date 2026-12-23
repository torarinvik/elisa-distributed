"""The distributed side of the population tests, run by the launcher: `worker.py train FOLDER`,
`worker.py resume FOLDER`, or `worker.py mixed FOLDER`, which trains on the device the launcher's
--devices hands each process. Each process writes what it reported to FOLDER/<rank>.json."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from elisa_le_distributed import DistributedPopulation, ProcessGroup, device_from_environment
from population import scenario


def main(step: str, folder: Path) -> None:
    reported: dict[str, Any]
    with ProcessGroup.from_environment(timeout=60) as group:
        if step == "train":
            population = DistributedPopulation.from_widths(scenario.COUNT, scenario.BATCH, scenario.WIDTHS, group=group,
                                                           seed=scenario.SEED, **scenario.OPTIONS)
            reported = scenario.exercised(population, folder / "best.json")
            population.save(folder / "final.json")
        elif step == "resume":
            population = DistributedPopulation.load(folder / "final.json", group=group)
            reported = {"evaluate": scenario.evaluated(population)}
        else:
            population = DistributedPopulation.from_widths(scenario.COUNT, scenario.BATCH, scenario.WIDTHS, group=group,
                                                           device=device_from_environment(), seed=scenario.SEED,
                                                           **scenario.OPTIONS)
            reported = {"losses": scenario.trained_twice(population), "device": population.device}
        reported["networks"] = list(population.networks)
        (folder / f"{group.rank}.json").write_text(json.dumps(reported))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
