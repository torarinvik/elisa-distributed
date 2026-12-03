"""The distributed side of the population tests, run by the launcher: `worker.py train FOLDER` or
`worker.py resume FOLDER`. Each process writes what it reported to FOLDER/<rank>.json."""
import json
from pathlib import Path
import sys

from elisa_le_distributed import DistributedPopulation, ProcessGroup
from population import scenario


def main(step, folder):
    folder = Path(folder)
    with ProcessGroup.from_environment(timeout=60) as group:
        if step == "train":
            population = DistributedPopulation.from_widths(scenario.COUNT, scenario.BATCH, scenario.WIDTHS, group=group,
                                                           **scenario.OPTIONS)
            reported = scenario.exercised(population, folder / "best.json")
            population.save(folder / "final.json")
        else:
            population = DistributedPopulation.load(folder / "final.json", group=group)
            reported = {"evaluate": scenario.evaluated(population)}
        reported["networks"] = list(population.networks)
        (folder / f"{group.rank}.json").write_text(json.dumps(reported))


if __name__ == "__main__":
    main(*sys.argv[1:])
