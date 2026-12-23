"""One population's training, written once for a GLEPopulation and a DistributedPopulation alike.

The tests run it in one process on a GLEPopulation, and through the
launcher on a DistributedPopulation, and compare what each reports.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from elisa_learn import accuracy, final_rates, one_hot, present, split, two_moons

if TYPE_CHECKING:
    from pathlib import Path

    from elisa_learn import GLEPopulation
    from elisa_le_distributed import DistributedPopulation
    from elisa_le_distributed._types import Dynamics, NetworkOptions

    # Every network's frames and targets.
    Lessons = tuple[list[memoryview[float]], list[memoryview[float]]]

COUNT = 5
BATCH = 8
WIDTHS = (2, 6, 2)
HOLD = 3
DYNAMICS: Dynamics = {"dt": 0.2, "tau_m": 0.5, "tau_r": 0.5}
SEED = 4
OPTIONS: NetworkOptions = {"activation": "tanh", "output_activation": "softmax"}


def data() -> tuple[Lessons, Lessons, list[int]]:
    """Every network's training frames and targets, and validation frames, targets and labels."""
    samples, labels = two_moons(120, noise=0.2, seed=3)
    train_samples, train_labels, held_samples, held_labels = split(samples, labels, 0.25, seed=1)
    train = ([present(train_samples, BATCH, 1)] * COUNT, [present(one_hot(train_labels, 2), BATCH, 1)] * COUNT)
    held = ([present(held_samples, BATCH, 1)] * COUNT, [present(one_hot(held_labels, 2), BATCH, 1)] * COUNT)
    return train, held, held_labels


def exercised(population: GLEPopulation | DistributedPopulation, checkpoint: Path) -> dict[str, Any]:
    """Train `population` through every call that reports on its networks, saving its best epoch to `checkpoint`,
    and return what it reported."""
    (inputs, targets), validation, labels = data()

    def held_out_accuracy(trained: GLEPopulation | DistributedPopulation) -> list[float]:
        # One number for each network the population trains here.
        rates = trained.predict(validation[0], from_rest=True, repeat=HOLD, **DYNAMICS)
        return [accuracy(final_rates(each, HOLD, len(labels)), labels) for each in rates]

    first = population.train(inputs, targets, eta=0.05, **DYNAMICS)
    history = population.fit(inputs, targets, epochs=4, eta=0.05, repeat=HOLD, shuffle=True, seed=2,
                             validation=validation, score=held_out_accuracy, patience=2, restore_best=True,
                             checkpoint=checkpoint, **DYNAMICS)
    return {"train": list(first), "losses": [list(epoch) for epoch in history],
            "validation": [list(epoch) for epoch in history.validation],
            "scores": [list(epoch) for epoch in history.scores], "best_epoch": history.best_epoch,
            "evaluate": list(population.evaluate(*validation, from_rest=True, repeat=HOLD, **DYNAMICS)),
            "network": population.network(3).state_dict(),
            "predict": [rates.tolist() for rates in population.predict(validation[0], from_rest=True, repeat=HOLD,
                                                                        **DYNAMICS)]}


def trained_twice(population: GLEPopulation | DistributedPopulation) -> list[list[float]]:
    """Each network's losses from two chunks of training and then a pass over the validation frames."""
    (inputs, targets), validation, _ = data()
    trained = [list(population.train(inputs, targets, eta=0.05, **DYNAMICS)) for _ in range(2)]
    return trained + [list(population.evaluate(*validation, from_rest=True, repeat=HOLD, **DYNAMICS))]


def evaluated(population: GLEPopulation | DistributedPopulation) -> list[float]:
    """Every network's loss on the validation frames, from rest."""
    _, validation, _ = data()
    return list(population.evaluate(*validation, from_rest=True, repeat=HOLD, **DYNAMICS))
