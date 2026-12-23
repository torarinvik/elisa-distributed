"""Train an ensemble of differently seeded networks shared out among processes, and average their votes.

This is the core library's examples/ensemble.py spread over a group of processes. Start it through the launcher,
which runs one copy of the script for each process:

    python -m elisa_le_distributed.launch --processes 2 examples/distributed_ensemble.py --device cpu

Each process trains its own share of the members. Rank 0 prints what the single-process example prints, to the
last digit, however many processes share the work.
"""
from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

from elisa_learn import (accuracy, available_devices, final_rates, one_hot, present, split,
                                      standardize, two_moons)
from elisa_le_distributed import DistributedPopulation, ProcessGroup

if TYPE_CHECKING:
    from collections.abc import Sequence

    from elisa_learn import FitHistory

MEMBERS = 8
CLASSES = 2
BATCH_SIZE = 16
# Each batch of samples is held for this many steps, so the networks settle on it.
HOLD_STEPS = 10
TIME_STEP = .2
TIME_CONSTANT = .5


def averaged(rows_per_member: list[list[list[float]]]) -> list[list[float]]:
    """The members' rates for each sample, averaged over the members."""
    return [[sum(member[row][column] for member in rows_per_member) / len(rows_per_member)
             for column in range(len(rows_per_member[0][row]))]
            for row in range(len(rows_per_member[0]))]


def reported(history: FitHistory[tuple[float, ...]], votes: list[list[list[float]]], labels: Sequence[int],
             device: str) -> float:
    """Print the best epoch's validation loss, each member's held-out accuracy and the ensemble's, and return the
    ensemble's."""
    assert history.best_epoch is not None, "a fit with validation data has a best epoch"
    print(f"Best mean validation loss {sum(history.validation[history.best_epoch]) / MEMBERS:.4f} "
          f"after epoch {history.best_epoch + 1} on {device}")
    for position, rows in enumerate(votes):
        print(f"  member {position}: held-out accuracy {accuracy(rows, labels):.3f}")
    ensemble_accuracy = accuracy(averaged(votes), labels)
    print(f"Ensemble held-out accuracy {ensemble_accuracy:.3f}")
    return ensemble_accuracy


def main(device: str) -> float:
    """Train, print from rank 0 each member's and the ensemble's held-out accuracy, and return the ensemble's on
    every process."""
    samples, labels = two_moons(800, noise=.2, seed=3)
    train_samples, train_labels, test_samples, test_labels = split(samples, labels, .2, seed=1)
    # Validation picks the best epoch, so it holds out samples of its own and leaves the test set unseen.
    train_samples, train_labels, check_samples, check_labels = split(train_samples, train_labels, .2, seed=4)
    check_samples, test_samples = (standardize(part, train_samples) for part in (check_samples, test_samples))
    train_samples = standardize(train_samples)
    with ProcessGroup.from_environment() as group:
        population = DistributedPopulation.from_widths(MEMBERS, BATCH_SIZE, (2, 16, CLASSES), group=group,
                                                       output_activation="softmax", seed=0, device=device)
        # The data names every member; each process keeps the entries of the members it trains.
        inputs = [present(train_samples, BATCH_SIZE, 1)] * MEMBERS
        targets = [present(one_hot(train_labels, CLASSES), BATCH_SIZE, 1)] * MEMBERS
        validation = ([present(check_samples, BATCH_SIZE, 1)] * MEMBERS,
                      [present(one_hot(check_labels, CLASSES), BATCH_SIZE, 1)] * MEMBERS)
        # Every process sees every member's losses, so all of them pick the same best epoch.
        history = population.fit(inputs, targets, epochs=8, eta=.1, shuffle=True, seed=2, repeat=HOLD_STEPS,
                                 validation=validation, restore_best=True, dt=TIME_STEP, tau_m=TIME_CONSTANT,
                                 tau_r=TIME_CONSTANT)
        # Predictions stay with the process that made them: one entry for each member it trains.
        predicted = population.predict([present(test_samples, BATCH_SIZE, 1)] * MEMBERS, from_rest=True,
                                       repeat=HOLD_STEPS, dt=TIME_STEP, tau_m=TIME_CONSTANT, tau_r=TIME_CONSTANT)
        votes = [final_rates(rates, HOLD_STEPS, count=len(test_samples)) for rates in predicted]
        # Rank 0 collects the votes of every process in rank order, which is member order, and reports.
        shares = group.gather_objects(votes)
        ensemble_accuracy = group.broadcast_object(
            reported(history, [vote for share in shares for vote in share], test_labels, device)
            if shares is not None else None)
    if ensemble_accuracy < .8:
        raise RuntimeError("the ensemble did not learn to separate the moons")
    return ensemble_accuracy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=("cpu", "metal", "cuda", "rocm"), default=available_devices()[0])
    main(parser.parse_args().device)
