"""The settings that the package names for type checkers are those that Elisa Learn's methods take."""
from __future__ import annotations

import inspect
from typing import TYPE_CHECKING
import unittest

from elisa_learn import DenseGLE, GLEPopulation, MultilayerGLE
from elisa_le_distributed import _types

if TYPE_CHECKING:
    from collections.abc import Callable


def named(*methods: Callable[..., object], settled: tuple[str, ...] = ()) -> tuple[set[str], set[str]]:
    """The names that `methods` take by keyword alone, apart from `settled`: those a call must give, and those it may."""
    found = [parameter for method in methods for parameter in inspect.signature(method).parameters.values()
             if parameter.kind is inspect.Parameter.KEYWORD_ONLY and parameter.name not in settled]
    needed = {parameter.name for parameter in found if parameter.default is inspect.Parameter.empty}
    return needed, {parameter.name for parameter in found} - needed


class SettingsTest(unittest.TestCase):
    def test_every_setting_is_named_and_needed_where_elisa_learn_needs_it(self) -> None:
        # What a call of this package takes as a parameter of its own.
        shared = ("first_sample", "whole_batch", "before_step")
        for settings, expected in (
            (_types.NetworkOptions, named(MultilayerGLE.from_widths, DenseGLE.initialized, DenseGLE.__init__,
                                          settled=("seed", "device"))),
            (_types.EvaluationSettings, named(GLEPopulation.evaluate)),
            (_types.EvaluationSettings, named(GLEPopulation.predict)),
            (_types.EvaluationSettings, named(MultilayerGLE.evaluate)),
            (_types.TrainingSettings, named(GLEPopulation.train)),
            (_types.SequenceSettings, named(GLEPopulation.train_sequences)),
            (_types.BlockSettings, named(MultilayerGLE.train_blocks, settled=shared)),
            (_types.PopulationBlockSettings, named(GLEPopulation.train_blocks)),
            (_types.FitSettings, named(GLEPopulation.fit, GLEPopulation.train, settled=("verbose",))),
        ):
            with self.subTest(settings=settings.__name__):
                self.assertEqual((set(settings.__required_keys__), set(settings.__optional_keys__)), expected)


if __name__ == "__main__":
    unittest.main()
