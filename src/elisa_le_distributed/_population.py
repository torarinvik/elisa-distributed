"""A population of independent networks shared out among the processes of a group."""
from array import array
import json
from operator import index
import os
from pathlib import Path

from elisa_learn import DeviceChunk, GLEPopulation, MultilayerGLE, PopulationFitting
from elisa_learn._workflow import _fit_history

from ._shards import shard_bounds
from ._shared_fit import taken_together


def _doubles(data):
    values = array("d")
    values.frombytes(data)
    return values


class DistributedPopulation(PopulationFitting):
    """A `GLEPopulation` whose networks are shared out among the processes of a group.

    Each process trains a run of neighbouring networks, those `networks`
    names, as a GLEPopulation of its own on its own device. The networks
    are independent, so the processes exchange nothing while they train;
    they exchange only what reports on every network.

    Calls that report on every network, such as `train`, `evaluate` and
    `fit`, return every network's values in the order of the whole
    population, on every process. `fit` therefore stops, keeps its best
    epoch and saves at the same epoch on every process, and a population
    trained by any number of processes on the CPU ends with the same bits as
    one trained by a single GLEPopulation.

    Inputs and targets hold one entry per network, as GLEPopulation takes
    them: either one for every network of the population, of which each
    process takes its own, or one for each network of this process alone.

    Every process must make the same calls in the same order, since most of
    them exchange something.
    """

    def __init__(self, networks, *, group, count, device="cpu"):
        """`networks` are the CPU MultilayerGLEs of this process: those `shard_bounds(count, group.size,
        group.rank)` names of a population of `count`. Every process of `group` constructs its share
        together."""
        owned = shard_bounds(count, group.size, group.rank)
        members = tuple(networks)
        if len(members) != len(owned):
            raise ValueError(f"rank {group.rank} of {group.size} trains networks {owned.start} to {owned.stop - 1} of "
                             f"{count}, so it needs {len(owned)} networks, not {len(members)}")
        self._adopt(GLEPopulation(members, device=device), group, owned, index(count))
        described = group.all_gather_objects({"count": self._count, "shape": [list(layer) for layer in self._shape]})
        if any(other != described[0] for other in described):
            raise ValueError("every process must build its share of one population, with the same number of networks, "
                             f"batch size and layer widths; the processes described {described}")

    def _adopt(self, local, group, owned, count):
        """Take `local`, this process's networks `owned` of a population of `count`, as this population's share."""
        self._local, self._group, self._networks, self._count = local, group, owned, count
        self._shape = local._shape

    @classmethod
    def _of(cls, local, group, count):
        """A population whose share on this process is `local`, whose shape the processes have agreed on already."""
        population = cls.__new__(cls)
        population._adopt(local, group, shard_bounds(count, group.size, group.rank), count)
        return population

    @classmethod
    def from_widths(cls, count, batch, widths, *, group, seed=0, device="cpu", **options):
        """`count` networks built as `GLEPopulation.from_widths` builds them, network `n` from seed
        `seed + n * layers` on, each process building only its own."""
        count, widths = index(count), list(widths)
        layers = len(widths) - 1
        owned = shard_bounds(count, group.size, group.rank)
        return cls((MultilayerGLE.from_widths(batch, widths, seed=seed + network * layers, **options)
                    for network in owned), group=group, count=count, device=device)

    @classmethod
    def from_state_dicts(cls, checkpoints, *, group, device="cpu"):
        """A population from every network's checkpoint, as `GLEPopulation.state_dicts` gives them; each process
        takes its own."""
        checkpoints = list(checkpoints)
        owned = shard_bounds(len(checkpoints), group.size, group.rank)
        return cls((MultilayerGLE.from_state_dict(checkpoints[network]) for network in owned), group=group,
                   count=len(checkpoints), device=device)

    @classmethod
    def load(cls, path, *, group, device="cpu"):
        """A population from a file that `save` or `GLEPopulation.save` wrote. Rank 0 reads it and sends it to the
        others, so only rank 0 needs to see the file."""
        text = Path(path).read_bytes() if group.is_root else None
        saved = json.loads(group.broadcast_bytes(text))
        if not isinstance(saved, dict) or saved.get("version") != 1 or not isinstance(saved.get("networks"), list):
            raise ValueError(f"{path} does not hold a population that GLEPopulation.save wrote")
        return cls.from_state_dicts(saved["networks"], group=group, device=device)

    def __len__(self):
        return self._count

    def __repr__(self):
        widths = (self._shape[0][1], *(outputs for _, _, outputs in self._shape))
        return (f"DistributedPopulation(networks={self._count}, batch={self._shape[0][0]}, widths={widths}, "
                f"rank={self._group.rank}, owned={self._networks.start}..{self._networks.stop - 1}, "
                f"device={self.device!r})")

    @property
    def group(self):
        return self._group

    @property
    def local(self):
        """This process's networks, as the GLEPopulation that trains them."""
        return self._local

    @property
    def networks(self):
        """The positions, in the whole population, of the networks this process trains."""
        return self._networks

    @property
    def device(self):
        return self._local.device

    @property
    def device_metrics(self):
        """This process's GPU time and device memory for its last chunk, or None on the CPU."""
        return self._local.device_metrics

    def train(self, inputs, targets, **settings):
        """Train every network on its own chunk and return every network's loss, as `GLEPopulation.train` does."""
        return self._gathered(self._local.train(self._own(inputs, "inputs"), self._own(targets, "targets"), **settings))

    def train_blocks(self, inputs, targets, **settings):
        """Train every network with exact credit over blocks and return every network's loss, as
        `GLEPopulation.train_blocks` does, on a GPU."""
        return self._gathered(self._local.train_blocks(self._own(inputs, "inputs"), self._own(targets, "targets"),
                                                       **settings))

    def train_sequences(self, inputs, targets, **settings):
        """Train every network on its own sequences and return, for each sequence, every network's loss, as
        `GLEPopulation.train_sequences` does, on a GPU."""
        local = self._local.train_sequences(self._own(inputs, "inputs"), self._own(targets, "targets"), **settings)
        parts = [_doubles(part) for part in self._group.all_gather_bytes(
            array("d", [loss for sequence in local for loss in sequence]).tobytes())]
        widths = [len(shard_bounds(self._count, self._group.size, rank)) for rank in range(self._group.size)]
        return tuple(tuple(loss for part, width in zip(parts, widths) for loss in part[turn * width:(turn + 1) * width])
                     for turn in range(len(local)))

    def to_device(self, inputs, targets):
        """This process's networks' inputs and targets kept on its device, as `GLEPopulation.to_device` keeps them,
        for `train`."""
        return self._local.to_device(self._own(inputs, "inputs"), self._own(targets, "targets"))

    def evaluate(self, inputs, targets, **settings):
        """Every network's loss with learning off, as `GLEPopulation.evaluate` gives it."""
        return self._gathered(self._local.evaluate(self._own(inputs, "inputs"), self._own(targets, "targets"),
                                                   **settings))

    def predict(self, inputs, **settings):
        """The output rates of this process's networks, one view per network, as `GLEPopulation.predict` gives
        them. They stay on this process: rates are large, and a score needs only its own networks'."""
        return self._local.predict(self._own(inputs, "inputs"), **settings)

    def fit(self, inputs, targets, *, verbose=False, **options):
        """Train every network for several passes, as `GLEPopulation.fit` does, and return every network's losses.

        Every process takes the same decisions, since they all see every
        network's losses. `verbose` prints on rank 0 alone. A `score`
        function is called on every process with this population and
        returns one number for each of this process's networks, those
        `networks` names, for example from `predict`; the processes then
        share them. A `callback` sees every network's losses and must decide
        alike on every process.
        """
        return super().fit(inputs, targets, verbose=verbose, **options)

    def reset_state(self):
        """Start a new trajectory on every network, keeping the weights and biases."""
        self._local.reset_state()

    def set_eta_scale(self, layer, scale):
        """Scale layer `layer`'s learning rate in every network from now on, as `GLEPopulation.set_eta_scale`
        does."""
        self._local.set_eta_scale(layer, scale)

    def copy(self, *, device=None):
        """An independent population with the same parameters and state, shared out alike, on `device` or this
        one's."""
        return type(self)._of(self._local.copy(device=device), self._group, self._count)

    def network(self, position, *, device="cpu"):
        """Network `position` of the whole population, as a MultilayerGLE on every process. The process that trains
        it sends it to the others."""
        position = range(self._count)[position]
        owner = next(rank for rank in range(self._group.size)
                     if position in shard_bounds(self._count, self._group.size, rank))
        checkpoint = (self._local.state_dicts()[position - self._networks.start]
                      if self._group.rank == owner else None)
        return MultilayerGLE.from_state_dict(self._group.broadcast_object(checkpoint, root=owner), device=device)

    def state_dicts(self):
        """The checkpoints of this process's networks, those `networks` names, as `GLEPopulation.state_dicts` gives
        them. `save` gathers every network's."""
        return self._local.state_dicts()

    def load_state_dicts(self, checkpoints):
        """Take checkpoints of networks shaped like these: one for every network of the population, or one for
        each of this process's networks."""
        self._local.load_state_dicts(self._own(list(checkpoints), "checkpoints"))

    def save(self, path):
        """Write every network's checkpoint to `path` as `GLEPopulation.save` writes them, so either class loads
        the file. Rank 0 writes it, replacing the file only once it is complete; every process returns once it
        is written."""
        gathered = self._group.gather_objects(self._local.state_dicts())
        if self._group.is_root:
            target = Path(path)
            partial = target.with_name(target.name + ".partial")
            networks = [checkpoint for part in gathered for checkpoint in part]
            partial.write_text(json.dumps({"version": 1, "networks": networks}, allow_nan=False))
            os.replace(partial, target)
        self._group.barrier()

    def _sequences(self, inputs, targets):
        """This process's networks' packed inputs and targets and how many frames they hold, for `fit`."""
        return self._local._sequences(self._own(inputs, "inputs"), self._own(targets, "targets"))

    def _native_fit(self, lessons, *rest, **plan):
        """The history of every pass, taken in one native call on each process, or None where Python has to take
        them on all."""
        *settled, validation, settings = rest

        def prepared():
            if type(self) is not DistributedPopulation or not {"train", "evaluate"}.isdisjoint(vars(self)):
                return None
            own = [self._own(values, name) for values, name in zip(lessons, ("inputs", "targets"))]
            held = validation and tuple(self._own(values, name) for values, name in zip(validation, ("inputs", "targets")))
            return self._local._prepared_fit(own, *settled, held, settings, **plan)

        fitted = taken_together(self._group, self._count, prepared)
        return None if fitted is None else _fit_history(fitted)

    def _report(self, line):
        """Print on rank 0 alone."""
        if self._group.is_root:
            print(line)

    def _scores(self, score):
        """Every network's score, from what `score` gives this process's networks."""
        local = tuple(map(float, score(self)))
        if len(local) != len(self._networks):
            raise ValueError(f"score must return one number for each of this process's {len(self._networks)} "
                             f"networks, not {len(local)}")
        return self._gathered(local)

    def _gathered(self, values):
        """Every process's `values`, one per network of its own, as one tuple in the order of the whole
        population."""
        parts = self._group.all_gather_bytes(array("d", values).tobytes())
        return tuple(value for part in parts for value in _doubles(part))

    def _own(self, values, name):
        """This process's share of `values`, which hold one entry per network of the population or one per network
        of this process."""
        if isinstance(values, DeviceChunk):
            return values
        try:
            entries = memoryview(values)
        except TypeError:
            entries = values if isinstance(values, (list, tuple)) else list(values)
        count = entries.shape[0] if isinstance(entries, memoryview) and entries.ndim else len(entries)
        if count == self._count:
            return entries[self._networks.start:self._networks.stop]
        if count == len(self._networks):
            return entries
        raise ValueError(f"{name} expects one entry per network: {self._count} for the whole population, or "
                         f"{len(self._networks)} for networks {self._networks.start} to {self._networks.stop - 1}, "
                         f"which this process trains; received {count}")
