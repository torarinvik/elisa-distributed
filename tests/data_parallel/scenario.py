"""One network's block learning, written once for a MultilayerGLE and a DataParallelNetwork alike.

The tests run it in one process on a MultilayerGLE, and through the
launcher on a DataParallelNetwork, and compare the losses of every block.
"""
from math import sin

BATCH = 8
WIDTHS = (3, 10, 2)
OPTIONS = {"activation": "tanh", "seed": 3}
# Twenty blocks of five steps, over two calls, so that the calibrated boundary's gains carry from call to call.
CALLS = (60, 40)
SETTINGS = {
    # Plain steps with momentum, on the calibrated boundary.
    "momentum": {"block": 5, "dt": 0.1, "tau_m": 0.4, "tau_r": 0.3, "eta": 0.05, "momentum": 0.5},
    # Gauss-Newton steps, which probe every block and replay it under the trust region.
    "gauss_newton": {"block": 5, "dt": 0.1, "tau_m": 0.4, "tau_r": 0.3, "eta": 0.5, "optimizer": "gauss_newton",
                     "probe_every": 1, "trust": True},
    # Empirical Fisher steps, whose curvature folds the gradient the processes summed, with no probe.
    "empirical_fisher": {"block": 5, "dt": 0.1, "tau_m": 0.4, "tau_r": 0.3, "eta": 0.5,
                         "optimizer": "empirical_fisher", "probe_every": 1, "trust": True},
}


def frames(first, steps):
    """Inputs and targets for steps `first` to `first + steps` of every sample of the whole batch."""
    inputs = [[[sin(0.7 * step + 1.3 * sample + feature) for feature in range(WIDTHS[0])] for sample in range(BATCH)]
              for step in range(first, first + steps)]
    targets = [[[0.5 * sin(0.3 * step + 2.0 * sample + output) for output in range(WIDTHS[-1])]
                for sample in range(BATCH)] for step in range(first, first + steps)]
    return inputs, targets


def trained(model, settings, calls=CALLS, first=0, after_call=None):
    """Train `model` for the steps `calls` lists, from step `first` on, and return each block's loss and each
    call's. `after_call(number)` runs after each call. The processor's blocks do not pause to tell their losses, so
    there every block is a call."""
    blocks, returned = [], []
    for number, steps in enumerate(calls):
        if model.device == "cpu":
            length = SETTINGS[settings]["block"]
            found = [model.train_blocks(*frames(start, length), **SETTINGS[settings])
                     for start in range(first, first + steps, length)]
            blocks.extend(found)
            returned.append(sum(found) / len(found))
        else:
            inputs, targets = frames(first, steps)
            returned.append(model.train_blocks(inputs, targets, before_step=lambda pause: blocks.append(pause.losses[0])
                                               if pause.kind == "gradient" else None, **SETTINGS[settings]))
        first += steps
        if after_call is not None:
            after_call(number)
    return {"blocks": blocks, "returned": returned}
