"""D17-C signed sources. Additional observations are scoring targets only."""

from typing import NamedTuple

import numpy as np

from ..d17 import c_config, route, source, split
from ..d17.split import require
from ..d18 import eval_pins, frozen
from . import spec


class Targets(NamedTuple):
    original: object
    lai: object


def audit_clock(example, labels):
    """Match post-step controls to raw inlets, and LAI to the entering leaf pool."""
    initial = example.initial.column
    lai = labels["lai"]
    require(lai.shape == (1825,) and np.isfinite(lai).all() and np.all(lai >= 0.0), "invalid LAI")
    leaf = np.r_[initial.plant.carbon[0], labels["carbon"][:-1, 0]]
    np.testing.assert_allclose(lai, leaf * 0.0153, atol=1e-10, rtol=0)
    np.testing.assert_allclose(initial.plant.lai, lai[0], atol=1e-10, rtol=0)
    for raw, name in (("humrel", "supply"), ("qsurf", "qsurf")):
        post = getattr(example.target, name)
        np.testing.assert_array_equal(post[:, :-1], labels[raw][:, 1:])
        np.testing.assert_array_equal(post[:-1, -1], labels[raw][1:, 0])
        np.testing.assert_array_equal(post[:, -1], labels["next_" + raw])
        np.testing.assert_array_equal(labels[raw][0, 0], getattr(initial.fast, raw))
    np.testing.assert_array_equal(labels["clock"], int(initial.clock) + 48 * np.arange(1, 1826))
    return lai


class Training(source.Source):
    def __init__(self, readers=2):
        super().__init__("train", readers=readers)

    def sample(self, station, first):
        packet = self.read(station, first)
        labels = packet[1]["labels"]

        # Hand the already verified packet to the original audit, without a second read.
        class Packet:
            stations = self.stations

            def read(self, s, y):
                require((s, y) == (station, first), "reader changed key")
                return packet

        ex, meta = source.Source.sample(Packet(), station, first)
        target = Targets(ex.target, audit_clock(ex, labels))
        return ex._replace(target=target), meta


def parent():
    groups = split.groups()
    binding, norm = frozen.settings()
    old = eval_pins.signed(eval_pins.FIT, "binding.json")
    index = route.read(route.OUT / "routes", "train", source.RELEASE)
    c_config.verify_training(index, source.RELEASE)
    require(
        old["code"] == eval_pins.CODE == spec.BASE["pilot_parent"]
        and old["parent"] == frozen.REV == spec.BASE["architecture"] == binding["code"]
        and old["source"] == source.RELEASE
        and old["teacher"] == route.BIND
        and old["stats"] == frozen.PIN["normalization.json"] == spec.BASE["norm_sha256"]
        and old["split"] == split.PIN
        and old["architecture"] == "D17"
        and old["scale"] == c_config.binding()
        and old["x64"]
        and float(norm.humidity.divisor) == spec.LOSS["sigma_q_day"]
        and eval_pins.PINS["epoch-02.npz"] == spec.BASE["weight_sha256"]
        and not set(groups["train"]).intersection(groups["validation"])
        and set(spec.CASES) <= set(index),
        "parent identity",
    )
    weights, _ = eval_pins.weights(eval_pins.FIT, 2, groups["validation"])
    result = eval_pins.signed(eval_pins.FIT, "validation-02.json")["results"]
    require(
        result["strict"] == result["passed"] == 67
        and abs(result["score"] - spec.SPEC["selection"]["baseline"]["score"]) < 1e-13,
        "parent score",
    )
    return weights, norm, result
