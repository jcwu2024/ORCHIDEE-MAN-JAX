"""The approved design snapshot fixes the data, scales, and one exploratory candidate."""

import json
import math
from pathlib import Path

from ..d17 import c_config, route
from ..d17.split import require, sha

PIN = "aed646c60a65f644ef6028828ce3d7a2210bc8a40b39efca19822e4b524ee799"
raw = Path(__file__).with_name("d19.json").read_bytes().replace(b"\r\n", b"\n")
require(sha(raw) == PIN, "unregistered D19 design")
SPEC = json.loads(raw)
LOSS = SPEC["loss"]
BASE = SPEC["base"]
PILOT = SPEC["pilot"]
NETWORK = SPEC["network"]
WIDTH = NETWORK["n_total"]
NEW = NETWORK["n_new"]
OLD = WIDTH - NEW
SIGMA = tuple(LOSS["sigma_log_lai_by_first_year"][str(y)] for y in route.YEARS)
CASES = ("275.0-093.0", "281.0-099.0")

require(
    BASE["teacher"] == route.BIND["physical"]
    and BASE["read_test"] is False
    and LOSS["base_scales"] == c_config.SCALE
    and tuple(LOSS["weights"]) == c_config.WEIGHTS == (0.2,) * 5
    and LOSS["sigma_h_day"] == c_config.SCALE["supply"]
    and all(math.isfinite(x) and x > 0 for x in SIGMA)
    and (WIDTH, OLD, NEW) == (366381, 357857, 8524),
    "definition or physical cohort changed",
)


def rates(step):
    """One-based accepted updates, including a partial final station batch."""
    require(1 <= step <= 680 and int(step) == step, "optimizer schedule")
    factor = step / 17 if step <= 17 else 0.1 + 0.45 * (1 + math.cos(math.pi * (step - 17) / 663))
    return [factor * PILOT["peak_lr"][k] for k in ("inherited", "new")]
