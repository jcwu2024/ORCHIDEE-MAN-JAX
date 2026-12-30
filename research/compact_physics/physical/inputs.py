"""Bind the paper experiment independently of the earlier station decisions.

The roster is a deployment manifest only. Numerical eligibility is checked
against the actual run.def, static input, column and driver arrays.
"""

import json
from collections import Counter

from research.monthly_coarse_graining.delivery_capture import verify

from ..global_validation import drivers, inventory
from ..renewal import cohort
from ..supply.quota import RT
from ..winter.forcing import COLUMNS, TR

TAG = "compact-unified-54eef0c6"
OUTPUT = RT / "outputs/research" / TAG
TRANSFER = RT / "transfer" / TAG
WORK = RT / "worktrees" / TAG


def population(folder=TR):
    plan = json.loads(inventory.pinned(folder / "population.json", inventory.PLAN))
    inventory.pinned(folder / "decks.zip", plan["decks"])
    rows = plan["sites"]
    verify(
        len(rows) == 669
        and plan["calendar"] == "noleap"
        and plan["step"] == 1800
        and all(k == v["site"] for k, v in rows.items())
        and Counter(v["isolation"] for v in rows.values()) == {"train": 451, "dev": 68, "test": 150},
        "paper cohort or driver calendar changed",
    )
    return plan


class PaperAssets(cohort.Assets):
    """Same DIM2 materialization as the 95-site audit. No previous result lookup."""

    def __init__(self):
        plan = population()
        self.rows = plan["sites"]
        self.scope = {k: dict(site=k, role=v["isolation"]) for k, v in self.rows.items()}
        self.raw = json.loads(inventory.pinned(TR / "raw-01/receipt.json", COLUMNS))
        verify(self.raw["plan"] == inventory.PLAN and self.raw["order"] == list(self.rows), "raw identity")
        self.records = drivers.assets(RT, plan)
        self.weather = drivers.weather_reader(TR / "decks.zip")

    def bind(self, key, home, log, years):
        from research.monthly_coarse_graining import compact_package as pkg

        from ..renewal import records

        start, days = super().bind(key, home, log, years)
        log["days_digest"] = records.tree_signature(pkg.flatten(days))
        return start, days
