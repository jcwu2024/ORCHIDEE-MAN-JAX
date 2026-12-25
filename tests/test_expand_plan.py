"""Opt-in D6 whitelist and the unchanged, disjoint D5 receipt contract."""

import csv
import os
import subprocess
import sys

import pytest

from research.monthly_coarse_graining import expand_plan as plan
from research.monthly_coarse_graining import multisoil_common as common


def test_whitelist():
    records = list(csv.DictReader(common.roster.TABLE.read_text(encoding="utf8").splitlines(), delimiter="\t"))
    assert [plan.check(s, records) for s in plan.SITES] == [7, 3, 5, 2, 3, 5, 2, 3]
    with pytest.raises(ValueError, match="outside"):
        plan.check("021.0-111.0", records)
    row = next(r for r in records if r["site"] == "297.0-089.0")
    row["block_roles"] = "test"
    with pytest.raises(ValueError, match="static evidence"):
        plan.check("101.0-117.0", records)


@pytest.mark.parametrize("campaign, expected", [("", "multisoil_631620da"), (plan.NAME, plan.NAME)])
def test_d5_d6_isolation(campaign, expected):
    env = dict(os.environ, ORCHIDEE_HYBRID_CAMPAIGN=campaign)
    result = subprocess.run(
        [
            sys.executable, "-B", "-c",
            "from research.monthly_coarse_graining import multisoil_common as c;"
            "print(c.OUT.name,c.PLAN,c.scope('297.0-089.0'));",
        ],
        env=env, text=True, capture_output=True, check=True,
    )
    name, digest, soil = result.stdout.split()
    assert (name, soil) == (expected, "7")
    assert (digest == plan.PROTOCOL) == bool(campaign)
