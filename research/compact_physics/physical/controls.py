"""Recheck the actual paper configuration family without integrating a model.

The station-free contract is defined by physics. The population below is
only for auditing historical coverage of those conditions after the fact.
"""

import argparse
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify
from research.monthly_coarse_graining.multisoil_physics import audit_deck
from research.monthly_coarse_graining.native_carbon_inputs import validate_deck

from .. import transition
from ..global_validation import inventory
from ..renewal import records
from ..source_water import contract
from . import independent, inputs

VARIABLES = (*independent.PARAMETERS, "ARJV")
GRID = ("LIMIT_EAST", "LIMIT_NORTH", "LIMIT_WEST", "LIMIT_SOUTH")


def examined(buf, proof):
    """Check logged activation and constants. No context, step or CPU compilation required."""
    verify(sha(buf) == proof["deck"], "wrong deck")
    v = dict(line.split(" = ", 1) for line in buf.decode().splitlines())
    role = independent.validate_path(v)
    water = contract.switches(buf)
    phase = transition.check_deck(buf)
    controls = audit_deck(buf)
    x = validate_deck(v, proof)
    np.testing.assert_array_equal(x, proof["parameter_readback"])
    verify(float(v["ARJV__00014"]) == proof["arjv"] and len(v) == proof["compared_keys"], "materialization")
    verify(
        all(v[k] == val == "NONE" for k, val in proof["restart"].items()) and float(v["TIME_SKIP"]) == 0, "cold inputs"
    )
    return v, dict(required=role, water=water, phase=phase, soil=controls)


def review(kit):
    plan = inputs.population(kit)
    prior = None
    values = {}
    texture = Counter()
    with ZipFile(kit / "decks.zip") as archive:
        sites = plan["sites"]
        verify(
            len(archive.namelist()) == 670 and set(archive.namelist()) == {"weather.src"} | {s + ".def" for s in sites},
            "paper package",
        )
        for key, entry in sites.items():
            v, controls = examined(archive.read(key + ".def"), entry["paper"])
            if prior is None:
                prior = controls
                values = {k: set() for k in v}
            verify(controls == prior and v.keys() == values.keys(), "changing physical controls")
            for k, x in v.items():
                values[k].add(x)
            code = entry["njsc"]
            verify(code in independent.TEXTURES, "texture")
            texture[code] += 1
    distinct = {k: len(v) for k, v in values.items() if len(v) > 1}
    verify(set(distinct) == {k + "__00014" for k in VARIABLES} | set(GRID), "unaccounted site variation")
    return dict(
        plan=inventory.PLAN,
        deck_archive=plan["decks"],
        sites=sum(texture.values()),
        fields=len(values),
        shared=len(values) - len(distinct),
        varying=distinct,
        texture={str(k): n for k, n in texture.items()},
        fixed=prior,
        context_or_trajectory_test=False,
        release=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kit", type=Path)
    p.add_argument("new_file", type=Path)
    args = p.parse_args()
    print(records.write(args.new_file, records.encode(review(args.kit))))
