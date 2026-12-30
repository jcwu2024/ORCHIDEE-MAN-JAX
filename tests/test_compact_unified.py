"""Boundary tests for the independent physical entry and native controls.

No local trajectory or XLA compilation.
"""

import copy

import pytest

from research.compact_physics.physical import inputs, reference


def test_reference_requires_same_control():
    site = next(iter(reference.PINS))
    case = dict(
        site=site,
        njsc=1,
        date0=715765,
        role="train",
        weather=[dict(snow=0) for _ in range(50)],
        effective=dict(VCMAX25=65),
        executed=dict(VCMAX25=65),
    )
    full = dict(input=copy.deepcopy(case), key=site, through=2010)
    reference.verify_origin(site, case, full)
    for delta in [
        dict(role="test"),
        dict(date0=715766),
        dict(executed=dict(VCMAX25=66)),
        dict(weather=case["weather"][:-1]),
        dict(njsc=2),
    ]:
        with pytest.raises(ValueError, match="unmatched"):
            reference.verify_origin(site, case | delta, full)
    with pytest.raises(ValueError, match="unmatched"):
        reference.verify_origin(site, case, full | dict(through=2009))
    full["input"]["weather"][-1]["snow"] = 1
    with pytest.raises(ValueError, match="unmatched"):
        reference.verify_origin(site, case, full)


def test_population_checks_bytes_before_decode(tmp_path):
    (tmp_path / "population.json").write_text("{}", encoding="ascii")
    with pytest.raises(ValueError):
        inputs.population(tmp_path)
