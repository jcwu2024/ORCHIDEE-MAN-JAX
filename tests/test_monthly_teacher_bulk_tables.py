"""Keep the cohort denominator and original-parameter controls in the published audit."""

import pytest

from research.monthly_coarse_graining import teacher_bulk_tables as t


def test_table_rejects_missing_extra_and_incomplete_baseline():
    data = []
    rows = [dict(site="a", base="pin", extra="four"), dict(site="b", base=None, extra=None)]
    for group, names in (("base", t.bulk.BASE), ("extra", t.bulk.EXTRA)):
        for arm in names:
            data.append(
                dict(
                    site="a",
                    group=group,
                    arm=arm,
                    days="18250",
                    clock="876000",
                    fields="54",
                    live_gC="1.e-9",
                    npp_gC="1.e-12",
                    canopy="0",
                    soil="0",
                    evaporation="1.e-15",
                    energy="1.e-9",
                    first_max_abs="3.e-16",
                    base_max_abs="0" if arm == "base" else "NA",
                )
            )
    assert t.validate(data, rows)["live_gC"] == 1.0e-9
    with pytest.raises(ValueError, match="accepted rows"):
        t.validate(data[:-1], rows)
    data[0]["base_max_abs"] = "NA"
    with pytest.raises(ValueError, match="availability"):
        t.validate(data, rows)
    data[0]["base_max_abs"] = "1.e-4"
    with pytest.raises(ValueError, match="changed control"):
        t.validate(data, rows)
