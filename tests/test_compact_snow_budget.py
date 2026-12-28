"""A missing flux is a quantity to measure. Never infer it from an apparent snow imbalance."""

from types import SimpleNamespace

import numpy as np
import pytest

from research.compact_physics.atlas import snow_budget as s
from research.compact_physics.atlas.snow_review import identity_only


def test_independently_bound_packet_comparison_refuses_extra_differences():
    identity_only(b"step-old-end", b"step-new-end", ("old", "new"))
    for old, new in [(b"step-old-end", b"step-new-end1"), (b"t-old", b"T-new")]:
        with pytest.raises(ValueError, match="outside run_id"):
            identity_only(old, new, ("old", "new"))
    for old, new in [(b"old-old", b"new-new"), (b"old", b"old")]:
        with pytest.raises(ValueError, match="ambiguous identity"):
            identity_only(old, new, ("old", "new"))


def test_debit_is_the_measured_flux_and_clocked_not_the_soil_sink():
    a = np.array
    v = dict(
        clock=np.arange(100, 103),
        old_snow=a([0.0, 2.0, 1.0]),
        snow=a([2.0, 1.0, 0.0]),
        melt=a([0.0, 0.25, 1.0]),
        total_melt=a([0.0, 0.25, 1.0]),
        extra_melt=np.zeros(3),
        vegetated=np.ones(3),
        nonveg=np.zeros((3, 2)),
        rain=np.zeros(3),
        precip_snow=a([2.0, 0.0, 0.0]),
        vevapsno=a([0.0, 0.75, 0.0]),
        soil_sink=a([0.0, 0.0, 0.125]),
    )
    t = s.ledger(v)
    assert t["before_sublimation"] == t["measured_sublimation"] == 0.75
    assert t["max_abs"] == t["residual"] == 0 and t["debit_clocks"] == [101]
    assert t["soil_sink"] == 0.125
    assert s.ledger(dict(v, vevapsno=np.zeros(3)))["residual"] == 0.75
    with pytest.raises(ValueError, match="snow carry"):
        s.ledger(dict(v, old_snow=a([0.0, 2.0, 1.125])))
    with pytest.raises(ValueError, match="other snow fraction"):
        s.ledger(dict(v, vegetated=np.full(3, 0.5)))
    with pytest.raises(ValueError, match="other melt"):
        s.ledger(dict(v, extra_melt=a([0.0, 1.0, 0.0])))
    with pytest.raises(ValueError, match="clock gap"):
        s.ledger(dict(v, clock=a([100, 102, 103])))


def test_monitor_forwards_original_result_and_reads_explicit_output(monkeypatch):
    row, state, result = {}, object(), object()
    snow = SimpleNamespace(vevapsno=[0.3], subsnownobio=[[0.0]], snowmelt_from_maxmass=[0.0])
    caller = SimpleNamespace(
        module_inputs=dict(vegtot=[1.0], precip_rain=[0.0], tot_melt=[0.1], subsinksoil=[0.2]),
        snow_step=snow,
        bucket_snow_step=None,
    )

    def previous(x, k):
        assert x is state and k == "hydrol_previous_step_state"
        return {"snow": [0.4]}

    def forward(**kw):
        assert kw["hydrol_module"] is caller
        return result

    monkeypatch.setattr(s.d, "_previous_state_component_fields", previous)
    watch = s.observe(forward, row, dict(previous_state=state))
    assert watch(hydrol_module=caller) is result
    assert row["vevapsno"] == 0.3 and row["soil_sink"] == 0.2 and row["old_snow"] == 0.4
    caller.snow_step = None
    with pytest.raises(ValueError, match="explicit snow required"):
        watch(hydrol_module=caller)
    with pytest.raises(ValueError, match="one component"):
        s.trace.observe(forward, 1, 2, [], inlets=True, monitor=s.observe)
