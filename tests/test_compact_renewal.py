"""Light structural tests. No station model execution."""

from dataclasses import replace

import pytest

from research.compact_physics.winter import chain


def test_repeat_never_accepts_cross_despite_same_december():
    weather = [dict(year=y, snow=0, half=str(y)) for y in range(1961, 2011)]
    old = dict(site="249.0-113.0", name="repeat", intervention=True, effective=dict(vcmax=55.9375), weather=weather[:2])
    now = dict(old, executed=old["effective"], weather=weather)
    chain.parent_inputs(old, now, chain.REPEAT)
    chain.parent_inputs(old, dict(now, weather=weather[:2]), chain.REPEAT, years=2)
    for prefix in (chain.CROSS, replace(chain.REPEAT, receipt=chain.CROSS.receipt)):
        with pytest.raises(ValueError, match="changed parent"):
            chain.parent_inputs(old, now, prefix)
    for modified in [
        dict(old, name="cross"),
        dict(old, weather=[weather[0], dict(weather[1], half="different")]),
    ]:
        with pytest.raises(ValueError, match="changed parent"):
            chain.parent_inputs(modified, now, chain.REPEAT)
    with pytest.raises(ValueError, match="changed parent"):
        chain.parent_inputs(old, dict(now, weather=weather[:2]), chain.REPEAT)
