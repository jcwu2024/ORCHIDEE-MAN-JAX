"""Climate order, isolation and stage wiring for the C1 extension."""

from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_scale_roster as roster
from research.monthly_coarse_graining import bridge_scale_teacher as teacher


def test_frozen_climate_prefix():
    rng = np.random.default_rng(43)
    sites = [f"{i:03d}.0-101.0" for i in range(56)]
    values = {s: rng.normal(size=5).tolist() for s in sites}
    anchors = sites[:8]
    order, dist, mean, sd, z = roster.prior.climate.rank(values, anchors, 32)
    rows = []
    for s in sites:
        i = order.index(s) + 1 if s in order[:16] else 0
        rows.append(
            dict(
                site=s,
                rank=i,
                distance=dist[s] if i else None,
                standardized=z[s],
                values=values[s],
                role="earlier" if i or s in anchors else "candidate",
            )
        )
    plan = dict(
        population=rows,
        population_mean=mean,
        population_sd=sd,
        anchors=anchors,
        transfer=order[:4],
        order=order[4:16],
        excluded=["f1", "f2"],
    )
    updated, selected = roster.extend(plan)
    assert selected == order[16:32] and sum(r["role"] == "scale" for r in updated) == 16
    assert all(a is b or (a["role"] == "candidate" and a["rank"] == 0) for a, b in zip(rows, updated, strict=True))
    plan["order"].reverse()
    with pytest.raises(ValueError, match="sixteen"):
        roster.extend(plan)


def test_original_registration_restored_on_failure(tmp_path):
    engine = teacher.engine
    original = (
        engine.roster,
        engine.plan_contract,
        engine.SOURCES,
        engine.labels.stage_adapter,
        engine.teacher.stage_spec,
    )
    args = SimpleNamespace(
        root=tmp_path,
        cache=tmp_path / "cache",
        output=tmp_path / "out",
        cpu=20,
        registration="0" * 40,
        selection="1" * 64,
    )
    row = dict(site="281.0-103.0", rank=17)
    path = engine.attempt_path(args.output, row, 1)
    with pytest.raises(RuntimeError, match="interrupt"), teacher.binding():
        assert engine.roster is roster and engine.plan_contract is roster.plan_contract
        assert engine.SOURCES == teacher.SOURCES
        with engine.labels.stage_adapter(args):
            worker, options, receipt = engine.teacher.stage_spec(args, row, path, "labels")
            assert worker == "bridge_scale_labels" and receipt == path / "labels-result.json"
            parsed = engine.labels.options(["--root", str(tmp_path), *options])
            assert parsed.cpu == 20 and parsed.output == args.output and parsed.registration == args.registration
            raise RuntimeError("interrupt")
    assert original == (
        engine.roster,
        engine.plan_contract,
        engine.SOURCES,
        engine.labels.stage_adapter,
        engine.teacher.stage_spec,
    )
