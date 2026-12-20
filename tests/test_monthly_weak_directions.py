import json

import numpy as np
import pytest

from research.monthly_coarse_graining import independent_response as independent
from research.monthly_coarse_graining import training_secants
from research.monthly_coarse_graining import weak_directions as study


def test_complete_actual_training_history_rejects_supplemental_arm():
    roster = {"rows": [{"site": str(i), "status": "admitted"} for i in range(29)]}
    tasks = [(1, [[r["site"], arm]]) for r in roster["rows"] for arm in study.FIT_ARMS[1:]]
    meta = {
        "history": [
            {"step": i, "epoch": epoch, "examples": [{"key": k} for k in keys]}
            for i, (epoch, keys) in enumerate(tasks, 1)
        ],
        "completed": len(tasks),
        "epochs": 1,
        "contract": {"schedule": study.sha(json.dumps(tasks).encode())},
    }
    assert study.schedule(meta, roster, paired=True)["examples"] == 116
    meta["history"][0]["examples"][0]["key"] = ["0", "resp_plus"]
    with pytest.raises(ValueError, match="ordinary-only"):
        study.schedule(meta, roster, paired=True)


def test_center_survives_missing_base_and_uses_physical_scale():
    base = np.full((2190, 6), 10.0)
    h = independent.PAIRS["residence"][2]
    z = np.full_like(base, 2.0)
    actual = {arm: base.copy() for arm in independent.ARM_NAMES}
    actual["residence_minus"] -= h * z
    actual["residence_plus"] += h * z
    forecast = {"residence_minus": base - h * z, "residence_plus": base + h * z}
    forecast["residence_plus"][1095:] = base[1095:] - h * 3 * z[1095:]
    center = study.central_metrics(actual, forecast)
    assert list(center["first_three"]) == ["residence"]
    first = center["first_three"]["residence"]
    last = center["last_three"]["residence"]
    assert first["weighted_l2_error"] == 0.0
    assert last["cosine"] == pytest.approx(-1)
    assert last["relative_l2"] == pytest.approx(2)
    assert last["weighted_half_contrast_l2_error"] == pytest.approx(h * last["weighted_l2_error"])
    channels = training_secants.channel_responses(actual, forecast)
    assert channels["first_three"]["residence"]["GPP"]["informative"]
    assert not channels["last_three"]["residence"]["GPP"]["same_direction"]


def test_strict_failure_never_disappears_in_signed_success():
    strict = (None, None, {"status": "failed", "reason": "unsupported plant transition at 48 gpp=-0.1"})
    daily = {"obs": np.array([[-0.1] + [0.0] * 5]), "clock": np.array([48])}
    current = (daily, {}, {"status": "ok"})
    result = study.overlap(strict, current)
    assert result["status"] == "strict_failed_signed_ok" and result["negative_recovered"]
    assert strict[-1]["status"] == "failed"
