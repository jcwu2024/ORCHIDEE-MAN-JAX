"""Synthetic architecture probe tests with no training or independent data."""

from functools import partial
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify

from research.monthly_coarse_graining import architecture_probe as probe
from research.monthly_coarse_graining import capacity_probe as capacity
from research.monthly_coarse_graining.checked_fit import preserve_checks


class Carbon(NamedTuple):
    valid: object
    balance: object


class Daily(NamedTuple):
    obs: object
    carbon: Carbon


def test_signed_forward_and_parameter_reverse_share_projection_and_multipliers():
    flags = []

    def integrate(site, column, params, days, p, norm, *, variant, signed, trace, remat):
        flags.append((variant, signed, trace, remat))
        row = jnp.stack((params[0], 0.0, params[2], params[3], params[1], 0.0))
        obs = jnp.broadcast_to(row, (365, 6))
        return jnp.array(1.0), Daily(obs, Carbon(jnp.ones(365, bool), jnp.zeros(365)))

    with jax.enable_x64():
        args = (None, None, None, None, jnp.array([2.0, 3.0, 5.0, 7.0]), None)
        fn = partial(probe.forecast, integrate=integrate, variant="attention")
        error, fwd = checkify.checkify(fn)(*args)
        error.throw()
        scalar = preserve_checks(partial(probe.parameter_value, integrate=integrate, variant="attention"))
        error, reverse = checkify.checkify(jax.value_and_grad(scalar))(jnp.ones(4), *args)
        error.throw()
        np.testing.assert_allclose(reverse[0], fwd[2], rtol=0, atol=1e-12)
        np.testing.assert_allclose(reverse[1], [2.0, 0.3, 0.05, 0.07], rtol=0, atol=1e-12)
    assert flags == [("attention", True, False, False), ("attention", True, False, True)]


def fake_process():
    return SimpleNamespace(memory_info=lambda: SimpleNamespace(peak_wset=2**20))


class Terminal(NamedTuple):
    clock: object
    memory: object
    roots: object
    humrel: object


def forward():
    obs = np.ones((3, 6), dtype=np.float64)
    return (
        obs,
        Terminal(np.array(99, dtype=np.int64), np.array([0.1, 0.2]), np.array([0.0, 1.0]), np.array(1e-8)),
        np.array(0.1),
    )


def forward_summary(output):
    return {"value": float(output[2]), "clock": int(output[1].clock), "count": int(np.sum(output[0][:, 0] == 0))}


def phase(output, summarize):
    entry = dict(output_sha256=capacity.fingerprint(output), values=summarize(output))
    return dict(status="ok", warmup=entry, samples=[entry] * 3)


def legacy(output, calls):
    def build():
        calls.append("build")

        def call():
            calls.append("call")
            return output, {"kernel": 1}

        return call, {"compile": 1}

    return build


def test_exact_archive_path_covers_every_leaf_without_legacy_rerun():
    value = forward()
    receipt = phase(value, forward_summary)
    calls = []
    result = probe.control_check(
        "forward", receipt, receipt, value, legacy(value, calls), forward_summary, fake_process()
    )
    assert result["status"] == "ok" and result["archive_hash_match"]
    assert calls == [] and result["leaves"] == 6 and result["elements"] == 25


def test_float_fallback_compares_old_full_tree_and_preserves_timing():
    ref = forward()
    changed = (ref[0] + 1e-9, ref[1], ref[2])
    calls = []
    result = probe.control_check(
        "forward",
        phase(ref, forward_summary),
        phase(changed, forward_summary),
        changed,
        legacy(ref, calls),
        forward_summary,
        fake_process(),
    )
    assert result["status"] == "ok" and not result["archive_hash_match"]
    assert result["legacy_archive_hash_match"] and calls == ["build", "call"]
    assert result["tree"]["count"] == 25 and 0.0 < result["tree"]["max_abs"] <= probe.ATOL
    assert result["discrete"]["pass_all"]


def test_float_fallback_rejects_threshold_sign_change_even_below_absolute_tolerance():
    ref = forward()
    ref[0][0, 0] = 0.0
    changed = (ref[0].copy(), ref[1], ref[2])
    changed[0][0, 0] = 1e-9
    result = probe.control_check(
        "forward",
        phase(ref, forward_summary),
        phase(changed, forward_summary),
        changed,
        legacy(ref, []),
        forward_summary,
        fake_process(),
    )
    assert not result["discrete"]["pass_all"] and result["tree"]["pass_all"]
    assert result["status"] == "failed"


def test_terminal_root_and_supply_switches_remain_exact_below_tolerance():
    ref = forward()
    end = ref[1]._replace(roots=np.array([1e-9, 1.0]), humrel=np.array(1.1e-8))
    changed = (ref[0], end, ref[2])
    result = probe.control_check(
        "forward",
        phase(ref, forward_summary),
        phase(changed, forward_summary),
        changed,
        legacy(ref, []),
        forward_summary,
        fake_process(),
    )
    assert result["tree"]["pass_all"]
    assert result["discrete"]["fields"]["terminal_root_support"]["mismatch"] == 1
    assert result["discrete"]["fields"]["terminal_supply_gate"]["mismatch"] == 1
    assert result["status"] == "failed"


def test_float_diagnostic_counters_are_exact():
    ref = np.zeros(9, dtype=np.float64)
    changed = ref.copy()
    changed[8] = 1e-9
    values = probe.compare_values({"stats": ref.tolist()}, {"stats": changed.tolist()}, "joint")
    assert values["fields"]["stats"]["mismatch"] == 0
    assert values["fields"]["exact_counts"]["mismatch"] == 1 and not values["pass_all"]


def test_incomplete_phase_rejected_without_recomputation():
    val = forward()
    old = phase(val, forward_summary)
    current = phase(val, forward_summary)
    current["samples"] = []
    calls = []
    result = probe.control_check("forward", old, current, val, legacy(val, calls), forward_summary, fake_process())
    assert result["status"] == "failed" and "incomplete" in result["reason"] and calls == []


def test_all_four_receipt_fingerprints_must_match():
    val = forward()
    record = phase(val, forward_summary)
    record["samples"] = list(record["samples"])
    record["samples"][2] = dict(record["samples"][2], output_sha256="1" * 64)
    with pytest.raises(ValueError, match="changing"):
        probe.entries(record)
