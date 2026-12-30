"""Recheck actual signed records, the strict votes, and the unmodified carbon trajectory."""

import numpy as np

from research.monthly_coarse_graining import bridge_cold_run as cold
from research.monthly_coarse_graining import hybrid_run
from research.monthly_coarse_graining.delivery_capture import verify

from ..renewal import events
from .contract import CHANNELS, LIMIT

WARNING_BITS = ("bad_soil", "bad_snow", "bad_combined")
FATAL_BITS = tuple(k for k in events.BAD if k not in WARNING_BITS)


def warnings(balances, bits):
    """The original < comparison, including equality as an exceedance."""
    mask = np.zeros(bits.shape, bool)
    verify(bits.ndim == 2 and bits.shape[1] == 48 and set(balances) == set(CHANNELS), "water series")
    for key, flag in zip(CHANNELS, WARNING_BITS, strict=True):
        x = balances[key]
        verify(x.dtype == np.float64 and x.shape == bits.shape and np.isfinite(x).all(), key)
        bad = np.abs(x) >= LIMIT
        np.testing.assert_array_equal(bad, events.flag(bits, flag))
        mask |= bad
    for key in FATAL_BITS:
        verify(not events.flag(bits, key).any(), key)
    return mask


def describe(values, begin=1):
    x = np.ravel(values)
    verify(x.size and np.isfinite(x).all(), "empty or nonfinite ledger")
    bad = abs(x) >= LIMIT
    peak = int(np.argmax(abs(x)))
    return dict(
        steps=x.size,
        count=int(bad.sum()),
        first=int(bad.argmax()) + begin if bad.any() else None,
        peak_k=peak + begin,
        peak_signed=float(x[peak]),
        maximum=float(abs(x[peak])),
        signed=float(x.sum()),
        absolute=float(abs(x).sum()),
        warning_signed=float(x[bad].sum()),
        warning_absolute=float(abs(x[bad]).sum()),
    )


def describe_all(balances, bits, begin=1):
    mask = warnings(balances, bits)
    return dict(
        strict=not mask.any(),
        warnings=int(mask.sum()),
        first=int(mask.argmax()) + begin if mask.any() else None,
        **{name: describe(balances[name], begin) for name in CHANNELS},
    )


def physical(fields, previous, end):
    """compact_run.audit 126–145. Only soil remains a recorded strict vote."""
    obs = fields["obs"]
    n = len(obs)
    verify(
        n > 0 and obs.shape == (n, 6) and all(len(x) == n and np.isfinite(x).all() for x in fields.values()), "fields"
    )
    np.testing.assert_array_equal(fields["clock"], int(previous.clock) + 48 * np.arange(1, n + 1))
    verify(int(end.clock) == fields["clock"][-1] and fields["carbon.valid"].all(), "daily clock or transition")
    carbon = fields["carbon.live_carbon"]
    np.testing.assert_allclose(end.plant.carbon[:12].sum(), carbon[-1], rtol=1e-14, atol=1e-10)
    delta = np.diff(np.r_[previous.plant.carbon[:12].sum(), carbon])
    residual = delta - obs[:, 1] + fields["carbon.death"] + fields["carbon.turnover"]
    close = dict(
        live_gC=float(abs(residual).max()),
        npp_gC=float(abs(obs[:, 0] - obs[:, 4] - obs[:, 5] - obs[:, 1]).max()),
        **{k: float(abs(fields["ledger." + k]).max()) for k in ("soil", "canopy", "evaporation", "energy")},
    )
    verify(
        all(np.isfinite(v) and (k == "soil" or v < (1e-7 if k == "energy" else LIMIT)) for k, v in close.items()),
        ("physical closure", close),
    )
    return dict(closure=close, last_clock=int(end.clock), min_soil_K=float(fields["ledger.heat_min"].min()))


def closure(fields, first, end, amount):
    """bridge_cold_run.audit 81–103. Preserve original carbon and non-water thresholds."""
    n = len(fields["clock"])
    verify(n >= 2 and int(first.clock) == 48 and int(end.clock) == n * 48, "endpoints")
    np.testing.assert_array_equal(fields["clock"], 48 * np.arange(1, n + 1))
    verify(all(len(x) == n and np.isfinite(x).all() for x in fields.values()) and fields["carbon.valid"].all(), "daily")
    np.testing.assert_array_equal(fields["obs"][0, [0, 1, 4, 5]], 0)
    np.testing.assert_allclose(first.plant.carbon[:12].sum(), fields["carbon.live_carbon"][0], rtol=0, atol=1e-10)
    for i, key in enumerate(("gpp", "npp", "agb", "bgb", "resp_maint", "resp_growth")):
        np.testing.assert_array_equal(fields["obs"][:, i], fields["carbon." + key])
    data = cold.ledger(fields, amount)
    result = hybrid_run.audit(data, 0.0)
    actual = np.diff(np.r_[0.0, data[:, 6]]) - data[:, 7] - data[:, 1] + data[:, 8] + data[:, 9]
    np.testing.assert_allclose(actual, fields["carbon.balance"], rtol=0, atol=LIMIT)
    check = physical({k: v[1:] for k, v in fields.items()}, first, end)
    for key in ("soil", "canopy", "evaporation", "energy"):
        peak = float(abs(fields["ledger." + key]).max())
        verify(key == "soil" or peak < (1e-7 if key == "energy" else LIMIT), key)
        result["closure"][key] = peak
    result.update(
        min_soil_K=float(fields["ledger.heat_min"].min()), last_clock=check["last_clock"], amount=float(amount), days=n
    )
    return result
