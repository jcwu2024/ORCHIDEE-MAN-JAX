"""Diagnostics for a single continuous rollout with prescribed exchange.

Inputs are the unbatched arrays returned by load_site and rollout.  The only
initial state is day 1's recorded inlet; later entries use the model's own
previous exit. Periods are slices of that same trajectory, never restarts.
All fluxes are mm per 1800 s step; moisture, supply, and limit are unitless.
The potential-weighted limit error is an exposure proxy, not evaporation or
energy feedback: exchange and potential evaporation remain prescribed.
"""

import numpy as np


def _number(x):
    return float(x) if np.isfinite(x) else None


def _inputs(f, labels, q, out):
    q = np.asarray(q)
    if q.ndim != 3 or q.shape[0] not in (7, 101) or q.shape[1:] != (48, 13):
        raise ValueError("expected a complete unbatched 7- or 101-day rollout [days, 48, 13]")
    n = q.shape[0]
    expected = {
        "final_mc": (n, 48, 11),
        "roots": (n, 48, 11),
        "inlet_us": (n, 48, 11),
        "dz": (n, 48, 11),
        "sink": (n, 48, 11),
        "humrel": (n, 48),
        "swdown": (n, 48),
        "under": (n, 48),
        "limit": (n, 48),
        "limit_out": (n, 48),
        "potential": (n, 48),
        "transpir": (n, 48),
        "runoff": (n, 48),
        "drain": (n, 48),
    }
    arrays = {name: np.asarray(f[name]) for name in expected}
    for name, shape in expected.items():
        if arrays[name].shape != shape:
            raise ValueError(f"{name}: expected {shape}, got {arrays[name].shape}")
    arrays.update(
        q=q,
        proposal=np.asarray(labels.proposal),
        alpha_mask=np.asarray(labels.alpha_mask),
        b_mask=np.asarray(labels.b_mask),
        mc=np.asarray(out.soil.mc),
        roots_out=np.asarray(out.soil.roots),
        us=np.asarray(out.soil.us),
        sink_out=np.asarray(out.sink),
        under_out=np.asarray(out.under),
        runoff_out=np.asarray(out.runoff),
        drain_out=np.asarray(out.drain),
        limit_out_model=np.asarray(out.limit),
        feasible=np.asarray(out.feasible),
        balance=np.asarray(out.balance),
    )
    for name in ("proposal",):
        if arrays[name].shape != (n, 48, 13):
            raise ValueError(f"invalid {name} shape")
    for name in ("mc", "roots_out", "us", "sink_out"):
        if arrays[name].shape != (n, 48, 11):
            raise ValueError(f"invalid {name} shape")
    for name in (
        "alpha_mask",
        "b_mask",
        "under_out",
        "runoff_out",
        "drain_out",
        "limit_out_model",
        "feasible",
        "balance",
    ):
        if arrays[name].shape != (n, 48):
            raise ValueError(f"invalid {name} shape")
    # Never turn a numerical failure into a plausible gate or count.
    for name, a in arrays.items():
        if not np.isfinite(a).all():
            raise ValueError(f"non-finite rollout input: {name}")
    return arrays


def _steps(a):
    n = a["q"].shape[0]
    h_exit = a["us"].sum(-1).reshape(-1)
    h = np.concatenate(([a["inlet_us"][0, 0].sum()], h_exit[:-1])).reshape(n, 48)
    limit = np.concatenate(([a["limit"][0, 0]], a["limit_out_model"].reshape(-1)[:-1])).reshape(n, 48)
    supply, ref = h > 1e-8, a["humrel"] > 1e-8
    light = a["swdown"] > 1e-8
    mc_err = a["mc"] - a["final_mc"]
    dz = a["dz"][0, 0]
    weights = (dz + np.r_[dz[1:], 0.0]) / 2
    return dict(
        mc_error=mc_err,
        h_error=h - a["humrel"],
        root_error=np.any((a["roots_out"] > 0) != (a["roots"] > 0), axis=-1),
        light=light,
        gate=supply != ref,
        missed=light & ref & ~supply,
        false=light & ~ref & supply,
        supply=supply,
        # uptake() withdraws all prescribed demand only when its entry gate is open.
        unmet=np.where(supply, 0.0, np.maximum(a["transpir"], 0.0)),
        limit_error=a["limit_out_model"] - a["limit_out"],
        entry_limit_error=limit - a["limit"],
        exposure=np.maximum(a["potential"], 0.0) * np.abs(limit - a["limit"]),
        storage_gap=mc_err @ weights,
        take_gap=(a["sink_out"] - a["sink"]).sum(-1),
        runoff_gap=a["runoff_out"] - a["runoff"],
        drain_gap=a["drain_out"] - a["drain"],
    )


def daily(f, labels, q, out):
    """Return one numpy array per diagnostic, each indexed by absolute day.

    Storage is the signed end-of-day model-minus-teacher difference. Flux gaps
    are model minus teacher summed over each day. The exposure proxy sums
    max(potential, 0) * abs(entry limit error), in mm; it is not actual ET.
    Non-finite inputs raise ValueError so failed rollouts cannot appear valid.
    """
    a = _inputs(f, labels, q, out)
    s = _steps(a)
    return dict(
        day=np.arange(1, len(q) + 1),
        mc_rmse=np.sqrt(np.mean(s["mc_error"] ** 2, axis=(1, 2))),
        h_mae=np.mean(np.abs(s["h_error"]), axis=1),
        root_day=s["root_error"][:, -1],
        root_steps=s["root_error"].sum(axis=1),
        light_steps=s["light"].sum(axis=1),
        light_gate_steps=(s["gate"] & s["light"]).sum(axis=1),
        missed_light_supply_steps=s["missed"].sum(axis=1),
        false_light_supply_steps=s["false"].sum(axis=1),
        limit_mae=np.mean(np.abs(s["limit_error"]), axis=1),
        entry_limit_mae=np.mean(np.abs(s["entry_limit_error"]), axis=1),
        potential_limit_exposure_mm=s["exposure"].sum(axis=1),
        max_balance_mm=np.max(np.abs(a["balance"]), axis=1),
        infeasible_steps=(~a["feasible"].astype(bool)).sum(axis=1),
        under_steps=a["under_out"].astype(bool).sum(axis=1),
        end_storage_gap_mm=s["storage_gap"][:, -1],
        unmet_demand_mm=s["unmet"].sum(axis=1),
        signed_take_gap_mm=s["take_gap"].sum(axis=1),
        signed_runoff_gap_mm=s["runoff_gap"].sum(axis=1),
        signed_drain_gap_mm=s["drain_gap"].sum(axis=1),
    )


def summarize(f, labels, q, out):
    """Summarize a complete free rollout in JSON-compatible dictionaries.

    First root mismatch days use absolute 1-based rollout days; runs are
    clipped to each period. end_storage_gap_mm is model minus teacher at the
    period's final step, not change from its start. unmet_demand_mm is positive
    prescribed transpiration on closed own-supply gates; it is not a coupled
    recalculation. The limit exposure uses entry limits, including day starts.
    """
    a = _inputs(f, labels, q, out)
    s = _steps(a)
    n = len(q)
    periods = {"full": (0, n)}
    if n == 101:
        periods.update(early=(0, 7), dry=(7, 84), rewet=(84, 101), fit=(0, 84))
    result = {}
    for name, (lo, hi) in periods.items():
        ix = slice(lo, hi)
        roots = s["root_error"][ix, -1]
        days = np.flatnonzero(roots)
        edges = np.flatnonzero(np.diff(np.r_[False, roots, False]))
        longest = int(np.max(edges[1::2] - edges[::2])) if edges.size else 0
        mc = s["mc_error"][ix]
        result[name] = dict(
            days=hi - lo,
            mc_rmse=_number(np.sqrt(np.mean(mc**2))),
            mc_max=_number(np.max(np.abs(mc))),
            h_mae=_number(np.mean(np.abs(s["h_error"][ix]))),
            root_steps=int(s["root_error"][ix].sum()),
            root_days=int(roots.sum()),
            first_root_day=int(lo + days[0] + 1) if days.size else None,
            longest_root_run_days=longest,
            light_steps=int(s["light"][ix].sum()),
            light_gate_steps=int((s["gate"][ix] & s["light"][ix]).sum()),
            gate_steps=int(s["gate"][ix].sum()),
            missed_light_supply_steps=int(s["missed"][ix].sum()),
            false_light_supply_steps=int(s["false"][ix].sum()),
            limit_mae=_number(np.mean(np.abs(s["limit_error"][ix]))),
            entry_limit_mae=_number(np.mean(np.abs(s["entry_limit_error"][ix]))),
            potential_limit_exposure_mm=_number(s["exposure"][ix].sum()),
            max_balance_mm=_number(np.max(np.abs(a["balance"][ix]))),
            infeasible_steps=int((~a["feasible"][ix].astype(bool)).sum()),
            under_steps=int(a["under_out"][ix].astype(bool).sum()),
            under_errors=int((a["under_out"][ix] != a["under"][ix]).sum()),
            end_storage_gap_mm=_number(s["storage_gap"][hi - 1, -1]),
            unmet_demand_mm=_number(s["unmet"][ix].sum()),
            signed_take_gap_mm=_number(s["take_gap"][ix].sum()),
            signed_runoff_gap_mm=_number(s["runoff_gap"][ix].sum()),
            signed_drain_gap_mm=_number(s["drain_gap"][ix].sum()),
        )
    return result
