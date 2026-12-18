"""Hydrology diagnostics for the paired decoders under prescribed exchanges."""

import jax
import numpy as np

from jax_orchidee.sechiba import hydrol as hy

from .memory_swap import weights

CHANNELS = ("alpha", *(f"F{i}" for i in range(1, 11)), "D", "b")


def _number(value):
    """Keep failed or unavailable numerical statistics serializable in strict JSON."""
    return float(value) if np.isfinite(value) else None


def _errors(error):
    if not error.size:
        return dict(count=0, mae=None, rmse=None, bias=None, max_abs=None)
    return dict(
        count=int(error.size),
        mae=_number(np.abs(error).mean()),
        rmse=_number(np.sqrt(np.mean(error**2))),
        bias=_number(error.mean()),
        max_abs=_number(np.abs(error).max()),
    )


def _cumulative(error, names, continuous):
    """Sum included steps; measure the cumulative peak within each actual trajectory."""
    running = (
        error.reshape(-1, error.shape[-1]).cumsum(axis=0)
        if continuous
        else error.cumsum(axis=1).reshape(-1, error.shape[-1])
    )
    total = error.sum(axis=(0, 1))
    peak = np.abs(running).max(axis=0)
    return {
        name: dict(signed_sum_mm=_number(t), peak_abs_cumulative_mm=_number(p))
        for name, t, p in zip(names, total, peak, strict=True)
    }


def _wilting(f, mc):
    """Use the layer integral and texture-2 threshold of causal_water.support.

    HYDROL integrates neighboring nodal values into layer water contents
    (hydrol.f90, hydrol_soil 6473-6521). The diagnostic is in mm, including
    layer 1, whose root factor is separately forced to zero in support().
    """
    dz = f["dz"][0, 0]
    reference = f["final_mc"]
    with jax.enable_x64():
        wilt = np.asarray(hy.hydrol_layer_moisture_content(np.full(dz.shape, hy.USDA_MCW[1]), dz))[0]
        ref = np.asarray(hy.hydrol_layer_moisture_content(reference.reshape(-1, len(dz)), dz)) - wilt
        actual = np.asarray(hy.hydrol_layer_moisture_content(mc.reshape(-1, len(dz)), dz)) - wilt
    return {
        str(i + 1): dict(
            teacher_margin_min_mm=_number(r.min()),
            teacher_nearest_wilt_mm=_number(np.abs(r).min()),
            predicted_margin_min_mm=_number(a.min()),
            predicted_nearest_wilt_mm=_number(np.abs(a).min()),
            margin_mae_mm=_number(np.abs(a - r).mean()),
            margin_bias_mm=_number((a - r).mean()),
            threshold_mismatches=int(((r > 0) != (a > 0)).sum()),
        )
        for i, (r, a) in enumerate(zip(ref.T, actual.T, strict=True))
    }


def summarize(f, target, predicted, out, *, continuous):
    """Evaluate aligned [days, 48, ...] ledger predictions in physical units.

    Proposal bias is predicted minus encoded teacher, in mm/step for F1..F10
    and D and dimensionless for alpha and b. Face totals sum all included
    steps. With daily resets, cumulative peaks restart at each dawn and root
    runs count consecutive listed days with independent initial states.
    Root-day statistics compare positive support at each day end. The first
    root day is one-based within the supplied window.
    """
    mc_error = out.soil.mc - f["final_mc"]
    end_h = out.soil.us.sum(axis=-1)
    dawn_h = f["inlet_us"][:, 0].sum(axis=-1)
    if continuous:
        dawn_h[1:] = end_h[:-1, -1]
    h = np.column_stack((dawn_h, end_h[:, :-1]))
    ref_supply = f["humrel"] > 1e-8
    supply = h > 1e-8
    light = f["swdown"] > 1e-8
    gate = supply != ref_supply

    support_error = np.any((out.soil.roots > 0) != (f["roots"] > 0), axis=-1)
    root_days = support_error[:, -1]
    root_indices = np.flatnonzero(root_days)
    edges = np.flatnonzero(np.diff(np.r_[False, root_days, False]))
    longest = int((edges[1::2] - edges[::2]).max()) if edges.size else 0

    error = predicted - target.proposal
    channels = {
        name: _errors(error[..., i][mask] if mask is not None else error[..., i])
        for i, (name, mask) in enumerate(zip(CHANNELS, (target.alpha_mask, *([None] * 11), target.b_mask), strict=True))
    }
    faces = error[..., 1:11]
    # Net error from internal exchanges alone, with no external face contribution.
    layer_net = -np.diff(np.pad(faces, ((0, 0), (0, 0), (1, 1))), axis=-1)

    return dict(
        continuous=bool(continuous),
        cumulative_scope="continuous_window" if continuous else "daily_reset",
        mc_rmse=_number(np.sqrt(np.mean(mc_error**2))),
        mc_max=_number(np.abs(mc_error).max()),
        h_mae=_number(np.abs(h - f["humrel"]).mean()),
        gate_steps=int(gate.sum()),
        light_gate_steps=int((gate & light).sum()),
        missed_light_supply_steps=int((ref_supply & ~supply & light).sum()),
        false_light_supply_steps=int((~ref_supply & supply & light).sum()),
        root_steps=int(support_error.sum()),
        root_days=int(root_days.sum()),
        first_root_day=int(root_indices[0] + 1) if root_indices.size else None,
        longest_root_run_days=longest,
        under_errors=int((out.under != f["under"]).sum()),
        infeasible_steps=int((~out.feasible).sum()),
        max_balance_mm=_number(np.abs(out.balance).max()),
        limit_mae=_number(np.abs(out.limit - f["limit_out"]).mean()),
        end_storage_gap_mm=_number(mc_error[-1, -1] @ weights(f["dz"][0, 0])),
        signed_take_gap_mm=_number((out.sink - f["sink"]).sum()),
        signed_runoff_gap_mm=_number((out.runoff - f["runoff"]).sum()),
        signed_drain_gap_mm=_number((out.drain - f["drain"]).sum()),
        channels=channels,
        face_bias=_cumulative(faces, CHANNELS[1:11], continuous),
        net_face_bias=_cumulative(layer_net, tuple(str(i) for i in range(1, 12)), continuous),
        wilting=_wilting(f, out.soil.mc),
    )
