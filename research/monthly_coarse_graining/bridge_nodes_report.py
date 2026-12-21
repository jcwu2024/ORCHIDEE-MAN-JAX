"""B13b independent archive readback and paired supply, node and root-history diagnostics."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import jax
import numpy as np

from . import bridge_budget_report as budget_report
from . import bridge_conductance_report as streaming
from . import bridge_nodes_eval as c
from . import bridge_soil_error as historical
from . import bridge_soil_report as b8
from . import bridge_soil_roll_report as b9
from . import bridge_trace as trace
from .compact_audit import array_sha, read_json, sha
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

require = c.require
e, b = c.e, c.b
KEY = ("mode", "seed", "condition", "site", "arm")
COMMON = ("mode", "seed", "condition", "window")
NODE_FIELDS = (
    "teacher_below",
    "teacher_equal",
    "teacher_above",
    "pred_below",
    "pred_equal",
    "pred_above",
    "class_switch",
    "wet_switch",
    "teacher_near",
    "pred_near",
    "node_prompt_mismatch",
    "node_teacher_prompt",
    "pred_nonpositive",
    "pred_oversaturated",
)
LEVEL_FIELDS = (*b9.LEVEL_FIELDS, *NODE_FIELDS, "physical_mean", "predicted_mean")
CHANGE_FIELDS = (*b9.CHANGE_FIELDS, "same_direction")
LAYER_FIELDS = tuple(dict.fromkeys((*b9.LAYER_FIELDS, *NODE_FIELDS, *CHANGE_FIELDS)))
TABLES = {
    "levels": (
        (*KEY, "window", "variable", "period", "count", *LEVEL_FIELDS),
        (*COMMON, "variable", "period"),
        LEVEL_FIELDS,
        "level_entries",
    ),
    "layers": (
        (*KEY, "window", "variable", "metric", "layer", "count", *LAYER_FIELDS),
        (*COMMON, "variable", "metric", "layer"),
        LAYER_FIELDS,
        "layer_entries",
    ),
    "responses": (
        (*KEY, "window", "variable", "period", "count", *CHANGE_FIELDS),
        (*COMMON, "variable", "period"),
        CHANGE_FIELDS,
        "response_entries",
    ),
}
RESPONSE_FIELDS = ("node", "node_z", "diagnostic", "direct")
CONTRASTS = (("linked", "split"), *((m, r) for m in c.MODES for r in ("paired", "old")))


def checked_packet(folder, receipt, target, teacher_nodes, linked, base_target=None, base_nodes=None):
    path = folder / receipt["file"]
    require(path.stat().st_size == receipt["bytes"], "B13b raw size")
    b8.audit.checked(path, receipt["sha"])
    with np.load(path, allow_pickle=False) as data:
        p = dict(data)
    n = e.DAYS
    shapes = dict(
        h=(n, 48),
        mc=(n, 11),
        roots=(n, 11),
        growth=(3, 3),
        profile=(3, 11, 3),
        profile_zero=(3, 11),
        profile_switch=(3, 11),
        node=(3, 11, 3),
        node_z=(3, 11, 3),
        node_classes=(3, 11, 3, 3),
        node_near=(3, 11, 2),
        node_prompt_mismatch=(3, 11),
        node_teacher_prompt=(3, 11),
        node_bound_counts=(3, 11, 2),
        node_shape_counts=(3, len(c.SHAPE_COUNTS)),
        node_shape_extrema=(3, len(c.SHAPE_EXTREMA)),
        diagnostic=(3, 11, 3),
        diagnostic_zero=(3, 11),
        diagnostic_switch=(3, 11),
        direct=(3, 11, 3),
        direct_zero=(3, 11),
        direct_switch=(3, 11),
        profile_cross=(3, 11, 3),
        cross_direct_zero=(3, 11),
        cross_switch=(3, 11),
        diagnostic_end=(n, 11),
        direct_end=(n, 11),
        entry_mc=(n, 11),
        entry_roots=(n, 11),
        entry_h=(n,),
        memory_end=(n, b.HIDDEN),
        hints=(3, len(c.HINT_COUNTS)),
    )
    if base_target is not None:
        shapes.update({k + "_response": (3, 11, 6) for k in RESPONSE_FIELDS})
    require(set(shapes) == set(p), "B13b raw fields")
    counts = (
        "profile_zero",
        "profile_switch",
        "node_classes",
        "node_near",
        "node_prompt_mismatch",
        "node_teacher_prompt",
        "node_bound_counts",
        "node_shape_counts",
        "diagnostic_zero",
        "diagnostic_switch",
        "direct_zero",
        "direct_switch",
        "cross_direct_zero",
        "cross_switch",
        "hints",
    )
    moments = ("growth", "profile", "node", "node_z", "diagnostic", "direct", "profile_cross")
    for name, shape in shapes.items():
        value = p[name]
        require(value.shape == shape and np.isfinite(value).all(), ("B13b readback", name))
        if name in counts:
            require(value.dtype.kind in "iu" and (value >= 0).all(), "B13b nonnegative counts")
            np.testing.assert_array_equal(value[0] + value[1], value[2])
        else:
            require(value.dtype == np.float64, "B13b raw precision")
        if name in moments or name.endswith("_response"):
            np.testing.assert_allclose(value[0] + value[1], value[2], atol=1e-8, rtol=1e-11)
            require((value[..., 3 if name.endswith("_response") else 1 :] >= 0).all(), "B13b moment signs")
    selected = "diagnostic" if linked else "direct"
    for suffix in ("", "_zero", "_switch"):
        np.testing.assert_array_equal(p["profile" + suffix], p[selected + suffix])
    np.testing.assert_array_equal(p["cross_direct_zero"], p["direct_zero"])
    extrema = p["node_shape_extrema"]
    np.testing.assert_array_equal(
        extrema[2], np.array([extrema[:2, 0].min(), extrema[:2, 1].max(), extrema[:2, 2].max()])
    )
    for name in ("h", "roots", "diagnostic_end", "direct_end"):
        require(p[name].min() >= -e.ATOL and p[name].max() <= 1 + e.ATOL, ("B13b range", name))
    require(p["mc"].min() >= -1e-12 and p["mc"].max() <= b.day.SATURATION + e.ATOL, "B13b carried node range")
    np.testing.assert_allclose(p["roots"].sum(axis=1), 1.0, atol=e.ATOL, rtol=0)
    np.testing.assert_array_equal(p["roots"][:, 0], 0.0)
    teacher_classes = c.node_class(teacher_nodes)
    for w, cut in enumerate(c.WINDOWS.values()):
        count = target.h[cut].size
        actual_end = p["mc"][cut]
        require(
            actual_end.min() >= extrema[w, 0] and actual_end.max() <= extrema[w, 1], "node extrema include endpoints"
        )
        case = p["node_classes"][w]
        actual = np.stack([(teacher_classes[cut] == k).sum(axis=(0, 1)) for k in range(3)], axis=-1)
        np.testing.assert_array_equal(case.sum(axis=-1), actual)
        predicted = case.sum(axis=-2)
        np.testing.assert_array_equal(actual.sum(axis=-1), count)
        np.testing.assert_array_equal(predicted.sum(axis=-1), count)
        near = ((teacher_nodes[cut] > b.day.WILT) & (teacher_nodes[cut] <= b.day.WILT + 1e-8)).sum(axis=(0, 1))
        np.testing.assert_array_equal(p["node_near"][w, :, 0], near)
        require(
            (p["node_near"][w, :, 1] <= predicted[:, 2]).all()
            and (p["node_bound_counts"][w, :, 0] <= predicted[:, 0]).all()
            and (p["node_bound_counts"][w, :, 1] <= predicted[:, 2]).all()
            and (p["node_prompt_mismatch"][w] <= count).all()
            and (p["node_teacher_prompt"][w] <= count).all(),
            "B13b node threshold feasibility",
        )
        shape = dict(zip(c.SHAPE_COUNTS, p["node_shape_counts"][w], strict=True))
        require(
            all(v <= count for v in shape.values())
            and shape["low"] + shape["mixed"] <= count
            and shape["low_nonuniform"] <= shape["low"]
            and shape["incompatible_exact_shape"] == shape["mixed"] + shape["low_nonuniform"],
            "B13b shape denominators",
        )
        require((p["hints"][w] <= np.array([count, count, 11 * count])).all(), "B13b hint counts")
        actual_zero = (target.profile[cut] == 0).sum(axis=(0, 1))
        for prefix in ("diagnostic", "direct", "cross"):
            ref = actual_zero if prefix != "cross" else p["diagnostic_zero"][w]
            simulated = p[prefix + "_zero"][w] if prefix != "cross" else p["direct_zero"][w]
            changed = p[prefix + "_switch"][w]
            require(
                (simulated <= count).all()
                and (changed >= abs(ref - simulated)).all()
                and (changed <= np.minimum(ref + simulated, 2 * count - ref - simulated)).all(),
                "B13b zero-count feasibility",
            )
        if base_target is not None:
            for name, observed in (
                ("node", teacher_nodes[cut] - base_nodes[cut]),
                (
                    "node_z",
                    np.arcsinh((teacher_nodes[cut] - b.day.WILT) / b.day.INTERVAL)
                    - np.arcsinh((base_nodes[cut] - b.day.WILT) / b.day.INTERVAL),
                ),
                ("diagnostic", target.profile[cut] - base_target.profile[cut]),
                ("direct", target.profile[cut] - base_target.profile[cut]),
            ):
                v = p[name + "_response"][w]
                np.testing.assert_allclose(v[:, 0], observed.sum(axis=(0, 1)), atol=1e-8, rtol=1e-11)
                np.testing.assert_allclose(v[:, 3], abs(observed).sum(axis=(0, 1)), atol=1e-8, rtol=1e-11)
                np.testing.assert_allclose(v[:, 2], v[:, 1] - v[:, 0], atol=1e-8, rtol=1e-11)
    return p


def endpoints(mc, dz, saved, batch, daily):
    """Fast bulk diagnostics first; check any boundary disagreement in the daily shape."""
    reconstructed = np.array(jax.device_get(batch(mc, dz)), copy=True)
    invalid = (
        ((reconstructed > 0) != (saved > 0))
        | ((reconstructed == 1) != (saved == 1))
        | (abs(reconstructed - saved) > c.PROFILE_ATOL)
    ).any(axis=1)
    initial_max = float(abs(reconstructed - saved).max())
    for i in np.flatnonzero(invalid):
        values = np.broadcast_to(mc[i], (48, 11)).copy()
        reconstructed[i] = np.asarray(jax.device_get(daily(values, dz)))[-1]
    maximum = float(abs(reconstructed - saved).max())
    require(maximum <= c.PROFILE_ATOL, ("B13b end diagnostic", maximum))
    np.testing.assert_array_equal(reconstructed > 0, saved > 0)
    np.testing.assert_array_equal(reconstructed == 1, saved == 1)
    return dict(elements=saved.size, max_abs=maximum, bulk_max_abs=initial_max, daily_rechecks=int(invalid.sum()))


def controls_for(key, proof, p, initial, target, plant, reset, dz, batch, daily):
    b8.validate_control(proof)
    require(proof["entering_checked"], "B13b entry proof")
    linked = key["mode"] == "linked"
    teacher = e.previous(c.water_state(initial), target)
    output = e.Output(p["h"], None, None, p["mc"], p["roots"])
    expected = teacher if key["condition"] == "day" else e.previous(c.water_state(initial), output)
    for name, v in zip(e.State._fields, expected, strict=True):
        np.testing.assert_array_equal(p["entry_" + name], v)
    annual = plant[:, -1] > 0
    np.testing.assert_array_equal(annual, np.arange(e.DAYS) % 365 == 0)
    entering = np.where(annual[:, None], reset, p["entry_roots"])
    require(not ((p["roots"] > 0) & ~(entering > 0)).any(), "B13b raw root support")
    memory = proof["memory"]
    require(
        memory["zero_initial"]
        and memory["elements"] == e.DAYS * b.HIDDEN
        and memory["transitions"] == e.DAYS - 1
        and array_sha(p["memory_end"]) == memory["end_sha"]
        and array_sha(c.expected_memory(initial, p["memory_end"])) == memory["entry_sha"],
        "B13b memory continuity",
    )
    independent = proof["diagnostic"]
    require(
        independent["elements"] == e.DAYS * 48 * 11
        and independent["max_abs"] <= c.PROFILE_ATOL
        and independent["support_mismatch"] == independent["full_mismatch"] == 0,
        "B13b full node diagnosis",
    )
    full = proof["first_full"]
    require(
        full["elements"] == 7 * 48 * 11 + 3 * 48 + 11 and full["max_abs"] <= c.PROFILE_ATOL, "B13b full first-day proof"
    )
    result = endpoints(p["mc"], dz, p["diagnostic_end"], batch, daily)
    rows = [
        dict(**key, control="first", **proof["first"]),
        dict(**key, control="first_full", **full),
        dict(**key, control="node_diagnostic", **independent),
        dict(**key, control="end_diagnostic", **result),
        dict(**key, control="memory", **memory),
    ]
    rows.extend(dict(**key, control="replay/" + name, **v) for name, v in proof["replay"].items())
    # The consumed end profile is one of the two saved heads. Its last-step
    # moisture and root support must remain consistent with saved supply.
    selected = p["diagnostic_end"] if linked else p["direct_end"]
    stress = np.clip(selected / float(e.PCENT), 0, 1)
    stress[:, 0] = 0.0
    reconstructed_h = (stress * p["roots"]).sum(axis=1)
    delta = float(abs(reconstructed_h - p["h"][:, -1]).max())
    require(delta <= c.PROFILE_ATOL, "B13b end root supply")
    np.testing.assert_array_equal(reconstructed_h > e.GATE, p["h"][:, -1] > e.GATE)
    rows.append(dict(**key, control="end_root_supply", elements=e.DAYS, max_abs=delta))
    return rows


def node_metrics(case, near, prompt, teacher_prompt, bound):
    total = int(case.sum())
    teacher, predicted = case.sum(axis=-1), case.sum(axis=-2)
    wet_switch = case[..., 2, :2].sum() + case[..., :2, 2].sum()
    return dict(
        teacher_below=float(teacher[..., 0].sum() / total),
        teacher_equal=float(teacher[..., 1].sum() / total),
        teacher_above=float(teacher[..., 2].sum() / total),
        pred_below=float(predicted[..., 0].sum() / total),
        pred_equal=float(predicted[..., 1].sum() / total),
        pred_above=float(predicted[..., 2].sum() / total),
        class_switch=float(1 - np.trace(case, axis1=-2, axis2=-1).sum() / total),
        wet_switch=float(wet_switch / total),
        teacher_near=float(near[..., 0].sum() / total),
        pred_near=float(near[..., 1].sum() / total),
        node_prompt_mismatch=float(prompt.sum() / total),
        node_teacher_prompt=float(teacher_prompt.sum() / total),
        pred_nonpositive=float(bound[..., 0].sum() / total),
        pred_oversaturated=float(bound[..., 1].sum() / total),
    )


def level_rows(key, target, p, light, width):
    rows, ordinary_layers = e.level_rows(key, target, p, light)
    layers = [dict(metric="level", **row) for row in ordinary_layers]
    physical_soil, predicted_soil = target.mc @ width, p["mc"] @ width
    for w, (window, cut) in enumerate(c.WINDOWS.items()):
        count = target.h[cut].size
        zero = (target.profile[cut] == 0).sum(axis=(0, 1))
        for name in ("node", "node_z", "diagnostic", "direct", "profile_cross"):
            values = p[name][w]
            stats = {}
            if name == "node":
                stats = node_metrics(
                    p["node_classes"][w],
                    p["node_near"][w],
                    p["node_prompt_mismatch"][w],
                    p["node_teacher_prompt"][w],
                    p["node_bound_counts"][w],
                )
            if name in ("diagnostic", "direct", "profile_cross"):
                actual = zero if name != "profile_cross" else p["diagnostic_zero"][w]
                predicted = p[name + "_zero"][w] if name != "profile_cross" else p["direct_zero"][w]
                switch = p[name + "_switch"][w] if name != "profile_cross" else p["cross_switch"][w]
                stats = dict(
                    target_zero=float(actual.sum() / (count * 11)),
                    predicted_zero=float(predicted.sum() / (count * 11)),
                    zero_switch=float(switch.sum() / (count * 11)),
                )
            rows.append(
                dict(
                    **key,
                    window=window,
                    variable=name,
                    period="all",
                    count=count * 11,
                    **e.moment_row(values.sum(axis=0), count * 11),
                    **stats,
                )
            )
            for k in range(11):
                stats = {}
                if name == "node":
                    stats = node_metrics(
                        p["node_classes"][w, k],
                        p["node_near"][w, k],
                        p["node_prompt_mismatch"][w, k],
                        p["node_teacher_prompt"][w, k],
                        p["node_bound_counts"][w, k],
                    )
                if name in ("diagnostic", "direct", "profile_cross"):
                    stats = dict(
                        target_zero=float(actual[k] / count),
                        predicted_zero=float(predicted[k] / count),
                        zero_switch=float(switch[k] / count),
                    )
                layers.append(
                    dict(
                        **key,
                        window=window,
                        variable=name,
                        metric="level",
                        layer=k + 1,
                        count=count,
                        **e.moment_row(values[k], count),
                        **stats,
                    )
                )
        a, v = physical_soil[cut], predicted_soil[cut]
        rows.append(
            dict(
                **key,
                window=window,
                variable="soil_end",
                period="daily",
                count=len(a),
                physical_mean=float(a.mean()),
                predicted_mean=float(v.mean()),
                **e.metric_row(v - a),
            )
        )
    return rows, layers


def response_rows(key, target, p, base_target, base, width, light):
    rows = e.change_rows(dict(variable="h", **key), target.h, p["h"], base_target.h, base["h"], light)
    for row in rows:
        row["same_direction"] = float(np.sign(row["physical"]) == np.sign(row["predicted"])) if row["count"] else None
    layers = []
    selected = "diagnostic" if key["mode"] == "linked" else "direct"
    for w, (window, cut) in enumerate(c.WINDOWS.items()):
        count = target.h[cut].size
        for name in (*RESPONSE_FIELDS, "profile"):
            values = p[(selected if name == "profile" else name) + "_response"][w]

            def moments(array, n):
                fields = dict(zip(b9.CHANGE_FIELDS, (array / n).tolist(), strict=True))
                fields["same_direction"] = float(np.sign(fields["physical"]) == np.sign(fields["predicted"]))
                return fields

            rows.append(
                dict(
                    **key,
                    window=window,
                    variable=name,
                    period="all",
                    count=count * 11,
                    **moments(values.sum(axis=0), count * 11),
                )
            )
            for k in range(11):
                layers.append(
                    dict(
                        **key,
                        window=window,
                        variable=name,
                        metric="response",
                        layer=k + 1,
                        count=count,
                        **moments(values[k], count),
                    )
                )
        a = target.mc[cut] - base_target.mc[cut]
        v = p["mc"][cut] - base["mc"][cut]
        rows.append(
            dict(
                **key, window=window, variable="mc", period="daily", count=a.size, **budget_report.response_values(a, v)
            )
        )
        rows.append(
            dict(
                **key,
                window=window,
                variable="soil_end",
                period="daily",
                count=len(a),
                **budget_report.response_values(a @ width, v @ width),
            )
        )
        for k in range(11):
            layers.append(
                dict(
                    **key,
                    window=window,
                    variable="mc",
                    metric="response",
                    layer=k + 1,
                    count=len(a),
                    **budget_report.response_values(a[:, k], v[:, k]),
                )
            )
    return rows, layers


def shape_rows(key, p):
    rows = []
    for w, (window, cut) in enumerate(c.WINDOWS.items()):
        count = p["h"][cut].size
        values = dict(zip(c.SHAPE_COUNTS, p["node_shape_counts"][w].tolist(), strict=True))
        extrema = dict(zip(c.SHAPE_EXTREMA, p["node_shape_extrema"][w].tolist(), strict=True))
        hints = dict(zip(c.HINT_COUNTS, p["hints"][w].tolist(), strict=True))
        rates = {k + "_rate": v / count for k, v in values.items()}
        rates.update({k + "_rate": v / (count * 11 if k == "direct_hint_actual" else count) for k, v in hints.items()})
        rows.append(dict(**key, window=window, count=count, **values, **extrema, **hints, **rates))
    return rows


def root_history(key, teacher, pred, reset):
    rows = []
    for window, cut in c.WINDOWS.items():
        a = teacher[cut] > 0
        v = pred[cut] > 0
        for k in range(11):
            count = len(a)
            missing = a[:, k] & ~v[:, k]
            extra = ~a[:, k] & v[:, k]
            row = dict(
                **key,
                window=window,
                layer=k + 1,
                count=count,
                teacher_pos=float(a[:, k].mean()),
                pred_pos=float(v[:, k].mean()),
                early_end=int(missing.sum()),
                late_end=int(extra.sum()),
                early_end_rate=float(missing.mean()),
                late_end_rate=float(extra.mean()),
                mismatch_rate=float((missing | extra).mean()),
                years=0,
                both_observed=0,
                first_early=0,
                first_late=0,
                first_same=0,
                neither=0,
                pred_only=0,
                teacher_only=0,
                first_early_rate=None,
                first_late_rate=None,
                teacher_day=None,
                pred_day=None,
                timing_bias=None,
                timing_mae=None,
            )
            if key["condition"] == "free" and reset[k] > 0:
                # Source years are complete in these registered windows.
                years = len(a) // historical.YEAR
                a_loss = historical.first_losses(a[:, k : k + 1])[:, 0]
                v_loss = historical.first_losses(v[:, k : k + 1])[:, 0]
                both = (a_loss < historical.YEAR) & (v_loss < historical.YEAR)
                earlier, later = v_loss < a_loss, v_loss > a_loss
                row.update(
                    years=years,
                    both_observed=int(both.sum()),
                    first_early=int(earlier.sum()),
                    first_late=int(later.sum()),
                    first_same=int((both & (a_loss == v_loss)).sum()),
                    neither=int(((a_loss == historical.YEAR) & (v_loss == historical.YEAR)).sum()),
                    pred_only=int(((v_loss < historical.YEAR) & (a_loss == historical.YEAR)).sum()),
                    teacher_only=int(((a_loss < historical.YEAR) & (v_loss == historical.YEAR)).sum()),
                    first_early_rate=float(earlier.mean()),
                    first_late_rate=float(later.mean()),
                    teacher_day=float((a_loss[a_loss < historical.YEAR] + 1).mean())
                    if (a_loss < historical.YEAR).any()
                    else None,
                    pred_day=float((v_loss[v_loss < historical.YEAR] + 1).mean())
                    if (v_loss < historical.YEAR).any()
                    else None,
                    timing_bias=float((v_loss[both] - a_loss[both]).mean()) if both.any() else None,
                    timing_mae=float(abs(v_loss[both] - a_loss[both]).mean()) if both.any() else None,
                )
            rows.append(row)
    return rows


def comparisons(primary, expected=58, minimum=30):
    rows = []
    for seed in b.SEEDS:
        for window in c.WINDOWS:
            for condition in c.CONDITIONS:
                for mode, ref in CONTRASTS:
                    if ref == "old" and condition != "free":
                        continue
                    for metric in ("level", "response"):
                        rows.append(
                            b8.pair(primary, mode, seed, condition, ref, condition, window, metric, expected, minimum)
                        )
                for mode in c.MODES:
                    rows.append(
                        b8.pair(
                            primary,
                            mode,
                            seed,
                            condition,
                            "zero_response",
                            "none",
                            window,
                            "response",
                            expected,
                            minimum,
                        )
                    )
                    if condition == "free":
                        for metric in ("level", "response"):
                            rows.append(
                                b8.pair(primary, mode, seed, "free", mode, "day", window, metric, expected, minimum)
                            )
    return rows


def decisions(rows):
    def stable(mode, ref):
        selected = [
            r for r in rows if (r["mode"], r["reference"], r["condition"], r["window"]) == (mode, ref, "free", "late")
        ]
        metrics = ("response",) if ref == "zero_response" else ("level", "response")
        require(
            len(selected) == 2 * len(metrics)
            and {(r["seed"], r["metric"]) for r in selected} == {(s, m) for s in b.SEEDS for m in metrics},
            "B13b registered comparison denominator",
        )
        return all(r["passed"] for r in selected)

    gains = {f"{m}_vs_{r}": stable(m, r) for m, r in CONTRASTS}
    eligible = {mode: gains[mode + "_vs_old"] for mode in c.MODES}
    selected = next((m for m in ("linked", "split") if eligible[m]), None)
    return dict(
        stable=gains,
        better_zero={m: stable(m, "zero_response") for m in c.MODES},
        eligible=eligible,
        selected_for_carbon_feedback=selected,
    )


def read_jobs(root, physical, digest, node_digest):
    from . import bridge_nodes_fit as fit

    jobs, tickets, attempts = {}, {}, []
    for mode in c.MODES:
        for seed in b.SEEDS:
            folder = root / b.BASE / "eval" / mode / str(seed)
            r, receipt = c.sealed(folder)
            meta, fit_digest, _ = fit.verified(root, mode, seed)
            require(
                (r["mode"], r["seed"]) == (mode, seed)
                and not r["pilot"]
                and r["archive"] == meta["archive"] == digest
                and r["nodes"] == meta["nodes"] == node_digest
                and r["dz"] == meta["dz"]
                and r["sites"] == physical["sites"]
                and r["runtime"] == physical["runtime"]
                and r["checkpoint"] == dict(report=fit_digest, **meta["epochs"][-1]["checkpoint"]),
                "B13b evaluation ancestry",
            )
            jobs[mode, seed] = (folder, r, receipt)
            successes = failures = 0
            for site in physical["sites"]:
                source = physical["receipts"][site]
                ticket = read_json(folder / site / "site.json", r["receipts"][site])
                require(
                    ticket["site"] == site
                    and ticket["case"] == source["case"]
                    and ticket["teacher"] == source["report"]
                    and ticket["reference"] == source["reference"]
                    and tuple(ticket["conditions"]) == c.CONDITIONS,
                    "B13b site identity",
                )
                tickets[mode, seed, site] = ticket
                for condition, arms in ticket["conditions"].items():
                    require(tuple(arms) == b.ARMS, "B13b attempt arm roster")
                    for arm, a in arms.items():
                        require(
                            a["status"] in ("ok", "failed") and (a["status"] == "ok" or a.get("reason")),
                            "B13b attempt status",
                        )
                        successes += a["status"] == "ok"
                        failures += a["status"] == "failed"
                        attempts.append(
                            dict(
                                mode=mode,
                                seed=seed,
                                condition=condition,
                                site=site,
                                arm=arm,
                                status=a["status"],
                                reason=a.get("reason"),
                                cpu_s=a.get("cpu_s"),
                                wall_s=a.get("wall_s"),
                            )
                        )
            require((successes, failures) == (r["successes"], r["failures"]), "B13b job count")
    require(len(attempts) == 58 * 5 * len(c.CONDITIONS) * len(c.MODES) * len(b.SEEDS), "B13b planned attempts")
    return jobs, tickets, attempts


def site_rows(site, index, payload, node_maps, jobs, tickets, batch, daily):
    light = e.next_light(payload["swdown"])
    tables = {k: [] for k in TABLES}
    controls, shapes, history = [], [], []
    initial = c.initial_state(payload)
    targets = {arm: e.site_target(payload, i) for i, arm in enumerate(b.ARMS)}
    for (mode, seed), (folder, r, _) in jobs.items():
        dz = np.asarray(r["dz"])
        width = (dz + np.r_[dz[1:], 0.0]) / 2
        require(dz.shape == (11,) and dz[0] == 0 and (width > 0).all(), "B13b grid")
        for condition in c.CONDITIONS:
            base = base_target = base_nodes = None
            for i, arm in enumerate(b.ARMS):
                attempt = tickets[mode, seed, site]["conditions"][condition][arm]
                if attempt["status"] != "ok":
                    continue
                key = dict(mode=mode, seed=seed, condition=condition, site=site, arm=arm)
                target = targets[arm]
                teacher_nodes = np.asarray(node_maps[index, i])
                np.testing.assert_allclose(teacher_nodes[:, -1], target.mc, atol=1e-8, rtol=0)
                p = checked_packet(
                    folder / site, attempt["raw"], target, teacher_nodes, mode == "linked", base_target, base_nodes
                )
                controls.extend(
                    controls_for(
                        key,
                        attempt["checks"],
                        p,
                        initial,
                        target,
                        payload["plant"][i],
                        payload["reset"],
                        dz,
                        batch,
                        daily,
                    )
                )
                level, layers = level_rows(key, target, p, light, width)
                tables["levels"].extend(level)
                tables["layers"].extend(layers)
                shapes.extend(shape_rows(key, p))
                history.extend(root_history(key, target.roots, p["roots"], payload["reset"]))
                if arm == "base":
                    base, base_target, base_nodes = p, target, teacher_nodes
                elif base is not None:
                    response, layer_changes = response_rows(key, target, p, base_target, base, width, light)
                    tables["responses"].extend(response)
                    tables["layers"].extend(layer_changes)
    return tables, controls, shapes, history


def run(args):
    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    require(all(os.getenv(k) == v for k, v in ENV.items()) and sha(b.PLAN) == b.PROTOCOL, "B13b report runtime")
    require(args.output.resolve() == (args.root / b.BASE / "report").resolve(), "B13b report path")
    source_files = tuple(
        dict.fromkeys(
            (
                *c.source_files(),
                "bridge_budget_report",
                "bridge_soil_error",
                "bridge_conductance_report",
                "bridge_nodes_report",
            )
        )
    )
    code = scripts(source_files)
    archive_path = args.root / c.archive.BASE / "archive"
    physical, digest = c.archive.sealed(archive_path)
    node_record, node_digest, records = c.nodes.sealed(args.root)
    require(
        node_record["archive"] == digest
        and node_record["runtime"] == physical["runtime"] == ident
        and node_record["sites"] == physical["sites"]
        and node_record["summary"]["entries"] == 290
        and node_record["summary"]["incompatible"] == 0,
        "B13b report node source",
    )
    soil_maps = c.archive.arrays(archive_path, physical)
    for value in soil_maps.values():
        c.archive.close_mapping(value)
    refs, ref_digest, old_digest = budget_report.references(
        args.root / c.archive.BASE / "roll" / "report", digest, physical["sites"]
    )
    jobs, tickets, attempts = read_jobs(args.root, physical, digest, node_digest)
    complete = b8.complete_sites(attempts)
    common = {s: set.intersection(*(v for k, v in complete.items() if k[1] == s)) for s in b.SEEDS}
    coverage = [
        dict(mode=m, seed=s, condition=k, planned=58, complete=len(v), common=len(common[s]))
        for (m, s, k), v in complete.items()
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    streams = {
        name: streaming.Stream(args.output, raw_name, columns) for name, (columns, _, _, raw_name) in TABLES.items()
    }
    summaries = {
        name: streaming.StationSummary(dimensions, measures) for name, (_, dimensions, measures, _) in TABLES.items()
    }
    node_maps = c.nodes.arrays(args.root, node_record, records)
    stamps = {
        file: file.stat().st_mtime_ns
        for folder in (archive_path, args.root / b.BASE / "capture")
        for file in folder.rglob("*.npy")
    }
    primary, controls, shapes, history = {}, [], [], []
    batch = jax.jit(c.diagnostic.profile)
    daily = jax.jit(c.diagnostic.profile)
    try:
        for i, site in enumerate(physical["sites"]):
            payload = e.read_site(archive_path, physical, i)
            tables, proof, shape_rows_, root_rows = site_rows(site, i, payload, node_maps, jobs, tickets, batch, daily)
            controls.extend(proof)
            shapes.extend(shape_rows_)
            history.extend(root_rows)
            primary.update(b8.station_primary(tables["levels"], tables["responses"], complete))
            for name, rows in tables.items():
                streams[name].add(rows)
                selected = [r for r in rows if site in complete[r["mode"], r["seed"], r["condition"]]]
                summaries[name].add(selected, "complete")
                summaries[name].add([r for r in selected if site in common[r["seed"]]], "common")
            del payload, tables
            if i % 10 == 9 or i == 57:
                print(i + 1, site, round(process_time() - cpu, 2), flush=True)
    finally:
        for value in node_maps.values():
            c.archive.close_mapping(value)
        files = {TABLES[name][3]: stream.close() for name, stream in streams.items()}
    for (_, seed, _, window, site), row in primary.items():
        np.testing.assert_allclose(
            row["zero_response"], refs["paired", seed, "free", window, site]["zero_response"], atol=1e-13, rtol=1e-11
        )
    pairs = comparisons({**refs, **primary})
    gate = decisions(pairs)
    sites = [
        dict(zip(("mode", "seed", "condition", "window", "site"), k, strict=True), **v) for k, v in primary.items()
    ]
    extras = {"shapes": [], "root_history": []}
    shape_measures = tuple(k + "_rate" for k in (*c.SHAPE_COUNTS, *c.HINT_COUNTS))
    root_measures = (
        "teacher_pos",
        "pred_pos",
        "early_end_rate",
        "late_end_rate",
        "mismatch_rate",
        "first_early_rate",
        "first_late_rate",
        "teacher_day",
        "pred_day",
        "timing_bias",
        "timing_mae",
    )
    for scope in ("complete", "common"):

        def accept(row):
            return row["site"] in (
                complete[row["mode"], row["seed"], row["condition"]] if scope == "complete" else common[row["seed"]]
            )

        for name, rows, dimensions, measures, minima, maxima, counts in (
            (
                "shapes",
                shapes,
                COMMON,
                shape_measures,
                ("minimum",),
                ("maximum", "low_spread_max"),
                (*c.SHAPE_COUNTS, *c.HINT_COUNTS),
            ),
            (
                "root_history",
                history,
                (*COMMON, "layer"),
                root_measures,
                (),
                (),
                (
                    "years",
                    "both_observed",
                    "early_end",
                    "late_end",
                    "first_early",
                    "first_late",
                    "first_same",
                    "neither",
                    "pred_only",
                    "teacher_only",
                ),
            ),
        ):
            extras[name].extend(
                dict(scope=scope, **r)
                for r in budget_report.summaries_with_extremes(
                    [row for row in rows if accept(row)], dimensions, measures, minima, maxima, counts
                )
            )
    tables = dict(
        attempts=attempts,
        controls=controls,
        coverage=coverage,
        sites=sites,
        pairs=pairs,
        **extras,
        **{k: v.rows() for k, v in summaries.items()},
    )
    files.update(
        {
            k: b8.audit.save(args.output / ("BRIDGE_NODES_EVAL_" + k.upper() + ".tsv"), rows)
            for k, rows in tables.items()
            if rows
        }
    )
    files.update(
        {
            k: b8.audit.save(args.output / (k + ".tsv"), rows)
            for k, rows in (("shape_entries", shapes), ("root_history_entries", history))
            if rows
        }
    )
    require(
        scripts(source_files) == code
        and sha(archive_path / "run.json") == digest
        and sha(args.root / b.BASE / "archive" / "run.json") == node_digest
        and sha(args.root / c.archive.BASE / "roll" / "report" / "run.json") == ref_digest
        and sha(args.root / c.archive.BASE / "report" / "run.json") == old_digest
        and all(path.stat().st_mtime_ns == stamp for path, stamp in stamps.items())
        and all(sha(folder / "run.json") == receipt for folder, _, receipt in jobs.values()),
        "B13b report source changed",
    )
    memory = proc.memory_info()
    result = dict(
        **ids,
        runtime=ident,
        source=code,
        protocol=b.PROTOCOL,
        archive=digest,
        nodes=node_digest,
        reference=ref_digest,
        old_reference=old_digest,
        files=files,
        gate=gate,
        jobs={
            f"{m}/{s}": dict(
                report=receipt,
                cpu_s=r["cpu_s"],
                wall_s=r["wall_s"],
                peak_mib=r["peak_mib"],
                peak_private_mib=r["peak_private_mib"],
            )
            for (m, s), (_, r, receipt) in jobs.items()
        },
        common={str(s): sorted(v) for s, v in common.items()},
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=memory.peak_wset / 2**20,
        peak_private_mib=memory.peak_pagefile / 2**20,
    )
    write(args.output / "run.json", result)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print(gate, result["cpu_s"], result["peak_private_mib"], flush=True)


if __name__ == "__main__":
    run(cli)
