"""Summarize the held-input 141 observations from sealed traces, without any model execution."""

import argparse
import json
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining.delivery_capture import verify

from . import feedback, panel, pilot_evidence, portable, resume, study_checks, surface_probe

WIN = "84501f1bbf49823d91d970df960701865443c9b0437b50bf6f1534154b1632c5"
SURFACE = "78ccc0b36fc009add0e70f316be8e1f48ede77810949e8d1afbd5e63f13d31b6"
CHECK = "91fc61665a0b99f0f6e0442393f1e4ac0e02c74feb7ab716be21d3f35da4be86"
STUDY = "85640271ec9ef87f616e50ac39f86da85f46f4c03c29332da8ca93558535f921"
POINTS = (1032, 1034, 2999, 3529, 20569)


def product(folder, pin):
    (a,) = folder.glob("attempt-*/complete.json")
    info = json.loads(portable.decode(a.parent / "run.json", pin))
    found = resume.unchanged(folder, info["identity"])
    verify(found and found[1] == pin and not info["training_ready"] and not info["production"], "changed evidence")
    return a.parent / "result", info


def compact(values):
    a = np.asarray(values)
    return a.item() if not a.ndim else a.tolist()


def peak(a):
    return float(np.max(abs(a)))


def extra_controls(home, source, case, steps, surface, linux, windows):
    """Keep hidden carry discrepancies separate from the single-step observer and the nine published diagnostics."""
    import jax

    days, _ = case.met()
    col = case.start["column"]
    template = dict(
        plant=col.plant,
        inundation=col.inundation,
        fast=col.fast,
        liq=col.fast.soil.soil.mc,
        air=jax.tree.map(lambda v: v[0, 0], days.air),
    )
    entries = surface_probe.rebuild(template, pkg.read_npz(home / "entries.npz", source["entry_pin"]))
    paths = {}
    for i, (path, _) in enumerate(jax.tree_util.tree_flatten_with_path(entries)[0]):
        paths[f"v{i}"] = ".".join(p.key if isinstance(p, jax.tree_util.DictKey) else p.name for p in path)
    incoming = source["trace"]["checks"]["1032"]["next_entry"]
    verify(
        len(paths) == incoming["fields"] and sum(v[0].size for v in jax.tree.leaves(entries)) == incoming["values"],
        "entry layout",
    )
    carry = {paths[k]: v for k, v in incoming["changed"].items()}
    names = source["trace"]["rows"]

    def response(base, swap):
        i, j = map(names.index, (base, swap))
        return {
            n: compact(steps[n][i] - steps[n][j])
            for n in ("temp_sol", "stempdiag", "transpir", "gsmean", "gpp", "humrel", "qsurf", "soilcap", "soilflx")
        }

    return dict(
        next_entry=dict(summary=incoming, fields=carry),
        surface_closure={key: peak(surface["ledger." + key]) for key in ("soil", "canopy", "evaporation", "energy")},
        observed_daily_peak=np.abs(linux["obs"] - windows["obs"]).max(axis=0).tolist(),
        observed_two_year_sum_difference={
            k: float(linux[k].sum() - windows[k].sum()) for k in ("gpp", "transpir", "wet", "bare")
        },
        propagated={str(k): response(f"step_{k}", f"swap_{k}") for k in (1033, 1034, 1035)},
        isolated={
            n.removeprefix("through_"): response("through_step", n)
            for n in names
            if n.startswith("through_") and n not in ("through_step", "through_swap")
        },
    )


def summarize(parent, *, details=False):
    prior = parent / "20261228-compact-grace"
    diag = parent / "20261228-compact-panel/diagnostics"
    pair = diag / "paired-01"
    check, inspection = product(pair / "checks", CHECK)
    prior_study = json.loads(portable.decode(pair / "study.json", STUDY))
    verify(
        prior_study["inspection"] == CHECK and not prior_study["release"] and inspection["integrated_steps"] == 0,
        "study",
    )
    trio = json.loads((check / "trio.json").read_bytes())
    verify({k: v["report"] for k, v in trio["sites"].items()} == study_checks.REPORTS, "trio")
    air, source = product(pair / "surface", SURFACE)
    f = source["diagnostic"]
    verify(f["trace"] == surface_probe.TRACE and f["steps"] == 70, "wrong steps")
    y = pkg.read_npz(air / "surface.npz", f["pin"])
    names = f["names"]
    a = diag / "feedback-01"
    r = json.loads(portable.decode(a / "run.json", surface_probe.TRACE))
    b = diag / "windows-01"
    w = json.loads(portable.decode(b / "run.json", WIN))
    verify(
        w["source"] == surface_probe.TRACE
        and w["script"] == r["script"] == surface_probe.SCRIPT
        and w["precision64"]
        and w["integrated_steps"] == 0
        and r["clocks"] == list(feedback.CLOCKS),
        "different inlet experiment",
    )
    z = pkg.read_npz(a / "leaf.npz", r["leaf_pin"])
    u = pkg.read_npz(b / "leaf.npz", w["leaf_pin"])
    steps = pkg.read_npz(a / "steps.npz", r["detail_pin"])
    linux = pilot_evidence.read(prior / "rebind-01/readback.tar")[2]
    case, windows = feedback.read_control((prior / "rebind-01/payload").resolve())
    comp = json.loads(portable.decode(prior / "review-01/comparison.json", panel.COMPARISON))
    verify(
        not comp["original_ready"] and not comp["release"] and comp["cross_platform"]["beyond"] == 2, "original refusal"
    )
    verify([e["clock"] for e in comp["events"] if e["field"] == "gsmean"] == list(POINTS), "event inventory")
    verify(len(r["variants"]) == 112 and control.delta(z, u) == w["measured"], "inconsistent common state")
    merged = control.summary({k: v["recorded"] for k, v in r["anchors"].items() if k in ("day1", "1961")})
    step = control.summary({k: v["instrumentation"] for k, v in r["trace"]["checks"].items()})
    repeated = control.summary({k: v["repeat"] for k, v in r["trace"]["checks"].items()})
    air_zero = control.summary({k: v["observer"] for k, v in f["checks"].items()})
    air_source = control.summary({k: v["source"] for k, v in f["checks"].items() if "source" in v})
    verify(
        not any(item["bits_different"] for item in (merged, step, repeated, air_zero, air_source)), "invalid controls"
    )
    row = dict(
        original_ready=False,
        training_ready=False,
        release=False,
        anchors=merged,
        observer=step,
        repeated=repeated,
        air=air_zero,
        air_source=air_source,
        archive_step=control.summary({k: v["archive"] for k, v in r["trace"]["checks"].items()}),
        platforms={
            name: peak(z["safe." + name] - u["safe." + name])
            for name in ("gsmean", "gpp", "vbeta3", "rstruct", "rveget")
        },
        switches={},
        gsmean={},
        thermal={},
        trace=surface_probe.TRACE,
        common_windows=WIN,
        surface=SURFACE,
        comparison=panel.COMPARISON,
        study=STUDY,
    )
    for name in ("upper", "lower", "fallback", "layers", "limit", "rstruct_floor"):
        q = z[name].reshape(14, 8, -1)
        row["switches"][name] = dict(
            same_inlet=int(np.count_nonzero(z[name] != u[name])), swaps=int(np.count_nonzero(q != q[:, :1]))
        )
    for name in ("diagnostic.floor", "diagnostic.stable", "active"):
        q = y[name].reshape(14, 5)
        row["switches"][name] = dict(swaps=int(np.count_nonzero(q != q[:, :1])))
    for label, leaves, t in (("linux", z, r["exchange"]), ("windows", u, w)):
        row[label] = dict(
            observer_max=max(v["hook"]["max_abs"] for v in t["checks"].values()),
            observer_gsmean=peak(leaves["gas.gsmean"] - leaves["original.gsmean"]),
            original_safe_max=max(v["safe"]["max_abs"] for v in t["checks"].values()),
        )

    def original(k, key):
        return feedback.item(linux, k, key) - feedback.item(windows, k, key)

    for k in feedback.CLOCKS:
        key = f"k{k}"
        variants = r["variants"]
        i = variants.index(key)
        verify(
            z["safe.gsmean"][i] == feedback.item(linux, k, "gsmean")
            and u["safe.gsmean"][variants.index(key + "_combined")] == feedback.item(windows, k, "gsmean"),
            "archived conductance not reproduced",
        )
        if k in POINTS:
            data = dict(
                archive=original(k, "gsmean"),
                qsurf=original(k, "qsurf"),
                humrel=original(k, "humrel"),
                raw=z["raw"][i],
                upper=z["upper"][i],
                fvpd=z["fvpd"][i],
                scaled=abs(original(k, "gsmean")) / (1e-8 + 1e-10 * abs(feedback.item(windows, k, "gsmean"))),
            )
            data["response"] = {
                n: z["safe.gsmean"][i] - z["safe.gsmean"][variants.index(key + "_" + n)]
                for n in (*feedback.SWAPS, "combined")
            }
            base, swap = (r["trace"]["rows"].index(key + suffix) for suffix in ("", "_qsurf"))
            data["qsurf_path"] = {
                n: steps[n][base] - steps[n][swap]
                for n in ("gas.vbeta3", "gas.rstruct", "gpp", "transpir", "bare", "temp_sol", "humrel")
            }
            row["gsmean"][str(k)] = data
        first = names.index(key + "_same")
        verify(
            y["t_in"][first] == feedback.item(linux, k - 1, "temp_sol")
            and y["qsurf_in"][first] == feedback.item(linux, k, "qsurf"),
            "clock alignment",
        )
        d = dict(zri=y["diagnostic.zri"][first], inlet_T=original(k - 1, "temp_sol"), inlet_q=original(k, "qsurf"))
        d["archive"] = {n: compact(original(k, n)) for n in ("temp_sol", "stempdiag", "gpp", "transpir", "wet", "bare")}
        for mode in surface_probe.NAMES[1:]:
            j = names.index(key + "_" + mode)
            d[mode] = {
                n: compact(y[n][first] - y[n][j])
                for n in (
                    "aero.q_cdrag",
                    "gas.vbeta3",
                    "energy.fluxlat",
                    "energy.fluxsens",
                    "temp_sol",
                    "stempdiag",
                    "soilflx",
                    "soilcap",
                    "gpp",
                    "transpir",
                    "bare",
                    "wet",
                    "qsurf",
                )
            }
        row["thermal"][str(k)] = d
    left, right = [r["trace"]["rows"].index("through_" + n) for n in ("step", "swap")]
    row["propagated_1032_qsurf"] = {
        k: compact(steps[k][left] - steps[k][right]) for k in ("temp_sol", "stempdiag", "transpir")
    }
    if details:
        row["detail"] = extra_controls(a, r, case, steps, y, linux, windows)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path, help="outputs/research/compact-physics")
    p.add_argument("--details", action="store_true", help="Include hidden-carry, propagated and ledger controls.")
    args = p.parse_args()
    print(resume.dump(summarize(args.parent, details=args.details)).decode(), end="")
