"""Check the two intervention tables and derive control-relative daily and monthly errors."""

import argparse
import csv
import json
import sys
from pathlib import Path

from .delivery_capture import sha, verify
from .memory_inputs import HISTORY
from .memory_swap import STEPS, plan
from .paired_cost import pin
from .rain_timing import only_second


def key(r):
    return r["mode"], int(r["recipient"]), int(r["donor"]), int(r["march"]), float(r["shift_mm"])


def series(path):
    import numpy as np

    with (path / "days.csv").open(encoding="utf8") as stream:
        groups = {}
        for row in csv.DictReader(stream):
            groups.setdefault(key(row), []).append(row)
    with (path / "summary.csv").open(encoding="utf8") as stream:
        summary = {key(r): r for r in csv.DictReader(stream)}
    verify(groups.keys() == summary.keys(), "missing summary")
    for k, rows in groups.items():
        verify([int(r["day"]) for r in rows] == list(range(60, 91)), k)
        q = {
            name: np.array([float(r[name]) for r in rows])
            for name in ("GPP", "NPP", "AGB", "BGB", "water", "resp_maint", "resp_growth", "residual", "root_mask")
        }
        np.testing.assert_allclose(q["GPP"] - q["NPP"] - q["resp_maint"] - q["resp_growth"], 0, atol=1e-9)
        np.testing.assert_allclose(q["residual"], 0, atol=1e-9)
        for name in ("GPP", "NPP"):
            np.testing.assert_allclose(q[name].sum(), float(summary[k][name.lower()]), rtol=0, atol=1e-10)
        for r in rows:
            verify(int(r["root_mask"]).bit_count() == int(r["layers"]), k)
        q["digest"] = [r["state_sha256"] for r in rows]
        groups[k] = q
    return groups, summary


def compare(q, ref):
    import numpy as np

    first = np.flatnonzero(q["root_mask"] == 2)
    z = q["GPP"] == 0
    dz = z != (ref["GPP"] == 0)
    return dict(
        gpp=q["GPP"].sum(),
        npp=q["NPP"].sum(),
        gpp_diff=(q["GPP"] - ref["GPP"]).sum(),
        npp_diff=(q["NPP"] - ref["NPP"]).sum(),
        daily_gpp_abs=abs(q["GPP"] - ref["GPP"]).sum(),
        daily_npp_abs=abs(q["NPP"] - ref["NPP"]).sum(),
        end_agb_diff=q["AGB"][-1] - ref["AGB"][-1],
        end_bgb_diff=q["BGB"][-1] - ref["BGB"][-1],
        zero_days=z.sum(),
        zero_disagree=dz.sum(),
        npp_diff_on_disagree=(q["NPP"] - ref["NPP"])[dz].sum(),
        first_second=60 + first[0] if len(first) else None,
        final_mask=int(q["root_mask"][-1]),
        mask_disagree=(q["root_mask"] != ref["root_mask"]).sum(),
        peak_residual=abs(q["residual"]).max(),
    )


def run(args):
    pin(args.cpu)
    import numpy as np

    from .audit_v6 import write_csv
    from .delivery_feedback import load_pair

    root = args.input
    digests = {}

    def read(name):
        path = root / name
        digests[name] = sha(path.read_bytes())
        return json.loads(path.read_bytes())

    verified = read("verified/run.json")
    budget = read("budget/run.json")
    verify(verified["inputs"] == budget["inputs"] == sha((root / "inputs/run.json").read_bytes()), "boundaries")
    verify(verified["march"] == budget["march"] == sha((args.delivery / "march/days.csv").read_bytes()), "March")
    groups, summary = series(root / "verified")
    extra, _ = series(root / "budget")
    verify(set(groups) == {(*x, 100, 0.0) for x in plan()} and len(extra) == 9 + 2 * len(STEPS), "incomplete plans")
    w = np.array(verified["weights"])
    np.testing.assert_array_equal(w, budget["weights"])
    base = groups["all", 100, 100, 100, 0.0]
    verify(base["digest"] == extra["all", 100, 100, 100, 0.0]["digest"], "baseline")
    water, errors, slopes = [], [], []
    for j in HISTORY:
        f, _, info = load_pair(args.delivery / "control", args.delivery / "recorded", "109", j)
        totals = budget["totals"][str(j)]
        verify(totals["frames"] == info["recorded"]["frames_sha256"], j)
        initial = summary["all", 100, j, 100, 0.0]
        soil = f["liquid"][58, -1] * w
        np.testing.assert_allclose(soil.sum(), float(initial["initial_water"]), atol=1e-7, rtol=0)
        roots = f["roots"]
        only = only_second(roots)
        water.append(
            dict(
                history=j,
                early_transpir=totals["transpiration"],
                total=soil.sum(),
                deep=soil[9:].sum(),
                humrel=initial["initial_h"],
                nodes=" ".join(map(str, np.flatnonzero(roots[58, -1] > 0) + 1)),
                missed_half_hours=(only & (roots[:, :, 1] != 1)).sum(),
                zero_days=int((f["gpp"].sum(1) == 0).sum()),
                lit_mismatch=int(((f["gpp"].sum(1) == 0) != ((f["humrel"] * (f["swdown"] > 0)).max(1) == 0)).sum()),
            )
        )
    for title, data in (("swap", groups), ("budget", extra)):
        for k, q in data.items():
            mode, i, j, march, shift = k
            # The target always uses the donor history and the specified March parameter.
            ref = (groups if march == 100 else extra)["all", 100, j, march, 0.0]
            errors.append(
                dict(experiment=title, mode=mode, recipient=i, donor=j, march=march, shift_mm=shift, **compare(q, ref))
            )
    for h in STEPS:
        plus, minus = (extra["shift", 100, 100, 100, t] for t in (h, -h))
        slopes.append(
            dict(
                step_mm=h,
                **{k: (plus[k].sum() - minus[k].sum()) / (2 * h) for k in ("GPP", "NPP")},
                mask_disagree=(plus["root_mask"] != minus["root_mask"]).sum(),
            )
        )
    for label in ("zero", "fit", "events"):
        read(label + "/run.json")
    panel = np.genfromtxt(root / "events/months.csv", delimiter=",", names=True, dtype=None, encoding="utf8")
    verify(len(panel) == 1518 and len(set(panel["site"])) == 69, "paired sample")
    overview = []
    for flag in (0, 1):
        q = panel[(panel["deep_active"] > 0) == flag]
        overview.append(
            dict(
                eligible=flag,
                months=len(q),
                days=q["days"].sum(),
                sites=len(set(q["site"])),
                deep_use=q["any_deep"].sum(),
                deep_p50=np.median(q["deep_storage"]),
                deep_p90=np.quantile(q["deep_storage"], 0.9),
                zeros=q["zero_days"].sum(),
                zero_months=(q["zero_days"] > 0).sum(),
                right_change=q["right_change"].sum(),
                **{name: q[name].sum() for name in ("both_fp", "both_fn", "stress_fp", "stress_fn")},
            )
        )
    for name in (
        "verified/days",
        "verified/summary",
        "budget/days",
        "budget/summary",
        "zero/annual",
        "zero/runs",
        "events/months",
        "fit/recovery",
    ):
        digests[name + ".csv"] = sha((root / (name + ".csv")).read_bytes())
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("storage", water), ("comparisons", errors), ("slopes", slopes), ("panel", overview)):
        write_csv(args.output / (name + ".csv"), rows)
    (args.output / "run.json").write_text(
        json.dumps(dict(command=sys.argv, source=sha(Path(__file__).read_bytes()), inputs=digests), indent=2),
        encoding="utf8",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for option in ("input", "delivery", "output"):
        cli.add_argument("--" + option, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=4)
    run(cli.parse_args())
