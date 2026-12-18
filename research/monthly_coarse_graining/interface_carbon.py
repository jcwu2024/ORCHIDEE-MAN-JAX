"""Propagate the archived 2002 supply ablation through the daily PFT14 carbon kernel."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from .delivery_capture import sha, verify
from .interface_resolution import WIDTHS, full_year
from .paired_cost import pin


def treatments(truth, predictions):
    import numpy as np

    verify(np.all(truth >= 0), "negative reference")
    yield "delivery", 1, truth
    for method in ("exact", "start", "mean", "gated"):
        for steps in (1,) if method == "exact" else WIDTHS:
            gpp = predictions[method, steps]
            verify(gpp.shape == truth.shape and np.all(gpp >= 0), "GPP")
            yield method, steps, gpp
            if method == "mean":
                different = (truth == 0) != (gpp == 0)
                yield "repair_days", steps, np.where(different, truth, gpp)
                yield "only_changed_days", steps, np.where(different, gpp, truth)


def run(args):
    start = time.perf_counter()
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .audit_v6 import write_csv
    from .carbon_pilot import biomass
    from .feedback import feedback_day, load_pair
    from .feedback_audit import trajectory
    from .threshold_capture import SITE

    verify(jax.config.x64_enabled and jax.default_backend() == "cpu", "runtime")
    parent = args.root / "outputs/research/monthly_coarse_graining/threshold_20261218"
    f, meta = full_year(parent)
    ref = f["gpp"].sum(1)
    ledger = [json.loads(line) for line in (parent / "recorded/days.jsonl").read_bytes().splitlines()]
    verify(meta["recorded"]["ledger"] == sha((parent / "recorded/days.jsonl").read_bytes()), "ledger")
    inputs = (args.probe / "daily.csv").read_bytes()
    report = json.loads((args.probe / "run.json").read_bytes())
    (source,) = [x for x in report["cases"] if x["case"] == ["109", 2002, 100]]
    verify(source["inputs"] == meta, "mismatched cases")
    grouped = {}
    for row in csv.DictReader(inputs.decode("utf8").splitlines()):
        if row["year"] != "2002":
            continue
        verify(row["pct"] == "100" and row["site"] == "109", "case")
        values = grouped.setdefault((row["method"], int(row["steps"])), [])
        i = len(values)
        verify(int(row["day"]) == i + 1 and float(row["truth"]) == ref[i], "daily alignment")
        values.append(float(row["gpp"]))
    predicted = {k: np.asarray(v) for k, v in grouped.items()}
    np.testing.assert_allclose(predicted["exact", 1], ref, rtol=0, atol=1e-10)
    _, w, vcmax = load_pair(args.root, args.archive, SITE, window=(SITE, 2002, 2002, 1))
    np.testing.assert_allclose([vcmax, w.params[2], *w.params[:2]], meta["recorded"]["parameters"], atol=1e-11, rtol=0)
    np.testing.assert_allclose(w.forcing[:, 0], ref, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(w.forcing[:, 0] == 0, ref == 0)
    compiled = jax.jit(trajectory, static_argnums=3)
    masses = jax.jit(jax.vmap(biomass))
    records, days = [], []
    for label, width, gpp in treatments(ref, predicted):
        forcing = w.forcing.copy()
        forcing[:, 0] = gpp
        s, budget = jax.device_get(compiled(w.states[0], w.params, forcing, feedback_day))
        verify(np.isfinite(s).all() and (s[:, :12] >= 0).all(), "stocks")
        changes = np.diff(np.r_[w.states[:1, :12], s[:, :12]], axis=0).sum(1)
        residue = changes - budget.npp + budget.dead.sum(1) + budget.turnover.sum(1)
        np.testing.assert_allclose(residue, 0, atol=1e-9, rtol=0)
        np.testing.assert_allclose(gpp, budget.npp + budget.maintenance + budget.growth, atol=1e-10, rtol=0)
        agb, bgb = np.asarray(masses(s)).T
        if label == "delivery":
            base, a0, b0 = budget, agb, bgb
            diffs = {}
            for key, value in (
                ("NPP", base.npp),
                ("AGB", a0),
                ("BGB", b0),
                ("resp_maint", base.maintenance),
                ("resp_growth", base.growth),
            ):
                diffs[key] = float(np.max(abs(value - np.array([r[key] for r in ledger]))))
                verify(diffs[key] < 1e-8, key)
            np.testing.assert_allclose(s, w.states[1:], rtol=0, atol=1e-8)
        npp = budget.npp - base.npp
        key = dict(method=label, steps=width)
        records.append(
            dict(
                **key,
                zero_changes=int(((gpp == 0) != (ref == 0)).sum()),
                gpp_delta=(gpp - ref).sum(),
                gpp_abs=abs(gpp - ref).sum(),
                npp_total=budget.npp.sum(),
                npp_delta=npp.sum(),
                npp_abs=abs(npp).sum(),
                peak_prefix=float(abs(npp.cumsum()).max()),
                maintenance_delta=(budget.maintenance - base.maintenance).sum(),
                growth_delta=(budget.growth - base.growth).sum(),
                agb=agb[-1],
                bgb=bgb[-1],
                agb_delta=agb[-1] - a0[-1],
                bgb_delta=bgb[-1] - b0[-1],
                balance=max(abs(residue)),
            )
        )
        for i in range(len(gpp)):
            days.append(
                dict(
                    **key,
                    day=i + 1,
                    gpp=gpp[i],
                    npp=budget.npp[i],
                    maintenance=budget.maintenance[i],
                    growth=budget.growth[i],
                    agb=agb[i],
                    bgb=bgb[i],
                )
            )
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "carbon.csv", records)
    write_csv(args.output / "daily.csv", days)
    evidence = dict(
        command=sys.argv,
        python=sys.executable,
        cpu=args.cpu,
        jax=jax.__version__,
        numpy=np.__version__,
        code=sha(Path(__file__).read_bytes()),
        probe=sha(inputs),
        probe_code=report["script"],
        baseline_gaps=diffs,
        v6=w.sources,
        ledger=meta["recorded"]["ledger"],
        checkpoint=meta["recorded"]["checkpoint"],
        wall_s=time.perf_counter() - start,
        cpu_s=time.process_time(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (args.output / "run.json").write_text(json.dumps(evidence, indent=2, allow_nan=False), encoding="utf8")
    print("baseline", diffs, "CPU seconds", evidence["cpu_s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "archive", "probe", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=2)
    run(parser.parse_args())
