"""Read the bounded native windows without deserializing a state or publishing labels.

Check frozen Compact results against independent full-JAX outlets, including
the source phase and observer controls. The two isolated late years cannot
be counted as continuous coverage. The extra storm is a forcing experiment.
"""

import argparse
import re

import numpy as np

from research.monthly_coarse_graining import bridge_cold_audit as audit
from research.monthly_coarse_graining import multisoil_cache as cache
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining.delivery_capture import verify

from ..winter import compare, paired
from ..winter import records as winter
from . import alignment, confirm, judge, qualification, records, storm_read, windows

# The three references precede the new annual run. Only authenticated training
# trials in probes-01 may supply comparison values, never a model inlet.
PROBES = "0ed4a8c35df9a0a4fa1acff915071bc3aa5a4cedfa725ec7989779050e6aa02b"


def half_hour(data):
    n = len(data["days"])
    z = {
        k: data[k]
        for k in (
            "clock",
            "exit_humrel",
            "exit_qsurf",
            "temperature",
            "pcapa_en",
            "liquid",
            "frozen",
            "us",
            "soilflx",
            "soilcap",
            "surface",
            "snowdz",
            "gpp",
        )
    }
    z.update(moisture=data["step_mc"], roots=data["step_roots"])
    for k in ("growth", "humrel", "qsurf", "shumdiag", "stempdiag"):
        z[k] = data[k].reshape(n * 48, *data[k].shape[2:])
    for k in qualification.native_targets.DAWN:
        z[k] = np.repeat(data[k], 48)
    return z


def outlet_summary(data, mother, side, history):
    clock = data["clock"]
    count = len(data["days"])
    offset = (int(clock[0]) - 1) // 48
    days = history["days"][offset : offset + count]
    np.testing.assert_array_equal(mother["clock"], clock[47::48])
    np.testing.assert_array_equal(mother["obs"], days[:, :6])
    np.testing.assert_array_equal(mother["carbon"], history["carbon"][offset : offset + count])
    target = {k: data[k] for k in cache.TARGETS}
    supervision = audit.fields_match(target, {k: mother[k] for k in cache.TARGETS})
    verify(supervision["fields"] == 15 and supervision["samples"] == 1235 * count, "readout")
    actual = mother["gpp"].reshape(-1)
    ref = data["gpp"]
    masks = dict(
        half_gpp=int((np.sign(actual) != np.sign(ref)).sum()),
        daily_gpp=int((np.sign(days[:, 0]) != np.sign(data["days"][:, 0])).sum()),
        roots=int(((mother["roots"] > 0) != (data["roots"] > 0)).sum()),
        coverage=int(((mother["veget"] > 0) != (data["veget"] > 0)).sum()),
    )
    stepwise = None
    z = half_hour(data)
    if side is not None:
        observed = qualification.half(mother, side)
        observed["clock"] = clock
        stepwise = compare.half_hours(z, observed)
        verify(stepwise["n"] == count * 48, "partial process overlap")
    # The late Compact files have the nominal 54 fields but no extra column tape.
    # Dusk temperature and US are available in addition to the common targets.
    end = {k: compare.compare(z[k][47::48], mother[k], clock[47::48]) for k in ("temperature", "us")}
    additional = dict(
        gpp=compare.compare(ref, actual, clock),
        surface=compare.compare(z["surface"], mother["temp_sol"].reshape(-1), clock),
        **end,
    )
    return dict(
        first=int(clock[0]),
        last=int(clock[-1]),
        n=count,
        days=audit.ten(data["days"], days),
        supervision=supervision,
        signs=masks,
        process=stepwise,
        common=additional,
        stock=dict(
            tiny=int(((mother["carbon"][:, 0] > 0) & (mother["carbon"][:, 0] < 1e-8)).sum()),
            true_zero=int((mother["carbon"][:, 0] == 0).sum()),
            no_area=int((mother["veget"] == 0).sum()),
            last=days[-1, 2:4].tolist(),
        ),
    )


def native_record(parent, code, job, key, arc):
    folder = parent / key
    receipt = (folder / "receipt").read_text().strip()
    m = records.data(folder / "run.json", receipt)
    verify(
        m["arm"] == key
        and m["code"] == code
        and m["job"] == job
        and m["finished"]
        and not m["release"]
        and m["folder"] == (confirm.BASE / parent.name / key).as_posix(),
        "native job",
    )
    verify(
        ("reread " + key + " " + receipt) in (parent / (key + ".log")).read_text(encoding="utf8"),
        "missing process exit read",
    )
    confirm.read_windows(folder, m, key)
    name, late, _ = confirm.request(key)
    site, pin = windows.SOURCES[name]
    winter.checked_deck(arc, m)
    target = dict(judge.receipts("probes-01", PROBES))[site]
    path, cm, actual, _ = target
    verify(
        pin == actual == m["compact_trial"]
        and cm["input"]["role"] == "train"
        and cm["job"] == "17784817"
        and cm["code"] == confirm.OLD
        and cm["status"] == "complete"
        and cm["witness"]["read_ok"]
        and cm["witness"]["unchanged"]
        and not cm["witness"]["vs_panel"]["bits_different"],
        "compact identity",
    )
    qualification.identity(cm["input"], m["input"])
    for i, row in enumerate(m["january"]):
        verify(all(cm["input"]["weather"][i][k] == v for k, v in row.items()), "first forcing")
    h = records.load(path, cm, "history")
    columns = records.load(path, cm, "mother") if not late else None
    x = records.load(path, cm, "side") if not late else None
    if site == qualification.LEAF:
        full = alignment.independent(site)[-1]
    else:
        prior = qualification.sources(arc)
        original, _, _, _ = qualification.paired_source(site, prior)
        full = original
    rec = dict(
        receipt=receipt,
        compact=actual,
        site=site,
        key=key,
        late=late,
        pilot=m["test_only"],
        ctrl_exact=m["ctrl_exact"],
        resumed=m.get("restart"),
        cpu_s=m["cpu_s"],
        wall_s=m["wall_s"],
        rss_kib=m["rss_kib"],
        coverage={},
        release=False,
    )
    for stem in sorted(m["files"]):
        year = int(stem[-4:])
        data = records.load(folder, m, stem)
        n = len(data["days"])
        start = (year - 1961) * 365
        side = None
        if late:
            late_entry = cm["late"][str(year)]
            verify(late_entry["exact"] and late_entry["schema"] and not late_entry["registered"], "late readback")
            prev = records.data(judge.ROOT / "deploy/leaf-01" / str(year - 1) / "year.json", windows.PREVIOUS[year])
            verify(m[str(year)]["watch"]["initial"] == prev["final_state"], "wrong restart origin")
            c = records.load(path, cm, "late-" + str(year))
            mother = {k: v[:n] for k, v in c.items()}
        else:
            take = slice(start, start + n)
            mother = {k: v[take] for k, v in columns.items()}
            side = {k: v[take] for k, v in x.items()}
        z = outlet_summary(data, mother, side, h)
        row = m[str(year)]
        z.update(
            snow_steps=row["snow_steps"],
            closure=row["watch"]["closure"]["closure"],
            observer=row.get("identical"),
            first_digest=row["watch"]["first"],
            final_digest=row["watch"]["end"],
        )
        if start < len(full):
            common = min(n, len(full) - start)
            p, q = full[start : start + common], data["days"][:common]
            z["native_overlap"] = dict(
                n=common, daily=audit.ten(p, q), identity=control.delta(dict(days=p), dict(days=q))
            )
        rec["coverage"][str(year)] = z
    return rec


def compact_summary(rec):
    for year, z in rec["coverage"].items():
        s = z["supervision"]
        fields = s["metrics"]
        sub = z["process"]
        overlap = z.get("native_overlap", {})
        yield dict(
            site=rec["site"],
            year=int(year),
            first=z["first"],
            last=z["last"],
            pilot=rec["pilot"],
            days=z["n"],
            observer=z["observer"],
            native_snow_steps=z["snow_steps"],
            native_overlap=overlap.get("n"),
            native_changed_days=overlap.get("daily", {}).get("over_days"),
            daily_fail=z["days"]["over_days"],
            daily_gpp_zero=z["days"]["zero_mismatch"],
            fields=s["fields"],
            samples=s["samples"],
            supervision_over=s["beyond"],
            target_fields=",".join(k for k, f in fields.items() if f["beyond"]),
            step_over=sub["over"] if sub else None,
            affected_steps=",".join(k for k, f in sub["fields"].items() if f["over"]) if sub else None,
            mask_changes=sum(z["signs"].values()),
            tiny=z["stock"]["tiny"],
            absent=z["stock"]["true_zero"],
            no_area=z["stock"]["no_area"],
            teacher=False,
        )


def completed(base, original, recovery):
    """Never merge years. Each native case must belong to just one Slurm job."""
    verify(original.isdigit() and (not recovery or recovery.isdigit() and original != recovery), "job identity")
    selected = {}
    for label, job in (("window-01", original), ("window-02", recovery)):
        if not job:
            continue
        folder = base / label
        verify(folder.resolve(strict=True) == folder, "window root")
        for key in sum(confirm.WORK, ()):
            if not (folder / key / "receipt").is_file():
                continue
            verify(key not in selected, "repeated native window")
            selected[key] = (folder, job)
    return selected


def evaluate(args):
    verify(
        re.fullmatch("[a-f0-9]{40}", args.code)
        and re.fullmatch("window-test-0[1-3]", args.pilot)
        and re.fullmatch("[a-f0-9]{64}", args.proof),
        "request",
    )
    base = judge.ROOT / "results"
    early = base / args.pilot
    pins = {k: (early / k / "receipt").read_text().strip() for k in confirm.PILOTS}
    info = records.data(early / "proof.json", args.proof)
    verify(
        info == dict(code=args.code, room=early.name, pins=pins, executed=confirm.OLD, release=False, pilots_only=True),
        "proof",
    )
    sample, reader = storm_read.checked(early, "shift089", args.code, None)
    arc = winter.Records(paired.ROOT)
    _, grid = winter.checked_deck(arc, sample)
    compact = storm_read.event(reader("window"), grid.dlh * 1000.0)
    verify(
        compact["boundary"]["layer_in_both"]
        and sample["input"]["repeat_d11"]
        and sample["storm_input"]["last"] == sample["storm_input"]["previous"],
        "untriggered",
    )
    report = dict(
        pilot=info, proof=args.proof, trial=args.job, compact=compact, checks={}, release=False, training=False
    )
    cases = [(early, None, key) for key in ("cold", "previous")]
    verify(not args.recovery or args.job, "missing original")
    if args.job:
        bound = completed(base, args.job, args.recovery)
        report["jobs"] = {key: job for key, (_, job) in bound.items()}
        candidates = sum(confirm.WORK, ())
        absent = [k for k in candidates if k not in bound]
        report["unconfirmed"] = absent
        for key in candidates:
            if key in absent:
                continue
            active, job = bound[key]
            if key == "full-shift089":
                report["both"] = storm_read.december(active, args.code, job, arc, compact_sample=early)
                print(
                    "089",
                    report["both"]["observed_trigger"],
                    report["both"]["strict_observed"],
                    report["both"]["water_ok"],
                    report["both"]["steps"]["over"],
                    report["both"]["daily"]["over"],
                )
            else:
                cases.append((active, job, key))
    rows = []
    for parent, job, key in cases:
        r = native_record(parent, args.code, job, key, arc)
        report["checks"][key] = r
        rows.extend(compact_summary(r))
    for row in rows:
        print(
            row["site"],
            row["year"],
            row["days"],
            row["daily_fail"],
            row["supervision_over"],
            row["step_over"],
            row["affected_steps"],
        )
    report["sources"] = arc.pins
    if args.write:
        verify(re.fullmatch("readout-[0-9]{2}", args.write), "result folder")
        home = judge.ROOT / args.write
        home.mkdir()
        judge.table(home / "windows.tsv", rows)
        print("readout", records.write(home / "report.json", records.encode(report)))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("code")
    cli.add_argument("pilot")
    cli.add_argument("proof")
    cli.add_argument("--job")
    cli.add_argument("--recovery")
    cli.add_argument("--write")
    evaluate(cli.parse_args())
