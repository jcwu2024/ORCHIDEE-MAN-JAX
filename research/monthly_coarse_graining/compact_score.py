"""Compare independent compact simulations and optional serialized continuation."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .compact_package import read_npz
from .compact_run import OBS
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import scripts


def read(folder):
    raw = (folder / "run.json").read_bytes()
    r = json.loads(raw)
    verify(r["format"] == 1 and tuple(r["obs"]) == OBS, "run layout")
    fields = read_npz(folder / "daily.npz", r["daily"])
    final = read_npz(folder / "final.npz", r["final"])
    n = r["days"]
    verify(n > 0 and fields["obs"].shape == (n, 6), "daily shape")
    verify(all(len(a) == n and np.isfinite(a).all() for a in fields.values()), "nonfinite daily")
    np.testing.assert_array_equal(fields["clock"], r["initial_clock"] + 48 * np.arange(1, n + 1))
    verify(final["column.clock"] == r["last_clock"] == fields["clock"][-1], "end clock")
    return r, sha(raw), fields, final


def resume(whole, first, last):
    w, _, fields, final = whole
    a, receipt, x, _ = first
    b, _, y, end = last
    verify(w["contract"] == a["contract"] == b["contract"] and b["previous"] == receipt, "continuation")
    verify(
        a["offset"] == w["offset"] == 0 and a["days"] == b["offset"] and a["last_clock"] == b["initial_clock"], "split"
    )
    verify(set(x) == set(y) == set(fields) and set(final) == set(end), "fields")
    for k, v in fields.items():
        np.testing.assert_array_equal(np.concatenate([x[k], y[k]]), v, err_msg=k)
    for k, v in final.items():
        np.testing.assert_array_equal(end[k], v, err_msg=k)
    return dict(
        days=w["days"],
        split=a["days"],
        daily_fields=len(fields),
        state_fields=len(final),
        exact=True,
        before=receipt,
        after=last[1],
        full=whole[1],
    )


def metrics(ref, pred):
    verify(ref.shape == pred.shape and ref.ndim == 2 and ref.shape[1] == 6 and len(ref) > 0, "observation shape")
    zeros = ref[:, 0] == 0
    candidate = pred[:, 0] == 0
    fields = {}
    for j, name in enumerate(OBS):
        x, y = ref[:, j], pred[:, j]
        stock = j in (2, 3)
        a, b = (float(x[-1]), float(y[-1])) if stock else (float(x.sum()), float(y.sum()))
        fields[name] = dict(
            physical=a,
            predicted=b,
            statistic="end" if stock else "sum",
            difference=b - a,
            percent=None if a == 0 else (b - a) / a * 100,
            daily_rmse=float(np.sqrt(np.mean((x - y) ** 2))),
            daily_bias=float(np.mean(y - x)),
            max_daily=float(np.max(abs(y - x))),
            worst_day=int(np.argmax(abs(y - x))) + 1,
        )
    return dict(
        days=len(ref),
        metrics=fields,
        physical_zeros=int(zeros.sum()),
        predicted_zeros=int(candidate.sum()),
        missed_zeros=int((zeros & ~candidate).sum()),
        false_zeros=int((~zeros & candidate).sum()),
    )


def compare(physical, candidate):
    x, rx, a, _ = physical
    y, ry, b, _ = candidate
    verify(
        x["contract"]["mode"] == "control" and x["contract"]["parameters"] == y["contract"]["parameters"],
        "physical parameters",
    )
    verify(x["initial_clock"] == y["initial_clock"] and x["offset"] == y["offset"] == 0, "origin")
    verify(
        x["origin"]["initial"] == y["origin"]["initial"] and x["origin"]["forcing"] == y["origin"]["forcing"],
        "initial or weather",
    )
    np.testing.assert_array_equal(a["clock"], b["clock"])
    start = x["origin"]["bundle"]["start"]["year"]

    def part(i, j):
        return metrics(a["obs"][i:j], b["obs"][i:j])

    yearly = {start + i // 365: part(i, i + 365) for i in range(0, len(a["obs"]), 365)}
    result = dict(
        physical=rx,
        candidate=ry,
        annual=yearly,
        total=part(0, None),
        daily_root_mask_disagreements=int(np.any((a["roots"] > 0) != (b["roots"] > 0), axis=1).sum()),
    )
    if len(a["obs"]) > 1095:
        result.update(first_three=part(0, 1095), after_three=part(1095, None))
    return result


def run(args):
    physical = read(args.physical)
    candidate = read(args.candidate)
    result = compare(physical, candidate)
    if args.continuation:
        which = physical if args.resume_control else candidate
        result["continuation"] = resume(which, *(read(x) for x in args.continuation))
    result.update(command=sys.argv, source=scripts(("compact_score", "compact_package", "compact_run")))
    args.output.mkdir(exist_ok=False, parents=True)
    write(args.output / "run.json", result)
    print(result.get("continuation"), result["total"]["metrics"]["GPP"], result["total"]["metrics"]["AGB"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("physical", "candidate", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--continuation", nargs=2, type=Path)
    parser.add_argument("--resume-control", action="store_true")
    run(parser.parse_args())
