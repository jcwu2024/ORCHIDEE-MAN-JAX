"""Diagnose changes within March using the frozen 3-by-3 physical switch experiment."""

import argparse
import csv
import json
import sys
from pathlib import Path

from .delivery_capture import sha, verify


def describe(delta):
    """Report daily and integrated responses without interpreting noise as a sign reversal."""
    import numpy as np

    delta = np.asarray(delta, dtype=float)
    verify(delta.shape == (31,) and np.isfinite(delta).all(), "March series")
    positive = np.maximum(delta, 0).sum()
    negative = np.minimum(delta, 0).sum()
    total = positive + negative
    return dict(
        early=delta[:15].sum(),
        late=delta[15:].sum(),
        positive=positive,
        negative=negative,
        net=total,
        absolute=positive - negative,
        peak_cumulative=delta.cumsum().max(),
        minimum_cumulative=delta.cumsum().min(),
    )


def run(args):
    import numpy as np

    from .audit_v6 import write_csv

    folder = args.delivery / "march"
    meta = json.loads((folder / "run.json").read_bytes())
    paths = [folder / f for f in ("days.csv", "summary.csv", "run.json")]

    def records(path):
        with path.open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))

    table, totals = map(records, paths[:2])
    verify(len(table) == 9 * 31 and len(totals) == 9, "grid")
    data = {}
    scores = []
    days = []
    levels = (90, 100, 110)
    keys = ("GPP", "NPP", "AGB", "BGB")
    for h in levels:
        path = args.delivery / "control" / "109" / str(h) / "daily.jsonl"
        blob = path.read_bytes()
        verify(sha(blob) == meta["checks"][str(h)]["ledger"], "control identity")
        control = [json.loads(v) for v in blob.splitlines()][59:90]
        paths.append(path)
        for m in levels:

            def match(r):
                return int(r["history"]) == h and int(r["march"]) == m

            block = list(filter(match, table))
            (monthly,) = filter(match, totals)
            verify([int(r["day"]) for r in block] == list(range(60, 91)), "daily order")
            verify(all(int(r["clock"]) == 17520 + 48 * int(r["day"]) for r in block), "clock")
            x = np.array([[float(r[k]) for k in keys] for r in block])
            np.testing.assert_allclose(
                np.r_[x[:, :2].sum(0), x[-1, 2:]], [float(monthly[k.lower()]) for k in keys], rtol=0, atol=1e-10
            )
            verify(x[0, 0] == control[0]["GPP"], "inherited canopy")
            if h == m:
                verify([r["state_sha256"] for r in block] == [v["state_sha256"] for v in control], "control states")
                np.testing.assert_array_equal(x, [[r[k] for k in keys] for r in control])
            data[h, m] = x
        for m in (90, 110):
            d = data[h, m] - data[h, 100]
            for j, var in enumerate(keys[:2]):
                scores.append(dict(history=h, march=m, variable=var, **describe(d[:, j])))
            for day, v in enumerate(d, 1):
                days.append(dict(history=h, march=m, day=day, **dict(zip(keys, v, strict=True))))
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "contrasts.csv", scores)
    write_csv(args.output / "daily.csv", days)
    report = dict(
        command=sys.argv,
        python=sys.executable,
        source=sha(Path(__file__).read_bytes()),
        inputs={str(p.relative_to(args.delivery)): sha(p.read_bytes()) for p in paths},
        checkpoint=meta["checkpoint"],
        runtime=meta["identity"],
    )
    (args.output / "run.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--delivery", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    run(cli.parse_args())
