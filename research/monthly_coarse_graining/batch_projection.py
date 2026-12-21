"""Post-hoc diagnostic for fixed interventions when the baseline parameters are correct.

No re-ranking, parameter search or new forecasts. Split the baseline error by the
sign of daily GPP. Project each part on the same *full* finite candidate response.
"""

import argparse
import csv
import json
from itertools import product
from pathlib import Path
from time import process_time

import numpy as np

from . import batch_recheck as audit

SEEDS = ("43", "71")
FAMILIES = ("m48", "m96", "attention", "timescale")
MODES = ("short", "more", "extended")


def regimes(p, h):
    """A zero is exact. The negative class is separate, even when only one entry is negative."""
    masks = {
        "both_positive": (p > 0) & (h > 0),
        "both_zero": (p == 0) & (h == 0),
        "only_physical": (p > 0) & (h == 0),
        "only_hybrid": (p == 0) & (h > 0),
        "negative": (p < 0) | (h < 0),
    }
    audit.check(np.all(np.sum(list(masks.values()), axis=0) == 1), "incomplete day split")
    return masks


def resolve(truth, baseline, candidate):
    """Inputs cover 1963–65 only. Preserve original calendar denominators even in masked sums."""
    for a in (truth, baseline, candidate):
        audit.check(a.shape == (3, 365, 6) and np.isfinite(a).all(), "three complete years required")
    y = audit.vector(truth)
    scale = np.maximum(0.05 * np.abs(y), 0.25)
    for block in (slice(0, 12), slice(12, 24)):
        scale[:, block] = max(0.05 * audit.rms(y[:, block]), 0.01)
    b = audit.vector(baseline - truth) / scale
    h = audit.vector(candidate - baseline) / scale
    norm2 = float(np.sum(h * h))
    audit.check(norm2 > 0, "zero candidate response")
    dot = float(np.sum(b * h))
    ratio = -dot / norm2
    parts = {}
    days = {}
    for label, mask in regimes(truth[:, :, 0], baseline[:, :, 0]).items():
        days[label + "_days"] = int(mask.sum())
        term = audit.vector(np.where(mask[:, :, None], baseline - truth, 0.0)) / scale
        for flux, block in (("GPP", slice(0, 12)), ("Ra", slice(12, 24))):
            parts[label + "_" + flux] = -float(np.sum(term[:, block] * h[:, block])) / norm2
    for offset, k in ((24, "AGB"), (25, "BGB")):
        parts[k] = -float(np.sum(b[:, offset] * h[:, offset])) / norm2
    np.testing.assert_allclose(sum(parts.values()), ratio, atol=1e-11, rtol=1e-12)
    return dict(
        half_response=norm2 / 2, baseline_term=dot, cost_change=dot + norm2 / 2, projection=ratio, **days, **parts
    )


def collect(root, folder):
    seal = json.loads((folder / "complete.json").read_bytes())
    meta = json.loads(audit.raw(folder / "run.json", seal["run"]))
    work = audit.index(folder, meta, seal, "work", audit.KEY)
    terms = audit.index(folder, meta, seal, "terms", (*audit.SITE, "target", "step"))
    choices = audit.index(folder, meta, seal, "choices", (*audit.SITE, "target"))
    paths = {digest: Path(p).resolve() for p, digest in meta["proof"].items()}
    base = (root / "outputs" / "research" / "monthly_coarse_graining").resolve()
    expected = set(product(FAMILIES, ("expanded",), SEEDS, MODES))
    audit.check(
        len(work) == 60 and expected <= work.keys() and set(meta["development"]) == set(audit.DEV), "changed panel"
    )
    records = []
    for k in sorted(expected):
        digest = work[k]["validation_report"]
        path = paths[digest]
        audit.check(path.is_relative_to(base), "outside evidence root")
        data = json.loads(audit.raw(path / "run.json", digest))["sites"]
        for site in audit.DEV:
            item = data[site]
            file = base / "compact_20261219" / "panel" / "labels" / site / "base.npz"
            teacher = audit.obs(file, item["reference"]["base"]["sha256"], 6)[:3]
            for be in ("strict", "signed"):
                block = item[be]
                key = (*k, be, site)
                ok = block["status"] == "ok"
                audit.check(ok == ((*key, "base") in choices), "missing choice")
                if ok:
                    values = {
                        arm: audit.obs(path / site / be / (arm + ".npz"), block["arms"][arm]["daily"], 6)[:3]
                        for arm in audit.ARMS
                    }
                for arm in audit.ARMS[1:]:
                    stats = {}
                    if ok:
                        stats = resolve(teacher, values["base"], values[arm])
                        term = terms[(*key, "base", arm)]
                        for field, col in (
                            ("baseline_term", "baseline_term"),
                            ("half_response", "shared"),
                            ("cost_change", "own_change"),
                        ):
                            np.testing.assert_allclose(stats[field], float(term[col]), atol=1e-9, rtol=1e-11)
                    records.append(
                        dict(
                            **dict(zip(audit.SITE, key, strict=True)),
                            arm=arm,
                            status=block["status"],
                            choice=choices[(*key, "base")]["own"] if ok else None,
                            **stats,
                            summary_sha256=seal["run"],
                        )
                    )
    return records


def run(args):
    t = process_time()
    rows = collect(args.root, args.summary)
    fields = list(next(r for r in rows if r["status"] == "ok"))
    with args.output.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), sum(r["status"] == "ok" for r in rows), process_time() - t)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "summary", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    run(parser.parse_args())
