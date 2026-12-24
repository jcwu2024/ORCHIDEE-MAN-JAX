"""Re-read a restored, self-contained D5 pilot and recompute all five physical ledgers."""

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import multisoil_archive as archive
from . import multisoil_common as common
from . import multisoil_control as control
from . import multisoil_input as inputs
from . import multisoil_labels as labels
from . import teacher50_run as blocks
from .delivery_capture import sha, verify

SOURCES = (*control.SOURCES, "multisoil_archive", "multisoil_recover")
DESIGN = "dcd8a09a2fa302ac67428b32df48fe173a6c913cae90911a2d69ac9f68bfb979"


def design(path, site):
    common.scope(site)
    data = path.read_bytes()
    verify(sha(data) == DESIGN, "unreviewed parameter design")
    rows = [r for r in csv.DictReader(data.decode("utf8").splitlines(), delimiter="\t") if r["site"] == site]
    names = [r["arm"] for r in rows]
    verify(len(set(names)) == len(names) == 5 and names[0] == "base", "five arms")
    for r in rows:
        verify(
            r["arjv_mode"] == "fixed_at_base"
            and r["candidate_split"] == "train"
            and tuple(float(r[x + "_mult"]) for x in labels.AXES) == labels.ARMS[r["arm"]],
            "wrong scale",
        )
    return names


def audit_arm(path, record, start, name):
    entries = record["arms"][name]
    column = start["column"]
    obs = []
    worst = {}
    hits = {}
    for end, meta, fields, final, first in labels.read(path, record, start["params"], name):
        checks = blocks.check_block(fields, column, final, first, start["seed"], meta)
        verify(checks == entries[str(end)]["checks"], "changed checks")
        for k, v in checks["closure"].items():
            worst[k] = max(worst.get(k, 0.0), v)
        obs.append(fields["obs"])
        for k, mask in (
            ("no_supply", fields["ledger.water_available"] == 0),
            ("single_root", fields["ledger.active_roots"] == 1),
            ("zero_gpp", fields["obs"][:, 0] == 0),
        ):
            hits[k] = hits.get(k, 0) + int(mask.sum())
        column = final
    series = np.concatenate(obs)
    verify(int(column.clock) == 876000 and series.shape == (18250, 6), "time coverage")
    annual = series.reshape(50, 365, 6)
    return dict(
        scales=labels.ARMS[name],
        closure=worst,
        counts=hits,
        endpoint=annual[:, -1, 2:4].tolist(),
        annual_carbon=annual[:, :, [0, 1, 4, 5]].sum(axis=1).tolist(),
        daily_values=series.size,
        blocks=len(entries),
    )


def run(args, report):
    site = args.site
    approved = design(args.design, site)
    chosen = archive.verify(args.restored, args.pin)
    stages = ("input-01", args.physical, args.labels, args.control)
    verify(set(chosen) == {site + "/" + k for k in stages}, "one complete station required")
    root = args.restored / "sites" / site
    cfg = SimpleNamespace(
        site=site, output=root / "audit", root=args.root, inputs="input-01", physical=args.physical, labels=args.labels
    )
    proof = {}
    control.check(cfg, proof)
    ctl, cp = common.verified(root / args.control, site, "control")
    verify(ctl["passed"] and all(ctl[k] == v for k, v in proof.items()), "repeated control")
    start, days, raw, token = inputs.load(root / "input-01", site, digest=ctl["inputs"], with_raw=True)
    lab, pin = common.verified(root / args.labels, site, "labels", ctl["labels"])
    verify(list(lab["arms"]) == approved and len(days.end_clock) == 18250, "design order")
    report.update(
        restored=args.pin,
        design=DESIGN,
        control=cp,
        inputs=token,
        labels=pin,
        physical=ctl["physical"],
        six_hour_values=sum(v.size for v in raw.values()),
        phases=stages,
        arms={},
    )
    del raw, days
    for name in approved:
        r = report["arms"][name] = audit_arm(root / args.labels, lab, start, name)
        print(site, name, r["endpoint"][-1], flush=True)
    report["passed"] = True


if __name__ == "__main__":
    p = common.parser(__doc__)
    p.add_argument("--restored", type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--design", type=Path, required=True)
    for key in ("physical", "labels", "control"):
        p.add_argument("--" + key, choices=[key + "-02", key + "-03"], default=key + "-02")
    common.job(p.parse_args(), "recover", SOURCES, run)
