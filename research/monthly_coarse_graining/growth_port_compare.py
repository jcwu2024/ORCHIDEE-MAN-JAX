"""Compare complete portable update evidence from two runtimes or restart patterns."""

import argparse
import json
from pathlib import Path

import numpy as np

from .delivery_capture import verify
from .growth_port_format import digest, numeric, read_json, write_json


def evidence(folder):
    from .large_checkpoint import fingerprint

    report = read_json(folder / "status.json")
    finished = report["checkpoint"]
    verify(report["status"] in ("complete", "paused") and 0 < finished == report["completed"], f"uncommitted update: {folder}")
    log = [json.loads(row) for row in (folder / "history.jsonl").read_bytes().splitlines()]
    final = folder / "steps" / f"step-{finished:05d}" / "checkpoint.json"
    checkpoint = read_json(final)
    verify(
        len(log) == finished
        and checkpoint["binding"] == report["binding"]
        and checkpoint["history"] == fingerprint(log)
        and [row["completed"] for row in log] == list(range(1, finished + 1)),
        f"changed history in {folder}",
    )
    return report, log


def compare(left, right, rtol, atol):
    a, x = evidence(left)
    b, y = evidence(right)
    verify(a["job"] == b["job"] and a["model"] == b["model"] and a["origin"] == b["origin"], "different jobs or origins")
    verify(len(x) == len(y), "different number of completed updates")
    maximums = {}

    def equal(label, p, q):
        p, q = np.asarray(p), np.asarray(q)
        verify(p.shape == q.shape and p.dtype == q.dtype, f"changed shape or dtype of {label}")
        verify(np.isfinite(p).all() and np.isfinite(q).all(), f"non-finite {label}")
        if p.dtype.kind in "biu":
            np.testing.assert_array_equal(p, q, err_msg=label)
        elif p.size:
            np.testing.assert_allclose(p, q, rtol=rtol, atol=atol, err_msg=label)
            maximums[label] = max(maximums.get(label, 0.0), float(abs(p - q).max()))

    def read_step(path, n, report, log):
        from .large_checkpoint import fingerprint

        folder = path / "steps" / f"step-{n:05d}"
        stamp = read_json(folder / "checkpoint.json")
        verify(
            stamp["completed"] == n and stamp["binding"] == report["binding"]
            and stamp["history"] == fingerprint(log[:n]), "checkpoint history or binding",
        )
        return folder, stamp

    compared = []
    for i, (p, q) in enumerate(zip(x, y, strict=True), 1):
        for name in ("step", "key", "days"):
            verify(p[name] == q[name], f"different update input at {i}: {name}")
        for name in ("loss", "terms", "grad_norm", "update_norm"):
            equal(name, p[name], q[name])
        equal("trajectory", p["summary"][:4] + p["summary"][7:8], q["summary"][:4] + q["summary"][7:8])
        # Zero and sign counts are discrete even though the objective returns them as floats.
        verify(p["summary"][4:7] + p["summary"][8:] == q["summary"][4:7] + q["summary"][8:], "changed sign counts")
        ap = left / "steps" / f"step-{i:05d}"
        bp = right / "steps" / f"step-{i:05d}"
        verify(ap.exists() == bp.exists(), "different durable checkpoint positions")
        if ap.exists():
            ap, p_stamp = read_step(left, i, a, x)
            bp, q_stamp = read_step(right, i, b, y)
            verify(p_stamp["absolute_step"] == p["step"] == q_stamp["absolute_step"], "checkpoint absolute step")
            labels = ("network", "adam", "gradient") if "gradient" in p_stamp else ("network", "adam")
            verify(("gradient" in p_stamp) == ("gradient" in q_stamp), "different gradient capture")
            for label in labels:
                pz = numeric(ap / (label + ".npz"), p_stamp[label])
                qz = numeric(bp / (label + ".npz"), q_stamp[label])
                verify(pz.keys() == qz.keys(), f"changed {label} array fields")
                for name in pz:
                    equal(label, pz[name], qz[name])
            compared.append(i)
    return dict(
        job=a["job"], model=a["model"], origin=a["origin"], updates=len(x), rows=[p["key"] for p in x],
        checkpoints=compared, atol=atol, rtol=rtol, max_absolute_difference=maximums,
        left=dict(status=digest(left / "status.json"), devices=a["devices"], peak_mib=a["peak_mib"]),
        right=dict(status=digest(right / "status.json"), devices=b["devices"], peak_mib=b["peak_mib"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--atol", type=float, default=1e-10)
    args = parser.parse_args()
    verify(args.atol >= 0 and args.rtol >= 0, "numerical tolerances must be nonnegative")
    result = compare(args.left, args.right, args.rtol, args.atol)
    if args.output is not None:
        verify(not args.output.exists(), "comparison output already exists")
        write_json(args.output, result)
    print(json.dumps(result, indent=2))
