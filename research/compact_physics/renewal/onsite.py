"""Complete only the missing same-platform 730-day native controls.

The pinned window checkout owns all physics, drivers, observations and the
dual-arm restart. This small entry adds two control *identities* in an
isolated process. It never fills a year from a different experiment.
"""

import os
import platform
import re
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from research.compact_physics.renewal import confirm, records, schedule, windows
from research.compact_physics.supply import quota
from research.compact_physics.winter import forcing
from research.monthly_coarse_graining.delivery_capture import sha, verify

REV = "bd1f84f5380591daf47703168c04f5eeff86bf42"
LABEL = "onsite-01"
BEFORE = 149436  # all four finished allocations + full remaining cap of 17788649
SAMPLE = "a5f673532c434a5370b30a2778a761a53f60c939e8830c55031391c11b99b9d3"
WITNESS = "0bb00a91d5ed6b073bfb42e79783e2c229a86042238fbae22e1c677cba6169af"
ORIGINS = {
    "warm": ("141.0-075.0", "44387ac577656c1e19956948cbfd58795eb722a8f3487f62b71e31e738ee5dba"),
    "natural": ("249.0-113.0", "5fd8a99a3cf6d478cb1de4908438f5f9bb2bbd916017f9a4f7163211a1765ad6"),
}


def ticket(bundle):
    verify(re.fullmatch("[0-9a-f]{64}", bundle) and BEFORE + 2 * confirm.LIMIT <= schedule.BUDGET, "whole cost")
    verify(not set(windows.SOURCES).intersection(ORIGINS), "already in native windows")
    for name, (site, _) in ORIGINS.items():
        verify(
            confirm.request(name) == (name, False, 2) and forcing.POINTS[name] == site and name not in confirm.PILOTS,
            "control",
        )
    return dict(
        label=LABEL,
        numerical=REV,
        registry=bundle,
        preflight=SAMPLE,
        cold_pair=WITNESS,
        before=BEFORE,
        maximum=2 * confirm.LIMIT,
        inputs={k: list(v) for k, v in ORIGINS.items()},
        release=False,
    )


def proof_of_entry():
    """Reopen a real cold run with the exact driver, output and restart route."""
    root = confirm.BASE
    pilot = root / "window-test-01"
    verify(confirm.preflight(pilot, REV) == records.data(root / "proof-window-01.json", SAMPLE), "pilot mismatch")
    prior = root / "window-01"
    trial, pin = confirm.check(prior / "snow319", REV, "snow319")
    verify(
        pin == WITNESS
        and trial["job"] == "17788649"
        and trial["ctrl_exact"]
        and trial["restart"]["clock"] == 17520
        and ("reread snow319 " + pin) in (prior / "snow319.log").read_text(encoding="utf8").splitlines(),
        "cold proof",
    )
    return pilot


def binding(m):
    return sha(records.encode({k: m[k] for k in ("input", "january", "compact_trial")}))


def prepare(folder, spec):
    import jax

    import jax_orchidee

    verify(jax.config.x64_enabled and jax.default_backend() == "cpu", "precision")
    print(sys.executable, jax_orchidee.__file__, jax.__version__, flush=True)
    verify(Path(jax_orchidee.__file__).resolve().parent.parent == Path.cwd(), "import")
    spec["capacity"] = quota.capture(folder, 1200, paired=True)
    spec["checks"] = {}
    for key in ORIGINS:
        row = dict(input={})
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            with forcing.bind(key, Path(tmp), row["input"], years=2) as (initial, days, _):
                verify(len(days.end_clock) == 730 and int(days.end_clock[-1]) == 35040, "clock")
                row["january"] = initial["january"]
                confirm.anchor(key, row)
                verify(not row["input"]["intervention"] and row["compact_trial"] == ORIGINS[key][1], "different driver")
                spec["checks"][key] = binding(row)
                print("verified inputs", key, spec["checks"][key], flush=True)
    pin = records.write(folder / "proof.json", records.encode(spec))
    records.write(folder / "receipt", (pin + "\n").encode())
    print("sealed control inputs", pin, flush=True)


def entry(action, bundle, token):
    spec = ticket(bundle)
    root = confirm.BASE
    job = os.getenv("SLURM_JOB_ID")
    verify(
        Path.cwd() == Path(confirm.__file__).resolve().parents[3]
        and root.resolve(strict=True) == root
        and len(os.sched_getaffinity(0)) == 1,
        "execution",
    )
    hand = root / "onsite-input-01"
    pilot = proof_of_entry()
    with patch.dict(windows.SOURCES, ORIGINS):
        if action == "verify":
            verify(not job and token == "free" and re.fullmatch("ibtest0[1-4]", platform.node().split(".")[0]), "test")
            verify(hand.resolve() == hand and not hand.is_symlink(), "path")
            hand.mkdir()
            prepare(hand, spec)
            return
        verify(
            action in ("run", "read")
            and job
            and job.isdigit()
            and os.environ["SLURM_JOB_PARTITION"] == "cnall"
            and os.environ["SLURM_NTASKS"] == "2"
            and os.environ["SLURM_PROCID"] in ("0", "1"),
            "job",
        )
        code = records.data(hand / "proof.json", token)
        check = code.pop("checks")
        code.pop("capacity")
        verify(spec == code and set(check) == set(ORIGINS), "ticket")
        key = tuple(ORIGINS)[int(os.environ["SLURM_PROCID"])]
        out = root / LABEL / key
        verify(out.resolve() == out and not out.is_symlink(), "destination")
        if action == "run":
            confirm.run_case(out, REV, key, pilot, BEFORE)
        else:
            m, pin = confirm.check(out, REV, key)
            verify(
                m["job"] == job and binding(m) == check[key] and m["charged_or_reserved_before"] == BEFORE,
                "wrong source",
            )
            print("control complete", key, pin, token, flush=True)


if __name__ == "__main__":
    entry(*sys.argv[1:])
