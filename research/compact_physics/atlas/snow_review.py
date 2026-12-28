"""Review two pinned local snow probes without relabelling the failed run or reusing either restart."""

from types import SimpleNamespace

import numpy as np

from jax_orchidee.driver.source_clock import source_clock_setup_from_config
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import experiment, native_capture
from . import snow_budget as budget
from . import source

PROBE = ("snow_budget-319.0-057.0-01", "47dd6eb25863341ca7132862c184612aaaf5a6f06e2dd26a6ab6029ba743bfbe")


def identity_only(before, after, ids):
    """Require identical prefixes and suffixes. The new ID has already been independently reconstructed."""
    a, b = (key.encode() for key in ids)
    verify(a and b and a != b and before.count(a) == after.count(b) == 1, "ambiguous identity")
    verify(before.split(a) == after.split(b), "difference outside run_id")


def cold(root, folder, row, soil):
    deck = folder / "used_run.def"
    verify(sha(deck.read_bytes()) == row["checks"]["deck_sha256"] == row["paper"]["deck"], "deck")
    setup = source_clock_setup_from_config(
        root / "configs/orchidee_man_250919.yaml", run_def_path=deck, first_step_bundle=SimpleNamespace(year=1961)
    )
    token = row["initial"]["first_half_hour_sha"]
    state = pairs.checkpoint(folder, "step1", token, 1, 0, soil)
    clock = state.source_clock_runtime
    verify(
        setup.restart is None
        and clock.binding == setup.binding
        and int(clock.anchor_local_tstep) == 0
        and int(clock.anchor_source_istp) == 1,
        "independent binding",
    )
    return dict(file=token, step=1, run_id=clock.binding.run_id, state=native_capture.first_packet_digest(state))


def run(args, record):
    db = source.Snapshot(args.root, record)
    site = budget.SITE
    root = args.root / source.OUT
    case = source.checked(root / "provenance/snow-screen.json", budget.PLAN)["inputs"][site]
    name, token = case["reference"]
    first, second = root / name, root / PROBE[0]
    a = store.sealed(first, token)[0]
    b = source.checked(second / "failure.json", PROBE[1])
    verify(
        not (second / "complete.json").exists()
        and b["error"].strip().endswith("ValueError: changed snow experiment")
        and b["reference"] == case["reference"]
        and b["plan"] == budget.PLAN,
        "expected rejection",
    )
    verify(
        a["trace"] == case["trace"]
        and a["diagnostic"]
        and a["site"] == site
        and all(a[k] == record[k] for k in ("physics", "runtime", "snapshot")),
        "wrong run",
    )
    for key in (
        "site",
        "diagnostic",
        "snapshot",
        "physics",
        "runtime",
        "checks",
        "effective",
        "paper",
        "warning",
        "start",
        "stop",
        "audit",
        "count",
    ):
        verify(a[key] == b[key], key)
    verify(
        dict(a["initial"], first_half_hour_sha=b["initial"]["first_half_hour_sha"]) == b["initial"],
        "other initial change",
    )
    digests = a["plain"]["digests"]
    verify(
        len(digests) == 8
        and all(
            not r["delta"]["bits_different"] and r["plain"]["digests"] == r["observed"]["digests"] == digests
            for r in (a, b)
        ),
        "observer",
    )
    homes = (first, second)
    states = [cold(args.root, d, r, int(db.train[site]["njsc"])) for d, r in zip(homes, (a, b), strict=True)]
    verify(states[0]["state"] == states[1]["state"], "state bytes")
    identity_only(*[(d / "step1.pkl").read_bytes() for d in homes], [s["run_id"] for s in states])
    old, extra = [pkg.read_npz(d / "trace.npz", r["trace"]) for d, r in zip(homes, (a, b), strict=True)]
    delta = control.delta(old, {k: extra[k] for k in old})
    verify(delta == b["control"] and not delta["bits_different"], "old outlets")
    balance = budget.ledger(extra)
    np.testing.assert_allclose(balance["before_sublimation"], case["unallocated"], rtol=0, atol=1e-14)
    verify(balance["max_abs"] < 1e-14 and abs(balance["residual"]) < 1e-14, "snow budget")
    record.update(
        diagnostic=True,
        site=site,
        reference=case["reference"],
        plan=budget.PLAN,
        rejected=list(PROBE),
        raw_packet_equal=False,
        usable_for_restart=False,
        cold=states,
        only_difference="declared-input run_id includes used_run.def path",
        blocks=len(digests),
        control=delta,
        balance=balance,
    )
    print(site, balance, flush=True)


if __name__ == "__main__":
    experiment.execute(run)
