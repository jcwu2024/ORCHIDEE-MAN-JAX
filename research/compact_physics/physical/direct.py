"""Free single-core, two-year direct API control, never part of the 669 denominator.

The test fixture uses the same authenticated raw 319 input as pilot-03. No
site key or previous model output enters prepare() or simulate(). The
previous pilot is opened only by the post-exit verification process.
"""

import os
import platform
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from jax_orchidee.driver import orchestration as driver
from research.monthly_coarse_graining.delivery_capture import verify

from ..renewal import judge, records
from ..supply import quota, remote
from . import independent, inputs, station

SOURCE = "319.0-057.0"
PILOT = "df0319fd1d2b5c2aee024cb2524e61e17925d4d5"
SEAL = "83965d855490cb392d5c5c235b511e889ea51aaea3309765417e775e340cdb90"


def run(root, code):
    import resource

    start = time.perf_counter()
    cpu = time.process_time()
    root.mkdir()
    trace = dict(
        code=code,
        capacity=quota.capture(root, 960, paired=True),
        runtime=remote.environment(),
        reference="pilot-03",
        release=False,
        source=SOURCE,
    )
    folder = root / "strict"
    folder.mkdir()
    fixture = {}
    assets = inputs.PaperAssets()
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        with assets.open(SOURCE, Path(tmp), fixture, 2) as (_, days, ctx):
            step = driver._paper_1961_step_bundle_from_context(ctx, year=1961, tstep=0)
            raw = driver.build_intersurf_first_step_payload(step, dt_sechiba=ctx.dt_sechiba)
            forcing = dict(
                days.air._asdict(),
                precip_snow=days.precip_snow,
                istp=days.end_clock[:, None] - np.arange(47, -1, -1, dtype=days.end_clock.dtype),
                new_year=days.new_year,
                **{k: np.asarray(getattr(raw, k)) for k in independent.STATIC},
            )
            args = independent.prepare(ctx, forcing)
    source = args[-1]
    verify(
        "site" not in source
        and "key" not in source
        and "role" not in source
        and all(fixture[k] == source[k] for k in ("njsc", "deck", "initial", "parameters", "arjv", "salinity", "tide")),
        "input identity",
    )
    print("ready", source["initial"], source["days_digest"], flush=True)
    trace.update(prepared_s=time.perf_counter() - start)
    # The absence of a mode argument is intentional. This must execute strict.
    log = independent.simulate(folder, *args)
    trace.update(
        elapsed=time.perf_counter() - start,
        cpu_s=time.process_time() - cpu,
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        receipt=(folder / "receipt").read_text().strip(),
        status=log["status"],
    )
    pin = records.write(root / "run.json", records.encode(trace))
    records.write(root / "receipt", (pin + "\n").encode())
    print("standalone", pin, log["status"], flush=True)


def audit(root, code, base):
    pin = (root / "receipt").read_text().strip()
    trace = records.data(root / "run.json", pin)
    log, token = records.read(root / "strict", "local", "column", "standalone")
    verify(
        trace["code"] == code
        and trace["receipt"] == token
        and trace["source"] == SOURCE
        and not trace["release"]
        and log["status"] == "probe"
        and log["mode"] == "strict"
        and log["strict_water"]
        and log["validated_days"] == 730
        and log["through"] == 1962
        and log["closure"]["last_clock"] == 35040
        and not log["teacher"],
        "strict exit",
    )

    def read(k):
        return records.load(root / "strict", log, k)

    anchors = judge.checkpoint_audit(log, read("jan"), read("dec"), read("first"), read)
    fixture = base / "pilot-03/train" / SOURCE
    prior = records.data(fixture / "seal.json", SEAL)
    with station.bundle(fixture / "column.zip", PILOT, SOURCE, "train", expected=prior["archive"]) as (old, restore, _):
        station.inspect(old, restore, pilot=True)
        verify(
            old["mode"] == "source"
            and old["strict_water"]
            and old["initial"] == log["initial"]
            and old["input"]["days_digest"] == log["input"]["days_digest"],
            "pilot drift",
        )
        changed = {}
        for k in ("history", "jan", "dec", "first", "water", "cut-1961"):
            x, y = read(k), restore(k)
            verify(x.keys() == y.keys(), "changed state layout")
            different = [n for n in x if records.tree_signature({n: x[n]}) != records.tree_signature({n: y[n]})]
            changed[k] = different
    return dict(
        code=code,
        receipt=pin,
        independent=token,
        prior=SEAL,
        status=log["status"],
        changed=changed,
        equal=not any(changed.values()),
        anchors=anchors,
        release=False,
    )


def main(action, rev, label):
    verify(
        re.fullmatch("[0-9a-f]{40}", rev)
        and re.fullmatch("direct-[0-9]{2}", label)
        and re.fullmatch("ibtest0[1-4]", platform.node().split(".")[0])
        and not os.getenv("SLURM_JOB_ID")
        and len(os.sched_getaffinity(0)) == 1
        and Path.cwd() == inputs.WORK.with_name(inputs.TAG + "-" + rev[:12]),
        "free verification",
    )
    root = inputs.OUTPUT / label
    if action == "run":
        run(root, rev)
    else:
        verify(action == "read", "reader")
        result = audit(root, rev, inputs.OUTPUT)
        print("read", records.write(root / "read.json", records.encode(result)), result["changed"], flush=True)
        verify(result["equal"], "strict changed the physical trajectory")


if __name__ == "__main__":
    main(*sys.argv[1:])
