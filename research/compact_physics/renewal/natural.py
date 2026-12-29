"""Seven days after two observed December boundaries, without label production.

The diagnostic is run against the pinned campaign executable and its own
previous-year archive. No year is constructed and no alternative state is fed
back. Only training-site raw forcings are resolved.
"""

import os
import platform
import re
import sys
import tempfile
import time
from functools import partial
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np

from research.compact_physics import activity, transition
from research.compact_physics.renewal import annual, cohort, events, records
from research.compact_physics.supply import quota, remote, water
from research.monthly_coarse_graining import compact_run, multisoil_control
from research.monthly_coarse_graining.delivery_capture import sha, verify

HOME = quota.RT / "outputs/research/compact-renew-7ad17f81"
CODE = "d56b3695e588e4f37d7ff1bf4ce1fd8f4bfab0c6"
CASES = {
    "237.0-117.0": (1964, "d1868662efd5e99cd1eab94defc24742c0786ed64a14201c6c1d302f4111830f"),
    "287.0-111.0": (1973, "7f7e7263cc2310aa97b72c6e8900abc1682b6c4656052ff34f76be7bea6f7c78"),
}
DAYS = 7
SUMMARY = events.summarize


def observe(site, day, d):
    stats, sample = SUMMARY(site, day, d)
    watch = (
        "mc",
        "liquid",
        "entering",
        "frozen",
        "previous_mc",
        "previous_liquid",
        "us",
        "us_in",
        "humrel",
        "exit_humrel",
        "roots",
        "roots_in",
        "area",
        "rootsink",
        "transpir",
        "gpp",
        "under_mcr",
        "previous_snow",
        "snow_mass",
        "snowdz",
        "vevapsno",
        "melt",
        "soil_balance",
        "combined_balance",
        "energy_balance",
        "snow_balance",
        "temperature",
    )

    def read(total, roots, under):
        # Same diagnostic as the annual observer. Retain each step and layer
        # rather than the extrema. No value from this read is in the carry.
        stress, _, _ = transition.diagnostics(site, total, total, roots, under)
        return stress.humrelv[0, 1], stress.nroot[0, 1], stress.us[0, 1]

    h, r, u = jax.vmap(read)(d["mc"], d["roots_in"], d["under_mcr"])
    stats["tape"] = dict({k: d[k] for k in watch}, total_h=h, total_roots=r, total_us=u, precip_snow=day.precip_snow)
    return stats, sample


def pull(key):
    y, token = CASES[key]
    path = HOME / "panel-01/train" / key
    m, pin = records.read(path, CODE, key, "panel", tables=False)
    verify(
        pin == token
        and m["status"] == "complete"
        and m["job"] == "17784927"
        and m["input"]["role"] == "train"
        and not m["restarts"][str(y)]["bits_different"],
        "sealed case",
    )
    before = records.load(path, m, "cut-" + str(y))
    dec = records.load(path, m, "dec")
    ix = y - 1961
    eq = multisoil_control.delta({k: v[ix] for k, v in dec.items()}, before)
    verify(not eq["bits_different"] and eq["fields"] == 70, "wrong December")
    i = (ix + 1) * 365
    expected = records.load(path, m, "history")
    jan = records.load(path, m, "jan")
    data = {}
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        start, days = cohort.Assets().bind(key, Path(tmp), data, ix + 2)
    source = dict(m["input"], weather=m["input"]["weather"][: ix + 2])
    verify(records.encode(data) == records.encode(source) and data["njsc"] in (1, 3), "wrong meteorology")
    initial = activity.restore(before, i * 48, activity.origin(start["site"], start["column"]))
    out = annual.frame(days, i, i + DAYS)
    np.testing.assert_array_equal(out.end_clock, (i + np.arange(1, DAYS + 1)) * 48)
    np.testing.assert_array_equal(out.new_year, np.arange(DAYS) == 0)
    report = dict(
        site=key,
        year=y + 1,
        trial=pin,
        package=CODE,
        source=sha(records.encode(source)),
        prior=eq,
        previous=m["files"]["cut-" + str(y)]["sha"],
        restart=m["restarts"][str(y)],
        snow_free=bool((before["pack.snow"] == 0).all()),
        mcr=data["materials"]["mcr"],
        dz_mm=data["dz_mm"],
        root_depth_m=float(before["active.altmax"][0, 1]),
        previous_root_nodes=int((before["column.fast.soil.soil.roots"] > 0).sum()),
        previous_supply=float(before["column.fast.humrel"]),
        last=i * 48,
        previous_snow_mm=float(before["pack.snow"][0]),
    )
    source_window = {k: v[i : i + DAYS] for k, v in expected.items()}
    return (
        jax.device_put((start["site"], initial, start["params"], out)),
        source_window,
        {k: v[ix + 1] for k, v in jan.items()},
        before,
        report,
    )


def thaw(data, record):
    k = data["clock"]
    ice = data["entering"]
    total, liquid = data["mc"], data["liquid"]
    floor = record["mcr"]
    null = np.minimum(total, floor + (total - floor))
    solved = np.minimum(total, floor + (1.0 - ice) * (total - floor))
    same = (null > liquid) & (ice > 0)
    values = total - liquid
    dz = np.asarray(record["dz_mm"])
    weights = (dz + np.r_[dz[1:], 0.0]) / 2
    volume = values @ weights
    first = (data["previous_mc"][0] - data["previous_liquid"][0]) @ weights

    def first_time(condition):
        mask = np.flatnonzero(condition)
        return int(k[mask[0]]) if len(mask) else None

    # Actual equality of stored water and its unfrozen reconstruction is
    # stronger than a temperature crossing. Do not interpolate the time.
    clear = (ice == 0).all(1) & (null == liquid).all(1)
    i = first_time(clear)
    free = (k >= i) & clear if i is not None else np.zeros_like(clear)
    stop = first_time((k > i) & ~clear) if i is not None else None
    if stop is not None:
        free &= k < stop
    supply = data["exit_humrel"]
    alternative = data["total_h"]
    v = same.any(1)
    debit = data["rootsink"].sum(1) * data["area"]
    return dict(
        first=int(k[0]),
        last=int(k[-1]),
        n=len(k),
        incoming_mm=float(first),
        first_step_mm=float(volume[0]),
        max_mm=float(volume.max()),
        step1_co_located=bool(v[0]),
        first_clear=i,
        next_not_clear=stop,
        positive_after=first_time(free & (debit > 0)),
        positive_gpp=first_time(data["gpp"] > 0),
        clear_mm=float(debit[free].sum()),
        total_mm=float(debit.sum()),
        ice_steps=int(v.sum()),
        ice_with_flow=int((v & (debit > 0)).sum()),
        first_layer=first_time((data["snowdz"] > 0).any(1)),
        snow_input_mm=float(data["precip_snow"].sum()),
        melt_mm=float(data["melt"].sum()),
        sublimation_mm=float(data["vevapsno"].sum()),
        liquid_rebuild_error=float(abs(solved - liquid).max()),
        liquid_mask_difference=int(((solved < null) != same).sum()),
        min_supply=float(supply.min()),
        inlet_root_nodes=int((data["roots_in"][0] > 0).sum()),
        frozen_cutoff=int((v & (supply <= 1e-8) & (alternative > 1e-8)).sum()),
        frozen_root_loss=int((v & ((data["roots"] == 0) & (data["total_roots"] > 0)).any(1)).sum()),
        h_gain_min=float((alternative - supply)[v].min()) if v.any() else None,
        h_gain_max=float((alternative - supply)[v].max()) if v.any() else None,
        peak_us_change=float(abs(data["us"] - data["total_us"])[v].max()) if v.any() else None,
        closure={
            k: float(abs(data[k]).max()) for k in ("soil_balance", "combined_balance", "energy_balance", "snow_balance")
        },
    )


def inspect(data, report, previous):
    k = data["clock"]
    np.testing.assert_array_equal(k, report["last"] + np.arange(1, 48 * DAYS + 1))
    for entry, last, prev in (
        ("previous_mc", "mc", "column.fast.soil.soil.mc"),
        ("previous_liquid", "liquid", "liquid"),
        ("humrel", "exit_humrel", "column.fast.humrel"),
        ("us_in", "us", "column.fast.soil.soil.us"),
        ("previous_snow", "snow_mass", "pack.snow"),
    ):
        np.testing.assert_array_equal(data[entry][0], np.asarray(previous[prev]).reshape(data[entry][0].shape))
        np.testing.assert_array_equal(data[entry][1:], data[last][:-1])
    np.testing.assert_array_equal(data["roots_in"][1:], data["roots"][:-1])
    report["balance"] = water.partition(
        data["transpir"],
        data["rootsink"],
        data["us_in"],
        data["humrel"],
        data["area"],
        roots=data["roots_in"],
        outgoing=data["us"],
        compact=True,
    )
    report["observed"] = thaw(data, report)
    flags = report["observed"]
    verify(all(err < (1e-7 if k == "energy_balance" else 1e-8) for k, err in flags["closure"].items()), "imbalance")
    verify(
        flags["incoming_mm"] > 0 and flags["step1_co_located"] and report["previous_snow_mm"] == 0,
        "not a natural snow-free ice boundary",
    )


def run(out):
    import resource

    report = dict(
        code=CODE,
        script=sha(Path(__file__).read_bytes()),
        release=False,
        training=False,
        cases={},
        files={},
        environment=remote.environment(),
        builds={},
    )
    report["quota"] = quota.capture(out, 1380, paired=True)
    begin = time.perf_counter()
    arms = {}
    for key in CASES:
        inputs, expected, jan, dec, row = pull(key)
        report["cases"][key] = row

        def evaluate(label):
            if label not in arms:
                exe, build = compact_run.compile_checked(partial(events.solve, mode="events"), *inputs)
                arms[label] = exe
                report["builds"][label] = build

            def one():
                error, (state, part) = jax.device_get(jax.block_until_ready(arms[label](*inputs)))
                verify(error.get() is None, "physical guard")
                daily, edge, stats, water = part[:4]
                return dict(final=state, day=daily, edge=edge, stats=stats, water=water)

            sample = one()
            row[label] = annual.compare(sample, one())
            return sample

        print("loaded", key, flush=True)
        normal = evaluate("normal")
        with patch.object(events, "summarize", observe):
            watched = evaluate("observe")
        raw = watched["stats"].pop("tape")
        row["switch"] = annual.compare(normal, watched)
        stats = normal["stats"]
        cols = {"obs": expected["days"][:, :6], "carbon": expected["carbon"], **{k: expected[k] for k in stats}}
        actual = {"obs": normal["day"].obs, "carbon": normal["edge"]["carbon"], **stats}
        row["vs_annual"] = multisoil_control.delta(cols, actual)
        trace = {k: v.reshape(-1, *v.shape[2:]) for k, v in raw.items()}
        trace["clock"] = row["last"] + np.arange(1, DAYS * 48 + 1)
        row["jan_check"] = multisoil_control.delta(
            {
                k: jan[k]
                for k in (
                    "liquid",
                    "frozen",
                    "column.fast.soil.soil.mc",
                    "column.fast.soil.soil.us",
                    "column.fast.humrel",
                )
            },
            {
                "liquid": trace["liquid"][47],
                "frozen": trace["frozen"][47],
                "column.fast.soil.soil.mc": trace["mc"][47],
                "column.fast.soil.soil.us": trace["us"][47],
                "column.fast.humrel": trace["exit_humrel"][47],
            },
        )
        row["exact"] = all(
            not row[k]["bits_different"] for k in ("normal", "observe", "switch", "vs_annual", "jan_check")
        )
        name = "steps-" + key[:3]
        sealed = records.save(out, report, name, trace)
        inspect(sealed, row, dec)
        print("tested", key, row["exact"], row["observed"], flush=True)
    report.update(
        wall_s=time.perf_counter() - begin,
        cpu_s=time.process_time(),
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    seal = records.write(out / "run.json", records.encode(report))
    records.write(out / "receipt", (seal + "\n").encode())
    print("receipt", seal, flush=True)


if __name__ == "__main__":
    (label,) = sys.argv[1:]
    verify(
        re.fullmatch("carry-0[1-3]", label)
        and not os.getenv("SLURM_JOB_ID")
        and re.fullmatch(r"ibtest0[1-4]", platform.node().split(".")[0])
        and len(os.sched_getaffinity(0)) == 1
        and jax.config.x64_enabled
        and HOME.resolve(strict=True) == HOME,
        "bounded free test",
    )
    path = HOME / label
    path.mkdir()
    run(path)
