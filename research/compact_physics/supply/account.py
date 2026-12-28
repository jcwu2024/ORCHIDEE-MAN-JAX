"""Read log receipts, not model payloads. Disjoint clocks and a separate allocation ledger."""

from statistics import mean, median

from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment
from ..atlas import source
from ..readiness import inventory, reference
from . import protocol, sample

D9_REMOTE = "a0d1321afe7a98ba365f960516acb36197c3d29c310c209b701d3d9e4f758149"
HISTORY = ("247.0-113.0", "253.0-111.0", "261.0-105.0", "273.0-101.0")


def split_years(years):
    """Day 1 includes setup, some I/O and checks. Do not add CPU and elapsed seconds."""
    verify(
        [x["year"] for x in years] == list(store.YEARS)
        and all([c["days"] for c in x["calls"]] == [28] * 13 for x in years),
        "wrong 28-day schedule",
    )
    builds = [x["build"]["28"] for x in years]
    stages = dict(
        day1_setup_s=sum(x["day1_wall_s"] for x in years),
        admit_s=sum(x["admit"]["wall_s"] for x in years),
        transfer_s=sum(x["transfer"]["wall_s"] for x in years),
        lower_s=sum(x["lower_s"] for x in builds),
        compile_or_load_s=sum(x["compile_s"] for x in builds),
        blocks_with_daily_s=sum(c["wall_s"] for x in years for c in x["calls"]),
    )
    stages["other_in_year_s"] = sum(x["wall_s"] for x in years) - sum(stages.values())
    verify(min(stages.values()) >= 0, "overlapping native timers")
    return stages


def native(root, refs):
    for s in HISTORY:
        pin = refs[s]["reference"]
        folder = root / refs[s]["source"]
        r = store.sealed(folder, pin)[0]
        verify(r["site"] == s and r["physics"] == source.PHYSICS and r["last_clock"] == 876000, "native scope")
        rows = [source.checked(folder / y / "year.json", token) for y, token in r["years"].items()]
        verify(all(x["site"] == s for x in rows), "wrong annual scope")
        stages = split_years(rows)
        cpu = r["cpu_s"] + r["native_cpu_s"]
        waits = sum(x["wait_s"] for x in r["headroom"].values())
        rest = r["wall_s"] - sum(stages.values()) - waits
        verify(rest >= 0, "timer residual")
        yield dict(
            site=s,
            pin=pin,
            parent_wall_s=r["wall_s"],
            memory_wait_s=waits,
            **stages,
            other_outside_year_s=rest,
            parent_cpu_s=r["cpu_s"],
            worker_cpu_s=r["native_cpu_s"],
            cpu_h=cpu / 3600,
            worker_peak_mib=r["native_peak_mib"],
            workers=len(r["headroom"]),
            allocated_core_h="not_scheduled",
        )


def compact(root, panel):
    for s, meta in panel.items():
        if meta["pair"] != "passed":
            continue
        folder = root / meta["run"]
        r = store.sealed(folder, meta["report"])[0]
        phy = store.sealed(folder / "physical", r["physical"][1])[0]
        pair = store.sealed(folder / "pair", r["pair"][1])[0]
        reader = store.sealed(folder / "reader", r["reader"][1])[0]
        verify(r["site"] == s and r["reader_passed"] and pair["selected"] == "compact", "bad prior")
        modes = {}
        for k, row in phy["runs"].items():
            for unit in ("wall_s", "cpu_s"):
                modes[k + "_build_" + unit] = row["build_" + unit]
                modes[k + "_exec_" + unit] = row["simulate_" + unit]
        residual = phy["wall_s"] - sum(v for k, v in modes.items() if k.endswith("wall_s")) - phy["load"]["wall_s"]
        verify(residual >= 0, "timer residual")
        yield dict(
            site=s,
            report=meta["report"],
            **modes,
            load_s=phy["load"]["wall_s"],
            checks_and_io_s=residual,
            dual_s=phy["wall_s"],
            dual_cpu_s=phy["cpu_s"],
            pair_s=pair["wall_s"],
            pair_cpu_s=pair["cpu_s"],
            reader_s=reader["wall_s"],
            reader_cpu_s=reader["cpu_s"],
            bytes=int(meta["payload_bytes"]),
            files=int(meta["files"]),
            rss_mib=r["peak_mib"],
        )


def remote(root, r):
    d = root / source.HOME
    raw = source.checked(d / "remote/registry.d9-7.json", D9_REMOTE)["hybrid_atlas_f5e254c1"]
    bill = source.checked(d / "accounting/slurm-01/run.json", raw["final_accounting"]["sha256"])
    verify(bill["physics"] == source.PHYSICS and bill["split"] == source.SPLIT, "scheduler ledger")
    r.update(
        remote_registry=D9_REMOTE,
        quota=raw["quota_observed"],
        registry_snapshot=raw["timestamp_utc"],
        prior_accounting=raw["final_accounting"]["sha256"],
        prior_all_tasks=bill["summary"],
    )
    rows = []
    for s, (tag, pin) in reference.LINUX.items():
        job = store.sealed(d / "remote" / tag, pin)[0]
        (b,) = [x for x in bill["records"] if x["site"] == s and x["role"] == "train" and x["native"] == pin]
        verify(
            job["site"] == s
            and job["job"]["role"] == "train"
            and job["last_clock"] == 876000
            and job["physics"] == source.PHYSICS
            and b["state"] == "COMPLETED"
            and b["checked"]
            and job["allocation"]["SLURM_CPUS_PER_TASK"] == "1",
            "wrong Linux receipt",
        )
        rows.append(
            dict(
                site=s,
                tag=tag,
                pin=pin,
                elapsed_s=job["wall_s"],
                worker_cpu_s=job["child_cpu_s"],
                supervisor_cpu_s=job["supervisor"]["cpu_s"],
                peak_mib=job["child_peak_mib"],
                scheduler_s=b["seconds"],
                allocated_core_h=b["seconds"] / 3600,
                wait_s=b["wait_s"],
            )
        )
    return rows


def run(args, r):
    db, _ = protocol.prepare(args, r)
    data = dict(
        windows=list(native(args.root, sample.previous(args.root, "reference-01/daily"))),
        compact=list(compact(args.root, sample.previous(args.root, "panel-01/panel"))),
        linux=remote(args.root, r),
    )
    verify([len(v) for v in data.values()] == [4, 7, 17], "timing scope")
    r["tables"] = {}
    for name, rows in data.items():
        r["tables"][name] = inventory.write(args.output / (name + ".tsv"), rows)
        r[name] = {}
        for k in rows[0]:
            xs = [v[k] for v in rows]
            if all(isinstance(x, (int, float)) for x in xs):
                r[name][k] = dict(low=min(xs), mean=mean(xs), median=median(xs), high=max(xs), sum=sum(xs))
    print(r["windows"]["cpu_h"], r["linux"]["scheduler_s"])
    protocol.finish(db)


if __name__ == "__main__":
    experiment.execute(run)
