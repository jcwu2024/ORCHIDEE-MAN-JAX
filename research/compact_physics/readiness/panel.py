"""Bind each reported decision to a complete trajectory and a real research reader."""

import csv
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import bridge_cold_run as cold
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import domain, eco_handoff, experiment, phase_long, unified
from ..atlas import consumer, delivery, source
from . import inventory, pilot, registry

TOOLS = "33a9b413f77766f62da5a42e0672b0d14d829946"
PROCESSES = ("phase_scan.py", "transition.py", "phase_long.py", "domain.py", "phase_pair.py", "phase_reader.py")


def link(folder, args, prefix):
    name, pin = args
    verify(Path(name).name == name and name.startswith(prefix) and len(pin) == 64, "invalid experiment link")
    r = store.sealed(folder / name, pin)[0]
    verify(
        r["physics"] == source.PHYSICS
        and r["candidate_revision"] == registry.RC
        and not r["registered"]
        and not r["training_ready"]
        and not r["status"]
        and r["final_d9"] == registry.D9,
        "different readiness revision",
    )
    return r


def blocked(root, folder, pin):
    for last in (1995, 2010):
        try:
            unified.example(root, folder, pin, last=last)
        except ValueError as exc:
            verify("full-JAX station has no released process labels" in str(exc), "wrong guard")
        else:
            raise ValueError("exposed fallback labels")
    return True


def validate_consumer(r, read, signed, old):
    verify(
        read["reader"] == consumer.D9_CODE
        and read["identity"] == r["identity"]
        and read["site"] == r["site"]
        and read["inputs"] == r["inputs"]
        and read["actual"]["fields"] == 158
        and read["actual"]["values"] == 43475274
        and not read["d9_published"]
        and signed["passed"]
        and signed["days"] == 18250
        and not signed["counts"]["invalid"],
        "missing signed ledger or reader",
    )
    if read.get("old"):
        verify(
            old["train_batch_hash"] == read["old"]["batch"] and old["index"] == read["old"]["index"],
            "D9 historical identity",
        )
    return read["actual"]["sha"]


def performance(home, physical, read):
    folder = home / "physical/labels"
    b = physical["runs"]["labels"]
    data = [folder / (k + ".npz") for k in b["files"]]
    labels = sum(p.stat().st_size for p in data if p.name.startswith("labels-"))
    restarts = sum(p.stat().st_size for p in data if p.stem.isdigit())
    return dict(
        payload_bytes=sum(p.stat().st_size for p in data),
        files=len(data),
        block_bytes=labels,
        restart_bytes=restarts,
        label_wall=b["simulate_wall_s"],
        label_cpu=b["simulate_cpu_s"],
        label_build_wall=b["build_wall_s"],
        plain_wall=physical["runs"]["plain"]["simulate_wall_s"],
        plain_build_wall=physical["runs"]["plain"]["build_wall_s"],
        both_and_io_wall=physical["wall_s"],
        consumer_wall=read["wall_s"] if read else "",
    )


def check(root, home, pin, db, old, receipts, ref, meta):
    product = unified.selected(home, pin)
    _, r = unified._selection(home, pin)
    s = r["site"]
    verify(
        s == old["site"] == ref["site"]
        and s in db.train
        and r["site"] == meta["site"]
        and r["arm"] == "base"
        and not r["registered"]
        and not r["training_ready"]
        and r["physics"] == source.PHYSICS
        and r["runtime"] == db.record["runtime"]
        and not r["status"]
        and r["reference"] == ref["reference"]
        and r["inputs"] == meta["input_pin"],
        "decision identity " + s,
    )
    selected = product.engine == "compact"
    failed_guard = not selected and blocked(root, home, pin)
    if not selected:
        verify(sha(product.days.tobytes()) == ref["daily_bytes_sha"], "different fallback days")
    base = dict(
        site=s,
        run=home.relative_to(root).as_posix(),
        report=pin,
        producer=r["commit"],
        engine=product.engine,
        fallback_guard=failed_guard,
        selected_npz=r["selection"],
        identity=product.identity,
        inputs=r["inputs"],
        reference=r["reference"],
    )
    if "pair" not in r:
        verify(not selected, "unpaired acceptance")
        if s in ("221.0-087.0", "281.0-089.0"):
            folder = root / source.OUT
            d = store.sealed(folder / "delivery-01", inventory.DELIVERY)[0]
            screen = registry.unique(
                registry.table((folder / "delivery-01/soil.tsv").read_bytes(), d["tables"]["soil"]["sha256"])
            )[s]
            audit = store.sealed(folder / screen["run"], screen["pin"])[0]["sites"][s]
            verify(
                audit["identity"] == r["identity"]
                and audit["input"] == r["inputs"]
                and audit["reference"] == screen["reference"] == r["reference"]
                and audit["through"] == 2010
                and audit["forward_completed"]
                and screen["route"] == "full_only"
                and (int(screen["days_over"]) or screen["state_years"]),
                "different soil diagnostic",
            )
            return dict(
                base,
                pair="screen_failed",
                reason="soil_screen_daily_state" if int(screen["days_over"]) else "soil_screen_rstruct",
                screen=screen["pin"],
                daily_max=screen["max_daily"],
                daily_failures=screen["days_over"],
                zero_mismatches=screen["zero_mismatch"],
                years=screen["state_years"],
            )
        return dict(base, pair="not_run", reason="outside_panel")
    pair = store.sealed(home / "pair", r["pair"][1])[0]
    phys = store.sealed(home / "physical", r["physical"][1])[0]
    verify(
        all(phys["sources"][k] == db.record["sources"][k] for k in PROCESSES)
        and not phys["status"]
        and not phys["control"]["bits_different"]
        and phys["control"] == phase_long.control_checks(home / "physical", phys["runs"])
        and pair["annual"].keys() == set(map(str, store.YEARS))
        and len(pair["phase_states"]) == 101,
        "different physics or instrumentation " + s,
    )
    trial = phys["runs"]["labels"]
    verify(
        trial["audit"]["days"] == 18250
        and trial["audit"]["last_clock"] == 876000
        and trial["audit"] == phys["runs"]["plain"]["audit"]
        and len(trial["blocks"]) == 10,
        "physical completeness",
    )
    cold_days = cold.ledger(phase_long.read(home / "physical/labels", trial, "daily"), trial["amount"])
    expected = np.concatenate(
        [np.load(root / ref["source"] / str(y) / "days.npy", allow_pickle=False) for y in store.YEARS]
    )
    verify(sha(expected.tobytes()) == ref["daily_bytes_sha"], "reference changed")
    scores = eco_handoff.budget(expected, cold_days, pair)
    issues = [e.reason for e in domain.pair_events(pair)] + [k for k, v in delivery.profile_failures(pair).items() if v]
    verify(selected == (not issues) == r["reader_passed"], "gate mismatch")
    if not selected:
        verify(not r.get("reader"), "reader on refused case")
    delta = (cold_days - expected)[364::365, 2:4]
    read = None
    if selected:
        np.testing.assert_array_equal(product.days, cold_days)
        read = store.sealed(home / "reader", r["reader"][1])[0]
        verify(set(read["checks"]) == {"1995", "2010"} and read["reader_passed"], "prefix missing")
        for y, n in (("1995", 30433824), ("2010", 43475274)):
            c = read["checks"][y]
            verify(c.get("batch", c)["joint"] == dict(fields=158, values=n), "invalid cold tensors")
        signed = phys.get("signed")
        reader_pin = r["reader"][1]
        if s not in pilot.TRIALS:
            key = f"consumer-{s}-01"
            reader_pin = receipts[key]["sha256"]
            read = store.sealed(root / source.OUT / key, reader_pin)[0]
            verify(read["station"] == [home.name, pin] and len(read["targets"]) == 15, "wrong cold tensors")
            signed = read["signed"]
        batch = validate_consumer(r, read, signed, old)
        base.update(
            reader_pin=reader_pin,
            batch=batch,
            targets=15,
            negative_days=signed["counts"]["negative_gpp"],
            negative_roots=signed["counts"]["negative_root"],
            prior_batch_equal=(old["train_batch_hash"] == batch) if old["train_batch_hash"] else "no_prior",
        )
    return dict(
        base,
        pair="passed" if selected else "failed",
        reason=",".join(issues),
        daily_max=pair["daily"]["max_abs"],
        daily_failures=pair["daily"]["over_days"],
        zero_mismatches=pair["daily"]["zero_mismatch"],
        annual_failures=len(pair["invalid_years"]),
        years=",".join(map(str, pair["invalid_years"])),
        phase_beyond=pair["phase_beyond"],
        scaled_state=scores["scaled"],
        signs=scores["signs"],
        d7_stocks=scores["biomass"],
        d7_processes=scores["processes"],
        agb=delta[-1, 0],
        bgb=delta[-1, 1],
        net_agb=delta[-1, 0] - delta[34, 0],
        net_bgb=delta[-1, 1] - delta[34, 1],
        control_bits=phys["control"]["bits_different"],
        control_values=phys["control"]["values"],
        **trial["audit"]["closure"],
        **performance(home, phys, read),
    )


def run(args, r):
    db, old = registry.check_source(args, r)
    path = args.output.parent
    inp = link(path, args.pair, "inventory-")
    ref = link(path, args.window, "reference-")
    rows = registry.unique(registry.table((path / args.pair[0] / "inputs.tsv").read_bytes(), inp["training"]["sha"]))
    refs = registry.unique(registry.table((path / args.window[0] / "daily.tsv").read_bytes(), ref["references"]["sha"]))
    verify(set(rows) == set(db.train) and len(refs) == 45, "wrong panel scope")
    runs = (experiment.HERE / "ATLAS_RUNS.tsv").read_bytes()
    verify(sha(runs) == "a2ae190e9b5ff0db4b15b0700d91ddef6a298067240912e8307d80c348c6d518", "old receipts changed")
    receipts = {x["run"]: x for x in csv.DictReader(runs.decode().splitlines(), delimiter="\t")}
    stations = inventory.before(args.root)[0]
    links = {s: (args.root / source.OUT / v["run"], v["report"]) for s, v in stations.items()}
    for s, pin in TRIAL_PINS.items():
        name = f"pilot-{s}-01"
        entry = link(path, [name, pin], "pilot-")
        verify(
            entry["site"] == s and entry["prior_pair"] == pilot.TRIALS[s] and entry["commit"] == TOOLS,
            "wrong pilot control",
        )
        rows[s]["input_pin"] = old[s]["inputs"]
        links[s] = path / name, pin
    output = []
    for s, (folder, pin) in sorted(links.items()):
        row = check(args.root, folder, pin, db, old[s], receipts, refs[s], rows[s])
        output.append(row)
        print(s, row["engine"], row["reason"], flush=True)
    r.update(
        inventory=args.pair,
        references=args.window,
        pilots=TRIAL_PINS,
        panel=inventory.write(args.output / "panel.tsv", output),
    )
    db.finish()


TRIAL_PINS = {
    "283.0-089.0": "6f4aa558783f23023529ca2feec1640589e4ccdce18b229f35ab300181318527",
    "287.0-087.0": "f56adae4389042134b5ad638df20f92515be5ac2408b9a9e0c5b6945251a3213",
}

if __name__ == "__main__":
    experiment.execute(run, comparisons=True)
