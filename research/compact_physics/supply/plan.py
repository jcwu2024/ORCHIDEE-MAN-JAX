"""Stage a four-station portable preflight locally. No scheduler, network or solver."""

import json
import subprocess
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import experiment
from ..atlas import source
from ..readiness import registry
from . import portable as port
from . import protocol as p
from . import sample


def put(dest, buf):
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("xb") as f:
        f.write(buf)
    verify(sha(dest.read_bytes()) == sha(buf), "staging readback")


def transfer(where, dest, key, pin):
    put(dest / key, port.decode(where / key, pin))


def receipts(where, dest, pin):
    info, _ = store.sealed(where, pin)
    transfer(where, dest, "run.json", pin)
    put(dest / "complete.json", (where / "complete.json").read_bytes())
    return info


def annual(where, dest, r, w, years):
    previous = "-"
    for i in range(years):
        key = str(1961 + i)
        pin = r["years"][key]
        home, to = where / key, dest / key
        link = (home / "link.json").read_bytes()
        lnk = json.loads(link)
        verify(lnk["annual"] == pin and lnk["previous"] == previous and lnk["year"] == 1961 + i, "native year chain")
        previous = pin
        put(to / "link.json", link)
        info = source.checked(home / "year.json", pin)
        verify(
            info["site"] == w["site"]
            and info["year"] == 1961 + i
            and info["before"] == info["after"] == w["effective"]
            and info["forcing_sha256"] == w["years"][i]["forcing_sha256"],
            "different driver or year",
        )
        for name, digest in (
            ("year.json", pin),
            ("used_run.def", w["paper"]["deck"]),
            ("days.npy", info["daily"]),
            ("day1.pkl", info["first_sha"]),
            ("final.pkl", info["final"]),
        ):
            transfer(home, to, name, digest)
        if i == 0:
            transfer(home, to, "step1.pkl", info["cold"]["first_half_hour_sha"])


def control(root, data):
    """Only the first 730 days of the independently archived Windows candidate, never an initial condition."""
    source_home = root / source.OUT / f"station-{port.CONTROL}-01" / "physical"
    r = store.sealed(source_home, port.WINDOWS)[0]
    verify(
        r["arm"] == "base"
        and r["inputs"] == port.FIRST["input"]
        and r["reference"] == port.FIRST["native"]
        and r["physics"] == source.PHYSICS
        and not r["control"]["bits_different"],
        "unrelated Windows control",
    )
    verify(
        not experiment.git(
            "diff",
            "--name-only",
            r["commit"],
            registry.RC,
            "--",
            "jax_orchidee",
            registry.BASE,
            "research/compact_physics/phase_scan.py",
            "research/compact_physics/transition.py",
        ),
        "changed physical kernels",
    )
    home = data / "windows"
    files = {"plain": {}, "labels": {}}
    for k in port.EDGES:
        pin = r["runs"]["plain"]["files"][k]
        transfer(source_home / "plain", home / "plain", k + ".npz", pin)
        files["plain"][k] = pin
    for mode, name, target in (("plain", "daily", "daily"), ("labels", "labels-1965", "labels-1962")):
        path = source_home / mode / (name + ".npz")
        verify(sha(path.read_bytes()) == r["runs"][mode]["files"][name], "Windows prefix")
        with np.load(path, allow_pickle=False) as f:
            fields = {k: f[k][:730].copy() for k in f}
        np.testing.assert_array_equal(fields["clock"], 48 * np.arange(1, 731))
        (home / mode).mkdir(exist_ok=True)
        files[mode][target] = store.saved(home / mode / (target + ".npz"), fields)
    put(
        home / "index.json",
        json.dumps(dict(source=port.WINDOWS, files=files, identity=r["identity"]), sort_keys=True).encode(),
    )
    return r["identity"]


def station(root, data, site, table, years):
    if site == port.CONTROL:
        parent = root / source.HOME.parent / "expand_837c9fb5" / "sites" / site
        pins = port.FIRST
        key = control(root, data)
    else:
        row = table[site]
        parent = (root / row["input_source"]).parent
        key = row["identity"]
        provider = p.PROVIDER if site in p.EIGHT else source.HOME.name
        verify(parent == root / source.HOME.parent / provider / "sites" / site, "outside authorized input")
        pins = dict(input=row["input_report"])
        if site in p.EIGHT:
            _, archive = p.archived(site)
            pins["native"] = row["full_report"]
            verify(all(archive[k]["receipt"] == v for k, v in pins.items()), "wrong physical inputs")
            if years == 50:
                for k in ("physical", "pairs"):
                    pins[k] = archive[k]["receipt"]
                    r = receipts(parent / (k + "-01"), data / site / k, pins[k])
                    if k == "physical":
                        transfer(parent / "physical-01", data / site / k, "daily.npz", r["files"]["daily"])
    where = parent / "input-01"
    dest = data / site / "input"
    w = receipts(where, dest, pins["input"])
    verify(w["site"] == site and w["stage"] == "input" and w["physics"] == source.PHYSICS, "input receipt")
    transfer(where, dest, "used_run.def", w["paper"]["deck"])
    transfer(where, dest, "initial.npz", w["initial"])
    for end in store.ENDS[: (years + 4) // 5]:
        transfer(where, dest, f"half-{end}.npz", w["blocks"][str(end)]["half"])
    if "native" in pins:
        orig, day = parent / "native-01", data / site / "native"
        ref = receipts(orig, day, pins["native"])
        verify(ref["paper"] == w["paper"] and ref["site"] == site and ref["physics"] == source.PHYSICS, "native origin")
        annual(orig, day, ref, w, years)
    return dict(
        pins=pins,
        identity=key,
        usda=w["njsc"],
        origin=where.relative_to(root).as_posix(),
        params=w["paper"]["parameter_readback"],
        arjv=w["paper"]["arjv"],
    )


def assemble(root, folder, commit, *, profile="pilot"):
    data = folder / "data"
    data.mkdir(parents=True, exist_ok=False)
    spec = port.identity(profile)
    home = root / p.HOME / "sample-01"
    r = store.sealed(home, port.SAMPLE)[0]
    b = port.decode(home / "fourteen.tsv", port.TABLE)
    verify(r["sample"] == dict(sha=port.TABLE, count=14), "finite panel")
    table = registry.unique(registry.table(b, port.TABLE))
    put(data / "fourteen.tsv", b)
    for name, (pin, _) in port.BLOBS.items():
        buf = subprocess.check_output(
            ["git", "show", p.FORGE + ":" + registry.BASE + "/" + name + ".py"], cwd=source.ROOT
        )
        verify(sha(buf) == pin, "changed frozen reader")
        put(data / (name + ".src"), buf)
    if port.CONTROL in spec["roster"]:
        for name, pin in port.MAIN.items():
            buf = sample.reviewed(root, "interface/probe/record-01/" + name)
            verify(sha(buf) == pin, "main probe changed")
            put(data / "main" / name, buf)
    sites = {s: station(root, data, s, table, spec["years"]) for s in spec["roster"]}
    m = dict(code=commit, protocol=spec, sites=sites, files=port.manifest(data))
    raw = (json.dumps(m, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    put(folder / "plan.json", raw)
    return m, sha(raw)


def run(args, record):
    db, ledger = p.prepare(args, record)
    folder = args.output / "payload"
    m, pin = assemble(args.root, folder, record["commit"])
    verify(set(m["sites"]) <= ledger.keys(), "non-training payload")
    verify(port.check_kit(folder, pin) == m, "kit identity")
    port.codec(folder / "data")
    script = Path(__file__).with_name("pilot.sh")
    script_pin = sha(
        subprocess.check_output(["git", "show", "HEAD:" + script.relative_to(port.REPO).as_posix()], cwd=source.ROOT)
    )
    verify(sha(script.read_bytes()) == script_pin, "non-LF shell")
    record.update(
        plan=pin,
        script=script_pin,
        sites=m["sites"],
        files=len(m["files"]) + 1,
        bytes=sum(row[0] for row in m["files"].values()) + (folder / "plan.json").stat().st_size,
    )
    p.finish(db)
    print("STAGED ONLY", record["commit"], pin, script_pin, record["bytes"])


if __name__ == "__main__":
    experiment.execute(run)
