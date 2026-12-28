"""Read-only independent full-JAX evidence. No extraction from training labels or simulated substitution."""

import io
import json
import zipfile
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import hybrid_run
from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..supply import resume
from . import inventory as inv
from . import oracle

ENGINE = "6219279e75803ed1d36847771e56e18689a55001"
SOURCE = "b3cd41866f31d9fd569d08232f307b14ae1034cafe765f7c0d6c4fb021998361"
ORACLES = "8329dff3184bf79ea34f1a4044449a1bf3c7a47c51f1cf47d11ea9eb06bc193e"
AG = ("LEAF_M", "SAP_M_AB", "HEART_M_AB", "AGR_SAP_ST_M", "AGR_HRT_ST_M", "AGR_SAP_PN_M", "AGR_HRT_PN_M")
BG = ("SAP_M_BE", "HEART_M_BE", "ROOT_M")
PARAMS = ("VCMAX25", "MAINT_RESP_SLOPE_C", "ALLOC_MIN", "RESIDENCE_TIME", "ARJV")


def read(root, batch):
    main = root / inv.MAIN_REF
    plan = json.loads(inv.pinned(batch / "deploy/kit-01/population.json", inv.PLAN))
    archive = main / "full-archive"
    origins = {r["site"]: r for name in ("full", "extra") for r in oracle.catalog(archive, name + "-metadata.csv")}
    index = batch / "review/oracles"
    o = json.loads(inv.pinned(index / "verified.json", ORACLES))
    official = json.loads(inv.pinned(index / "current-full.json", o["current"]))["annual"]
    verify(
        len(origins) == 63
        and len(official) == 65
        and set(origins) <= set(official)
        and all(plan["sites"][s]["isolation"] != "test" for s in official),
        "reference inventory",
    )
    return plan, origins, official


def resolve(root, row, origins):
    s = row["site"]
    verify(row["isolation"] != "test" and row["reference"] is not None, "unauthorized reference")
    z = origins[s]
    d = (root / z["folder"].replace("\\", "/")).resolve()
    verify(
        d.is_relative_to(root / "outputs/research") and (d.name.startswith("native-") or d.name == "native"),
        "nonphysical provenance",
    )
    ref = inv.checked(d, z["run_sha"])
    verify(
        ref["site"] == s
        and z["run_sha"] == row["reference"]["full_pin"]
        and z["runtime"] == row["reference"]["platform"],
        "full origin",
    )
    return d, ref


def arm(paper, row):
    a = row["paper"]
    for k in ("parameter_readback", "arjv", "config", "original_sha", "used_sha", "restart", "site"):
        verify(paper[k] == a[k], "different original " + k)
    for k in ("original", "used"):
        verify(paper[k].replace("\\", "/") == a[k], "different paper source")
    return dict(zip(PARAMS, (*a["parameter_readback"], a["arjv"]), strict=True))


def effective(source, case):
    def parse(x):
        return dict(v.split(" = ", 1) for v in x.decode().splitlines() if " = " in v)

    a, b = parse(source), parse(case)
    changed = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    verify(
        a.keys() == b.keys() and len(a) >= 3200 and changed in ([], ["VEGETATION_FILE"]) and a["IMPOSE_VEG"] == "y",
        "effective deck",
    )
    return changed


def runtime(info):
    verify(
        info["source_sha256"] == SOURCE
        and info["backend"] == "cpu"
        and info["x64"]
        and not info["disable_jit"]
        and info["packages"]["jax"] == info["packages"]["jaxlib"] == "0.10.1",
        "native runtime",
    )


def long(root, site, plan, origins, candidate):
    row = plan["sites"][site]
    path, ref = resolve(root, row, origins)
    paper = ref["job"]["paper"] if "job" in ref else ref["paper"]
    verify(ref["physics"] == ENGINE and ref["last_clock"] == 876000 and len(ref["years"]) == 50, "full physics")
    runtime(ref["runtime"])
    params = arm(paper, row)
    verify(sha(candidate) == row["paper"]["deck"], "candidate input")
    changed = effective(inv.pinned(path / "1961/used_run.def", paper["deck"]), candidate)
    seed = None
    prior = "-"
    stock = 0.0
    parts = []
    clocks = []
    parents = []
    cpu = wall = 0
    for i, y in enumerate(oracle.YEARS):
        folder = path / str(y)
        pin = ref["years"][str(y)]
        link = json.loads((folder / "link.json").read_bytes())
        a = json.loads(inv.pinned(folder / "year.json", pin))
        verify(
            link["previous"] == prior
            and link["year"] == y
            and link["annual"] == pin
            and a["site"] == site
            and a["year"] == y
            and a["njsc"] == row["njsc"]
            and (a["initial_clock"], a["last_clock"]) == (i * 17520, (i + 1) * 17520)
            and a["parameters"] == paper["parameter_readback"]
            and a["arjv"] == paper["arjv"]
            and a["before"] == a["after"] == params
            and a["deck_sha256"] == paper["deck"]
            and a["fields"] == list(hybrid_run.FIELDS)
            and [x["days"] for x in a["calls"]] == [28] * 13
            and a["forcing_sha256"] == plan["files"][f"data/forcing/cruncep_twodeg_{y}.nc"]["sha256"],
            "native year " + site + str(y),
        )
        inv.pinned(folder / "used_run.def", paper["deck"])
        x = np.load(io.BytesIO(inv.pinned(folder / "days.npy", a["daily"])), allow_pickle=False)
        verify(x.shape == (365, 10) and x.dtype == np.float64, "native daily array")
        np.testing.assert_array_equal(x[0], [a["first"][k] for k in hybrid_run.FIELDS])
        np.testing.assert_allclose(stock, a["initial"], atol=1e-10, rtol=0)
        verify(all(a[k] == v for k, v in hybrid_run.audit(x, a["initial"]).items()), "annual carbon")
        if i == 0:
            verify(
                a["cold"]["mode"] == "cold_start_no_restart"
                and a["cold"]["initial_carbon"] == a["initial"] == 0
                and a["cold"]["first_istp"] == 1,
                "native cold",
            )
            seed = float(x[0, 7])
        clocks.append({k: a[k] for k in ("year", "forcing_sha256", "co2", "first_forcing")})
        parents.append([a["first_sha"], a["final"]])
        parts.append(x)
        prior = pin
        stock = x[-1, 6]
        cpu += a["cpu_s"]
        wall += a["wall_s"]
    data = np.concatenate(parts)
    verify(seed > 0 and np.count_nonzero(data[1:, 7]) == 0, "establishment")
    return data, dict(
        schema="28d",
        deck=paper["deck"],
        compatibility=changed,
        commit=origins[site]["commit"],
        years=ref["years"],
        last=prior,
        stocks=parents,
        source=clocks,
        amount=seed,
        effective=params,
        accounting=dict(
            sum_year_cpu=cpu,
            sum_year_wall=wall,
            wall=ref["wall_s"],
            parent_cpu=ref["cpu_s"],
            child_cpu=(ref["child_cpu_s"] if "child_cpu_s" in ref else ref["native_cpu_s"]),
            retained=ref.get("retained_sum_year_cpu_s", 0),
            allocation=ref.get("allocation"),
            peak_mib=ref.get("child_peak_mib", ref.get("native_peak_mib")),
        ),
        carbon=hybrid_run.audit(data, 0.0),
    )


def seven(root, site, row, candidate):
    verify(row["isolation"] == "dev" and row["reference"]["full_source"] == "main_7d", "7d scope")
    path, meta, request, proof = oracle.authenticated(root / inv.MAIN_REF, site, row["reference"]["full_pin"])
    runtime(request["identity"]["runtime"])
    info = json.loads(inv.pinned(path / "input.json", request["input_sha"]))
    verify(
        info["site"] == site
        and info["soil"] == row["njsc"]
        and info["date0"] == 715765
        and request["identity"]["initial_source"] == "cold-start",
        "dev identity",
    )
    params = arm(info["paper"], row)
    verify(params == info["params"], "dev parameters")
    data = []
    for i, y in enumerate(oracle.YEARS):
        stamp = proof["years"][i]
        clock = request["clocks"][i]
        verify(
            stamp["year"] == y
            and stamp["k"] == (i + 1) * 17520
            and clock
            == dict(calendar="noleap", date0=715765.0, dt=1800.0, first_istp=1 + i * 17520, last_istp=stamp["k"]),
            "clock",
        )
        with np.load(io.BytesIO(inv.pinned(path / f"daily-{y}.npz", stamp["daily"])), allow_pickle=False) as f:
            verify(len(f.files) == 24 and all(f[k].shape == (365,) and np.isfinite(f[k]).all() for k in f), "dev daily")
            data.append(
                np.column_stack(
                    (
                        f["GPP"],
                        f["NPP"],
                        0.02 * sum(f[k] for k in AG),
                        0.02 * sum(f[k] for k in BG),
                        f["MAINT_RESP"],
                        f["GROWTH_RESP"],
                    )
                )
            )
    x = np.concatenate(data)
    residual = float(np.max(abs(x[:, 0] - x[:, 4] - x[:, 5] - x[:, 1])))
    verify(residual < 1e-8, "dev npp")
    verify(sha(candidate) == row["paper"]["deck"], "dev input")
    return x, dict(
        schema="7d",
        years=proof["years"],
        effective=params,
        commit=request["commit"],
        carbon=dict(npp_gC=residual),
        accounting=dict(wall=proof["wall"], process_cpu=proof["cpu"], peak_mib=proof["peak_mib"]),
    )


def audit(root, batch, dest):
    p, origin, expected = read(root, batch)
    records = {}
    dest.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(inv.pinned(batch / "deploy/kit-01/decks.zip", p["decks"]))) as z:
        for s, target in sorted(expected.items()):
            row = p["sites"][s]
            f = dest / (s + ".npz")
            if f.is_file():
                item = json.loads((dest / (s + ".json")).read_bytes())
                verify(
                    item["pin"] == row["reference"]["full_pin"]
                    and item["site"] == s
                    and item["daily"] == sha(f.read_bytes()),
                    "reuse native",
                )
                with np.load(f, allow_pickle=False) as h:
                    x = h["data"]
            else:
                raw = z.read(s + ".def")
                if s in origin:
                    x, item = long(root, s, p, origin, raw)
                else:
                    x, item = seven(root, s, row, raw)
                np.testing.assert_allclose(oracle.year_means(x), target, atol=1.0e-10, rtol=0)
                with f.open("xb") as h:
                    np.savez_compressed(h, data=x)
                item.update(
                    site=s,
                    pin=row["reference"]["full_pin"],
                    platform=row["reference"]["platform"],
                    daily=sha(f.read_bytes()),
                    role=row["isolation"],
                )
                resume.write(dest / (s + ".json"), item)
            np.testing.assert_allclose(oracle.year_means(x), target, atol=1.0e-10, rtol=0)
            records[s] = dict(
                meta=sha((dest / (s + ".json")).read_bytes()),
                daily=item["daily"],
                accounting=item["accounting"],
                pin=item["pin"],
                platform=item["platform"],
                schema=item["schema"],
                negative_days=int((x[:, 0] < 0).sum()),
                zero_days=int((x[:, 0] == 0).sum()),
                role=row["isolation"],
                native=item["carbon"],
            )
            if len(records) % 10 == 0:
                print("read", len(records), s, flush=True)
    verify(len(records) == 65, "incomplete")
    print("reference receipt", resume.write(dest / "index.json", records))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "batch", "destination"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    audit(a.root, a.batch, a.destination)
