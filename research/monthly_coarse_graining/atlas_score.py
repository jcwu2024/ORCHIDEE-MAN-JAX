"""Score frozen D9 endpoints only on the declared development blocks.

Two reference populations, two entry rules, per-model and common denominators.
None of the functions here is imported by training or by the data scheduler.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import atlas_audit as audit
from . import atlas_data as data
from . import atlas_eval as roll
from . import atlas_plan as plan
from . import atlas_publish as publish
from . import atlas_remote as remote
from . import atlas_solar as solar
from . import compact_package as pkg
from . import joint_scores as scoring
from . import large_eval_core as core
from . import large_eval_report as controls
from . import multisoil_common as common
from . import multisoil_input as inputs
from . import multisoil_physical as physical
from . import teacher50_store as store
from .delivery_capture import sha, verify

MODES = ("strict", "signed")
REFERENCES = ("compact", "native")
D4 = dict(
    name="D4",
    release=dict(model="M96", step=1404, package="1e23928ab60962e59e6b761f33f82e22be319684d2ca0109c24855d1f144e5ed"),
)
D7 = dict(
    name="D7C",
    release=dict(
        model="C",
        step=280,
        release=roll.D7C,
        checkpoint="e5323ac43ebb35bcbf0b6876ec32979d6eb5f2ec5e86f460cf60dc0a8d0b1d62",
        network="7bc9421d5d189b8f394a4a3790b261458bb92893ced6df98e6ddc43963342b3d",
    ),
)
SOURCES = tuple(
    dict.fromkeys(
        (
            *roll.SOURCES,
            "atlas_solar",
            "atlas_audit",
            "atlas_return",
            "atlas_score",
            "joint_scores",
            "large_eval_report",
        )
    )
)


def failed(folder, s, k):
    raw = (folder / "failure.json").read_bytes()
    r = json.loads(raw)
    verify(
        r["site"] == s and r["stage"] == k and r["plan"] == plan.PROTOCOL and not (folder / "complete.json").exists(),
        "documented failure",
    )
    return dict(reason=r["reason"], failure=sha(raw))


def references(root, s, records):
    verify(s in plan.DEV, "development references only")
    home = root / data.OUT
    path = home / "sites" / s
    info = dict(soil=plan.SITES[s], block=[int(plan.ROWS[s][k]) for k in ("block_lon_index", "block_lat_index")])
    if not (path / "input-01/complete.json").is_file():
        info["weather"] = failed(path / "input-01", s, "input")
        info.update(compact=dict(reason="no weather"), native=dict(reason="no weather"))
        return info, None
    w, token = common.verified(path / "input-01", s, "input")
    publish.input_version(w)
    data.original(root, s, w, w["runtime"], records)
    info.update(inputs=token, params=w["paper"]["parameter_readback"])
    cp = path / "physical-01"
    if (cp / "complete.json").is_file():
        row, pin, daily, _ = physical.load(cp, s, token)
        verify(row["runtime"] == w["runtime"] and row["source"] == common.scripts(physical.SOURCES), "compact version")
        obs = physical.cold.ledger(daily, w["seed_gC"])[:, :6]
        controls.observations(obs)
        info["compact"] = dict(pin=pin, annual=core.annual(obs).tolist())
    else:
        info["compact"] = failed(cp, s, "physical")
    if s not in remote.DEV:
        info["native"] = dict(reason="not sampled")
    else:
        tag = f"native-{remote.SITES.index(s):02}"
        if (home / "checks" / tag / "complete.json").is_file():
            a, pin = audit.reviewed(home, s)
            verify(a["role"] == "dev" and a["inputs"] == token and a["njsc"] == plan.SITES[s], "native inputs")
            if solar.compatible(a):
                info["native"] = dict(
                    pin=pin, run=a["native"], annual=a["annual"], compact_alert=a.get("comparison", {}).get("alert")
                )
            else:
                info["native"] = dict(reason=a["compatibility"], pin=pin)
        else:
            verify(not (home / "remote" / (tag + ".checked.json")).exists(), "finish audit " + tag)
            info["native"] = dict(reason="no verified full return", tag=tag)
    return info, w["runtime"]


def read_model(root, s, ref, model, runtime):
    path = roll.release(root, model["name"], s)
    row, pin = store.sealed(path)
    verify(
        row["protocol"] == plan.PROTOCOL
        and row["source"] == common.scripts(roll.SOURCES)
        and row["model"] == model
        and row["site"] == s
        and row["njsc"] == ref["soil"]
        and row["columns"] == list(roll.ev.COLUMNS)
        and row["split"] == plan.SPLIT_SHA
        and row["physics"] == plan.meta.TREE,
        "forecast binding",
    )
    out = dict(pin=pin, elapsed=row["wall_s"], cpu=row["cpu_s"])
    if runtime is None:
        verify(row["no_weather"] == ref["weather"]["failure"] and not row["modes"], "no weather")
        return dict(out, **{k: dict(reason="no weather") for k in MODES})
    verify(
        row["runtime"] == runtime
        and set(row["modes"]) == set(MODES)
        and row["inputs"] == ref["inputs"]
        and row["params"] == ref["params"],
        "identical local input",
    )
    for mode in MODES:
        record = row["modes"][mode]
        call = record["call"]
        ok = controls.validate_call(call, "full", mode, row["params"])
        verify(ok == ("digest" in record), "missing prediction or retained invalid result")
        result = out[mode] = dict(wall=call["call"]["wall_s"], cpu=call["call"]["cpu_s"])
        if not ok:
            result.update(
                reason=call["reason"], first=call.get("first_failure_clock"), gpp=call.get("first_invalid_carbon_gpp")
            )
            continue
        vals = pkg.read_npz(path / (mode + ".npz"), record["digest"])
        verify(set(vals) == {"obs", "annual"}, "model fields")
        controls.observations(vals["obs"], call)
        np.testing.assert_array_equal(vals["annual"], core.annual(vals["obs"]))
        result.update(annual=vals["annual"].tolist(), negative_days=call["negative_days"])
    return out


def pair(ref, y):
    a, b = np.asarray(ref), np.asarray(y)
    v = scoring.metrics(a, b)
    return {k: float(x) for k, x in v.items()}


def mean(rows):
    if not rows:
        return {}
    verify(all(set(x) == set(rows[0]) for x in rows), "score columns")
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def contrast(old, new):
    verify(set(old) == set(new), "contrast denominator")
    out = {}
    for field in scoring.METRICS:
        for stock in scoring.STOCK:
            key = field + "_" + stock
            dif = np.array([new[s][key] - old[s][key] for s in old])
            if len(dif):
                out[key] = dict(
                    delta=float(dif.mean()),
                    improved=int((dif < 0).sum()),
                    tied=int((dif == 0).sum()),
                    worse=int((dif > 0).sum()),
                    median=float(np.median(dif)),
                )
    return out


def group(rows, names, reference, mode):
    refs = [s for s, r in rows.items() if "annual" in r[reference]]
    out = dict(
        total=len(rows),
        with_reference=len(refs),
        unavailable=dict(Counter(x[reference]["reason"] for x in rows.values() if "annual" not in x[reference])),
        models={},
        contrasts={},
    )
    matched = {}
    for name in names:
        values = {s: x["models"][name][mode] for s, x in rows.items()}
        available = [s for s, v in values.items() if "annual" in v]
        errors = matched[name] = {
            s: pair(rows[s][reference]["annual"], values[s]["annual"]) for s in refs if s in available
        }
        out["models"][name] = dict(
            success=len(available),
            failed=dict(Counter(x["reason"] for x in values.values() if "annual" not in x)),
            paired=len(errors),
            own=mean(list(errors.values())),
            signed_gpp_sites=sum(values[s]["negative_days"] > 0 for s in available),
            mean_wall_s=float(np.mean([values[s]["wall"] for s in available])) if available else None,
        )
    common_sites = [s for s in refs if all(s in y for y in matched.values())]
    out["common"] = common_sites
    out["common_soil"] = dict(Counter(rows[s]["soil"] for s in common_sites))
    both = {}
    for name in names:
        both[name] = {s: matched[name][s] for s in common_sites}
        out["models"][name]["joint"] = mean(list(both[name].values()))
        out["models"][name]["joint_soil"] = {
            i: mean([x for s, x in both[name].items() if rows[s]["soil"] == i]) for i in out["common_soil"]
        }
        if name != names[-1]:
            continue
        for base in names[:-1]:
            out["contrasts"][base] = contrast(both[base], both[name])
    return out, matched


def rows_for_table(rows, names):
    summary = {}
    station = []
    for key in REFERENCES:
        summary[key] = {}
        for mode in MODES:
            item, matched = group(rows, names, key, mode)
            summary[key][mode] = item
            for name, values in matched.items():
                for s, row in rows.items():
                    forecast = row["models"][name][mode]
                    station.append(
                        dict(
                            reference=key,
                            mode=mode,
                            model=name,
                            site=s,
                            soil=row["soil"],
                            common=int(s in item["common"]),
                            no_reference=row[key].get("reason", ""),
                            rejection=forecast.get("reason", ""),
                            negative_days=forecast.get("negative_days", ""),
                            **values.get(s, {}),
                        )
                    )
    return summary, station


def run(a):
    data.active(a.root)
    verify(a.epoch > 0 and a.pin and len(plan.DEV) == 68, "full development set")
    fit, _ = store.sealed(roll.fit.folder(a.root, a.epoch, a.attempt), a.pin)
    verify(fit["source"] == common.scripts(roll.fit.SOURCES) and fit["epoch"] == a.epoch, "endpoint")
    last = dict(
        name=roll.name(a.epoch),
        release=a.pin,
        epoch=a.epoch,
        attempt=a.attempt,
        network=fit["last"]["network"],
        updates=fit["total_updates"],
    )
    models = [D4, D7, last]
    records, _ = inputs.checked_files(a.root)
    rows = {}
    for s in plan.DEV:
        item, runtime = references(a.root, s, records)
        item["models"] = {model["name"]: read_model(a.root, s, item, model, runtime) for model in models}
        rows[s] = item
    names = [m["name"] for m in models]
    report, table = rows_for_table(rows, names)
    folder = a.root / data.OUT / "scores" / f"{last['name']}-{a.run:02}"
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "sites.tsv"
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in table for k in row)), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(table)
    pin = store.seal(
        folder,
        dict(
            protocol=plan.PROTOCOL,
            split=plan.SPLIT_SHA,
            physics=plan.meta.TREE,
            models=models,
            columns=roll.ev.COLUMNS,
            source=common.scripts(SOURCES),
            report=report,
            rows=rows,
            table=sha(path.read_bytes()),
        ),
    )
    for which, ref in report.items():
        for mode, g in ref.items():
            print(
                which,
                mode,
                g["total"],
                g["with_reference"],
                len(g["common"]),
                [v["success"] for v in g["models"].values()],
            )
    print(folder, pin)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--epoch", type=int, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--run", type=int, default=1)
    run(p.parse_args())
