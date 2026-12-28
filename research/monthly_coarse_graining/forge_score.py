"""Score predeclared D10 endpoints separately from forecast generation and historical D9."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import atlas_data, atlas_plan, atlas_score, compact_package, joint_scores, large_eval_core, large_eval_report
from . import forge_checkpoint as ck
from . import forge_eval as ev
from . import forge_pool as spec
from . import forge_runtime as runtime
from . import teacher50_store as store
from .delivery_capture import verify

ENDPOINTS = ("m96-P", "intraday-P", "m96-J", "intraday-J")
HISTORIC = "D9-007"
PAIRS = ((0, 1), (2, 3), (0, 2), (1, 3))
KEYS = ("mae", "bias", "late_mae", "end_abs", "end_bias", "net5_mae", "net5_bias", "late_net_abs", "late_net_bias")


def references(root):
    atlas_plan.registered()
    key = "scores/D9-007-01"
    old, pin = store.sealed(root / atlas_data.OUT / key, spec.history()["pins"][key])
    verify(
        old["physics"] == spec.PHYSICS
        and old["split"] == atlas_plan.SPLIT_SHA
        and set(old["rows"]) == set(atlas_plan.DEV)
        and old["models"][-1]["release"] == spec.FINAL
        and old["source"] == spec.source(*atlas_score.SOURCES),
        "unmatched historical development panel",
    )
    for r in old["rows"].values():
        r["models"] = {HISTORIC: r["models"][HISTORIC]}
    return old["rows"], pin


def read_model(root, rows, name, dataset):
    arm, stage = name.split("-")
    base = ev.home(root, arm, stage)
    model, pin = store.sealed(base)
    fit, release = store.sealed(ck.home(root, arm, stage))
    b = model["binding"]
    verify(
        b
        == dict(
            arm=arm,
            stage=stage,
            protocol=spec.PROTOCOL,
            dataset=dataset,
            endpoint=release,
            source=spec.source(*runtime.METHOD, *ev.SOURCES),
            split=atlas_plan.SPLIT_SHA,
        )
        and fit["config"]["dataset"] == dataset
        and not fit["pilot"]
        and set(model["sites"]) == set(rows),
        "mixed endpoint",
    )
    for s, token in model["sites"].items():
        ref = rows[s]
        station = base / s
        r, _ = store.sealed(station, token)
        verify(r["binding"] == b and r["site"] == s and r["soil"] == ref["soil"], "different station")
        m = ref["models"][name] = {}
        if "weather" in ref:
            verify(r["no_weather"] == ref["weather"]["failure"] and not r["modes"], "forcing availability")
            m.update({k: dict(reason="no weather") for k in ev.MODES})
            continue
        verify(r["inputs"] == ref["inputs"] and r["parameters"] == ref["params"], "different origin or parameters")
        for mode in ev.MODES:
            item = r["modes"][mode]
            call = item["call"]
            ok = large_eval_report.validate_call(call, "full", mode, r["parameters"])
            verify(ok == ("digest" in item), "unverified forecast")
            v = m[mode] = dict(wall=call["call"]["wall_s"])
            if not ok:
                v.update(reason=call["reason"], first=call.get("first_failure_clock"))
                continue
            a = compact_package.read_npz(station / (mode + ".npz"), item["digest"])
            large_eval_report.observations(a["obs"], call)
            np.testing.assert_array_equal(a["annual"], large_eval_core.annual(a["obs"]))
            v.update(annual=a["annual"].tolist(), negative_days=call["negative_days"], closure=call["closure"])
        if "annual" in m["strict"] and "annual" in m["signed"]:
            verify(m["signed"]["negative_days"] == 0, "strict and signed disagree on sign")
            np.testing.assert_allclose(m["strict"]["annual"], m["signed"]["annual"], rtol=0, atol=1e-8)
    return pin


def errors(actual, estimated):
    x, y = np.asarray(actual), np.asarray(estimated)
    result = atlas_score.pair(x, y)
    delta = np.vstack((np.zeros((1, 2)), y[:, :2] - x[:, :2]))
    five = delta[5:] - delta[:-5]
    for j, key in enumerate(joint_scores.STOCK):
        result["net5_bias_" + key] = float(np.mean(five[:, j]))
        np.testing.assert_allclose(np.mean(abs(five[:, j])), result["net5_mae_" + key], rtol=0, atol=1e-12)
    return result


def panel(rows, names, ref, mode):
    ids = [s for s, r in rows.items() if "annual" in r[ref]]
    pred = {n: {s: r["models"][n][mode] for s, r in rows.items()} for n in names}
    matched = {
        n: {s: errors(rows[s][ref]["annual"], x[s]["annual"]) for s in ids if "annual" in x[s]} for n, x in pred.items()
    }
    common = [s for s in ids if all(s in y for y in matched.values())]
    result = dict(common=common, total=len(rows), reference=len(ids), models={}, contrasts={})
    for n, values in matched.items():
        all_good = [v for v in pred[n].values() if "annual" in v]
        result["models"][n] = dict(
            success=len(all_good),
            paired=len(values),
            signed_sites=sum(v["negative_days"] > 0 for v in all_good),
            own=atlas_score.mean(list(values.values())),
            joint=atlas_score.mean([values[s] for s in common]),
            median_s=float(np.median([v["wall"] for v in all_good])) if all_good else None,
        )
    return result, matched


def tables(rows):
    groups, by_station, stats, changes = {}, [], [], []
    for ref in atlas_score.REFERENCES:
        for mode in ev.MODES:
            for scope, names in (("D10", ENDPOINTS), ("history", (*ENDPOINTS, HISTORIC))):
                group, data = panel(rows, names, ref, mode)
                groups[f"{scope}/{ref}/{mode}"] = group
                for n in names:
                    point = group["models"][n]
                    stats.append(
                        dict(
                            scope=scope,
                            reference=ref,
                            mode=mode,
                            model=n,
                            total=len(rows),
                            refs=group["reference"],
                            success=point["success"],
                            own_pairs=point["paired"],
                            common=len(group["common"]),
                            median_s=point["median_s"],
                            **point["joint"],
                        )
                    )
                if scope == "D10":
                    for i, j in PAIRS:
                        old, new = names[i], names[j]
                        paired = [{s: data[n][s] for s in group["common"]} for n in (old, new)]
                        diff = atlas_score.contrast(*paired)
                        group["contrasts"][old + "_to_" + new] = diff
                        for field, item in diff.items():
                            changes.append(
                                dict(
                                    reference=ref,
                                    mode=mode,
                                    before=old,
                                    after=new,
                                    metric=field,
                                    common=len(group["common"]),
                                    **item,
                                )
                            )
                else:
                    for s, r in rows.items():
                        for n in names:
                            y = r["models"][n][mode]
                            by_station.append(
                                dict(
                                    reference=ref,
                                    mode=mode,
                                    model=n,
                                    site=s,
                                    soil=r["soil"],
                                    block=",".join(map(str, r["block"])),
                                    common_history=int(s in group["common"]),
                                    common_D10=int(s in groups[f"D10/{ref}/{mode}"]["common"]),
                                    missing=r[ref].get("reason", ""),
                                    rejection=y.get("reason", ""),
                                    first_clock=y.get("first", ""),
                                    negative_days=y.get("negative_days", ""),
                                    **data[n].get(s, {}),
                                )
                            )
    return groups, {"metrics": stats, "changes": changes, "stations": by_station}


def tsv(path, rows):
    names = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("x", newline="", encoding="utf8") as stream:
        w = csv.DictWriter(stream, names, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return spec.digest(path)


def run(a):
    spec.catalog(a.root, a.dataset)
    rows, baseline = references(a.root)
    inputs = {name: read_model(a.root, rows, name, a.dataset) for name in ENDPOINTS}
    summary, files = tables(rows)
    d = a.root / spec.OUT / "scores"
    d.mkdir()
    outputs = {k: tsv(d / (k + ".tsv"), v) for k, v in files.items()}
    r = dict(
        dataset=a.dataset,
        protocol=spec.PROTOCOL,
        history=baseline,
        inputs=inputs,
        summary=summary,
        tables=outputs,
        source=spec.source("forge_score", "atlas_score", "joint_scores"),
    )
    print("sealed", store.seal(d, r), flush=True)
    for k, g in summary.items():
        print(k, g["total"], g["reference"], len(g["common"]), [v["success"] for v in g["models"].values()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    run(parser.parse_args())
