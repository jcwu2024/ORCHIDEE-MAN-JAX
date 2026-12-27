"""Recompute the frozen D9 sensitivity tables from raw arrays. No simulation, fit or ranking."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import atlas_data as data
from . import atlas_eco as eco
from . import atlas_plan as plan
from . import atlas_response as response
from . import atlas_score as score
from . import atlas_switch as signals
from . import compact_package as pkg
from . import multisoil_common as common
from . import teacher50_store as store
from .delivery_capture import sha, verify

D7_PIN = "b1e4b2f0a5045e3c50cab0b05ca9eace728a7dd53df1fc07ba034b08621c12b3"
FIELDS = ("GPP", "NPP", "AGB", "BGB", "maintenance", "growth")


def entry(values, i, h, prefix=""):
    """Return actual two-sided increments and slopes per unit *relative* parameter."""
    a = {k: float(values[k][i]) for k in ("jvp", "central", "scaled")}
    a["base"] = float(values["base" if "base" in values else "forward"][i])
    if "left" in values:
        a.update(left=float(values["left"][i]), right=float(values["right"][i]))
        a["dminus"] = float(values["minus_change"][i]) if "minus_change" in values else -h * a["left"]
        a["dplus"] = float(values["plus_change"][i]) if "plus_change" in values else h * a["right"]
    a["own_within"] = int(a["scaled"] <= 1)
    verify(np.isfinite(list(a.values())).all(), "sensitivity fields")
    return {prefix + k: v for k, v in a.items()}


def compare(base, refs, h, **keys):
    """One row per response. Raw signs/ratios are descriptive, with no cross-model acceptance gate."""
    for i, field in enumerate(FIELDS):
        own = entry(base, i, h)
        for ref, values in refs.items():
            row = dict(**keys, field=field, h=h, **own, reference=ref)
            if values is not None:
                row.update(entry(values, i, h, "ref_"))
                for k in ("jvp", "central"):
                    x, y = own[k], row["ref_" + k]
                    row[k + "_delta"] = x - y
                    row[k + "_ratio"] = x / y if y else ""
                    row[k + "_sign"] = "zero" if not x or not y else "same" if (x > 0) == (y > 0) else "opposite"
            yield row


def cold_reference(root, m, c, sweep):
    """The original Compact cold receipt has all four axes, but no individual one-sided changes."""
    file = c["files"]["frozen"]
    f, _ = store.sealed((root / file["path"]).parent, file["sha256"])
    verify(
        f["site"] == c["site"] == eco.SITE
        and f["identity"] == c["identity"]
        and f["commit"] == m["frozen_code"]
        and f["inputs"] == c["files"]["input"]["sha256"]
        and f["physics"] == plan.meta.TREE
        and f["runtime"] == m["runtime"]
        and f["arm"] == "base"
        and (f["first_clock"], f["last_clock"]) == (1, 730 * 48)
        and f["parameters"] == m["params"]
        and f["values"] == c["params"]
        and f["scores"] == m["scores"]
        and f["prefix_days"][:2] == list(eco.END)
        and set(sweep) == set(c["focus"]) == set(m["params"][1:]),
        "four-direction cold prefixes",
    )
    extra = {}
    for h in eco.H:
        (probe,) = [x for x in f["probes"] if x["step"] == h]
        for k, day in enumerate(eco.END):
            for i, parameter in enumerate(m["params"]):
                jvp, fd = np.asarray(f["jvp"][i][k]), np.asarray(probe["difference"][i][k])
                values = dict(base=f["base"][k], jvp=jvp, central=fd)
                if i:
                    saved = sweep[parameter][str(h)][str(day)]
                    for name, x in values.items():
                        np.testing.assert_allclose(
                            x, saved["forward" if name == "base" else name], rtol=1e-12, atol=1e-12
                        )
                else:
                    values["scaled"] = abs(jvp - fd) / (1e-6 + 1e-4 * np.maximum(abs(jvp), abs(fd)))
                    extra[h, str(day)] = values
    return extra


def short(root, model, pin=None, run=1):
    path = root / data.OUT / "ecology" / f"{model['name']}-{run:02}"
    r, token = store.sealed(path, pin)
    verify(
        r["model"] == model
        and r["site"] == eco.SITE
        and r["inputs"] == eco.INPUT
        and r["spec"] == eco.SPEC
        and r["physics"] == plan.meta.TREE
        and r["source"] == common.scripts(eco.SOURCES)
        and r["checks"] == eco.CHECKS
        and r["h"] == list(eco.H),
        "short-window binding",
    )
    raw = pkg.read_npz(path / "daily.npz", r["daily"])
    m, c = eco.protocol(root, r["runtime"])
    verify(m["params"] == r["params"] and m["scores"] == r["scores"], "parameter and output order")
    for engine in eco.CHECKS:
        verify(r["references"][engine] == eco.reference(root, m, c, engine), "physical readback")
    cold = cold_reference(root, m, c, r["references"]["sweep"])
    rows = []
    controls = {}
    for mode in ("cold", "local"):
        first = int(mode == "local")
        base = raw[mode + "_base"]
        np.testing.assert_allclose(base, raw["cold_base"], rtol=0, atol=1e-10)
        refs = ("local", "native") if first else ("sweep",)
        for i, param in enumerate(m["params"]):
            key = mode + "_" + param
            rec = r["modes"][mode]["axes"][param]
            dy = raw[key + "_jvp"]
            vjp = raw[mode + "_reverse"][i]
            verify(
                base.shape == dy.shape == (28, 6)
                and vjp == rec["reverse_agb"]
                and dy[-1, 2] == rec["forward_agb"]
                and np.max(abs(raw[key + "_primal"] - base)) == rec["primal_max"],
                "short-window controls",
            )
            controls[key] = dict(primal=rec["primal_max"], transpose=float(abs(vjp - dy[-1, 2])))
            for h in eco.H:
                pair = raw[key + f"_{h:g}"]
                if first:
                    np.testing.assert_allclose(pair[:, 0], np.broadcast_to(base[0], (2, 6)), atol=1e-10, rtol=0)
                obs = eco.measure(base[first:], dy[first:], *pair[:, first:], h, bool(first))
                verify(obs == rec["steps"][str(h)], "short finite differences")
                for last, x in obs.items():
                    if param == "VCMAX25":
                        ref = {"none": None} if first else {"frozen_compact": cold[h, last]}
                    else:
                        ref = {name: r["references"][name][param][str(h)][last] for name in refs}
                    rows.extend(
                        compare(
                            x,
                            ref,
                            h,
                            model=model["name"],
                            case=mode,
                            site=eco.SITE,
                            parameter=param,
                            first=1 + first,
                            last=int(last),
                            measure="window",
                        )
                    )
    return rows, dict(
        pin=token, checks=controls, cpu_s=r["cpu_s"], wall_s=r["wall_s"], frozen=c["files"]["frozen"]["sha256"]
    )


def events(trace, report):
    """Recheck first observed switches on the saved subdaily rows, including sparse cold-start traces."""
    kept = trace["days"]
    np.testing.assert_array_equal(kept, report["kept"])

    def snapshot(label):
        row = {k.split("__", 1)[1]: v for k, v in trace.items() if k.startswith(label + "__")}
        np.testing.assert_array_equal(np.where(row["wet"] > 0, row["amount"], 0.0), row["moist"])
        return signals.switches(row["obs"], row)

    ref = snapshot("base")
    out = []
    for label, fields in report["switches"].items():
        check = signals.changes(ref, snapshot(label), 1)
        verify(fields.keys() == check.keys(), "diagnostic field list")
        for name, item in fields.items():
            observed = check[name]
            verify((observed["changes"] > 0) == (item["changes"] > 0), "retained first switch")
            if not item["changes"]:
                continue
            verify(
                int(kept[observed["day"] - 1]) == item["day"]
                and all(observed[k] == item[k] for k in ("slot", "layer", "original", "perturbed")),
                "first difference day and component",
            )
            if len(kept) == report["last"] - report["first"] + 1:
                verify(observed["changes"] == item["changes"], "dense trace count")
            out.append(dict(case=report["case"], perturbation=label, switch=name, **item))
    return out


def long_window(root, model, case, run=1):
    path = root / data.OUT / "response" / model["name"] / f"{case}-{run:02}"
    r, token = store.sealed(path)
    site, first, last = response.CASES[case]
    verify(
        r["model"] == model
        and r["case"] == case
        and (r["site"], r["first"], r["last"]) == (site, first, last)
        and r["index"] == response.INDEX[site]
        and r["study"] == response.CONFIG
        and r["aim"] == response.SLOPE
        and r["physics"] == plan.meta.TREE
        and r["protocol"] == plan.PROTOCOL
        and r["h"] == list(eco.H)
        and r["source"] == common.scripts(response.SOURCES),
        "response binding",
    )
    raw = pkg.read_npz(path / "daily.npz", r["daily"])
    trace = pkg.read_npz(path / "trace.npz", r["trace"])
    np.testing.assert_array_equal(raw["days"], np.arange(first, last + 1))
    dy, y = raw["jvp"], raw["base"]
    verify(
        y.shape == dy.shape == (last - first + 1, 6)
        and np.max(abs(raw["primal"] - y)) == r["primal_delta"]
        and abs(raw["vjp_agb"][1] - dy[-1, 2]) == r["agb_transpose_delta"]
        and np.max(abs(trace["recorded_jvp"] - dy)) == r["recording"]["jvp_max"],
        "nominal and transpose controls",
    )
    if first != 1:
        state = pkg.read_npz(path / "entry.npz", r["opening"]["pin"])
        verify(
            len(state) == len(r["opening"]["leaves"]) and np.max(abs(raw["uncut"] - y)) == r["uncut_delta"],
            "own-state replay",
        )
    controls = {k: r[k] for k in ("primal_delta", "agb_transpose_delta", "recording", "cpu_s", "wall_s")}
    controls.update(pin=token, uncut=r.get("uncut_delta"), first_over={}, days_over={})
    refs = r.get("references", {})
    if site == eco.SITE:
        m, c = eco.protocol(root, r["runtime"])
        expected = ("sweep",) if first == 1 else ("january", "reference")
        verify(refs == {k: response.physical(root, m, c, k) for k in expected}, "long physical readback")
    else:
        verify(not refs, "no physical slopes at dry site")
        t, g = (np.asarray(r[k]) for k in ("teacher_supply_steps", "supply_steps"))
        verify(t.shape == g.shape == (27,) and t[12] == 0 and t[13] >= 12, "dry selection")
        np.testing.assert_array_equal((trace["base__supply"] > 1e-8).sum(1), g)
        controls.update(supply_steps=g.tolist(), teacher_steps=t.tolist())
    rows = []
    for h in eco.H:
        stat = signals.summarize(y, dy, raw[f"{-h:+g}"], raw[f"{h:+g}"], h, first)
        verify(stat == r["steps"][str(h)], "replayed daily response")
        controls["first_over"][str(h)] = stat["first_over"]
        controls["days_over"][str(h)] = stat["days_over"]
        for key in ("window", *stat["checkpoints"]):
            win = key == "window"

            def select(d):
                return d["window"] if win else d["checkpoints"][key]

            values = {k: select(v["steps"][str(h)]) for k, v in refs.items()}
            rows.extend(
                compare(
                    select(stat),
                    values or {"none": None},
                    h,
                    model=model["name"],
                    case=case,
                    site=site,
                    parameter=response.SLOPE,
                    first=first,
                    last=last if win else int(key),
                    measure="window" if win else "day",
                )
            )
    return rows, events(trace, r), controls


def table(path, rows, default=()):
    with path.open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)) or list(default),
            delimiter="\t",
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)
    return sha(path.read_bytes())


def run(a):
    data.active(a.root)
    home = a.root / data.OUT
    fit, pin = store.sealed(eco.roll.fit.folder(a.root, a.epoch, a.attempt), a.pin)
    verify(fit["source"] == common.scripts(eco.roll.fit.SOURCES) and fit["epoch"] == a.epoch, "frozen network")
    model = dict(
        name=eco.roll.name(a.epoch),
        release=pin,
        epoch=a.epoch,
        attempt=a.attempt,
        network=fit["last"]["network"],
        updates=fit["total_updates"],
    )
    old, d7 = short(a.root, score.D7, D7_PIN)
    new, d9 = short(a.root, model, run=a.run)
    checks, observations, switches = {}, [], []
    for case in response.CASES:
        rows, changes, stamp = long_window(a.root, model, case, a.run)
        checks[case] = stamp
        observations.extend(rows)
        switches.extend(changes)
    folder = home / "sensitivity" / f"{model['name']}-{a.version:02}"
    folder.mkdir(parents=True, exist_ok=False)
    event_columns = (
        "case",
        "perturbation",
        "switch",
        "changes",
        "day",
        "slot",
        "clock",
        "layer",
        "original",
        "perturbed",
    )
    files = {
        k: table(folder / (k + ".tsv"), v, event_columns)
        for k, v in (("short", old + new), ("windows", observations), ("events", switches))
    }
    print(
        folder,
        store.seal(
            folder,
            dict(
                model=model,
                short=dict(D7C=d7, D9=d9),
                windows=checks,
                physics=plan.meta.TREE,
                protocol=plan.PROTOCOL,
                study=response.CONFIG,
                files=files,
                source=sha(Path(__file__).read_bytes()),
            ),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--version", type=int, default=1)
    run(parser.parse_args())
