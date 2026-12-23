"""Verify D1's saved trajectories, training histories and provenance without refitting."""

import json

import numpy as np

from . import bridge_origin_data as data
from . import bridge_origin_eval as ev
from . import bridge_origin_fit as fit
from . import bridge_origin_teacher as t
from . import compact_package as pkg
from . import daily_labels
from .delivery_capture import sha, verify


def training_rows(group, stage, r):
    """Weight the 15 trajectories equally even when the last batch is a singleton."""
    schedule = fit.schedule(data.Dataset, stage)
    contract = r["contract"]
    verify(
        contract["schedule"] == sha(json.dumps(schedule).encode())
        and contract["seed"] == 43
        and contract["batch"] == 2
        and contract["emphasis"] == 1
        and contract["rate"] == fit.pilot.RATE[stage]
        and r["arms"] == list(data.ARMS),
        "optimization contract",
    )
    years = 6 if stage == "conditional" else 1986 - data.START[group]
    verify(r["days"] == 365 * years and tuple(r["roster"]["sites"]) == data.SITES, "training dimensions")
    for row in r["roster"]["sites"].values():
        verify(
            row["first"] == data.CLOCK[group] + 48
            and row["last"] == data.CLOCK[group] + 17520 * years
            and row["last"] <= t.CUTOFF
            and tuple(row["labels"]) == data.ARMS,
            "leakage",
        )
    rows = []
    for i, ((epoch, batch), entry) in enumerate(zip(schedule, r["history"], strict=True), 1):
        verify(
            i == entry["step"]
            and epoch == entry["epoch"]
            and [tuple(e["key"]) for e in entry["examples"]] == batch
            and np.isfinite([entry["loss"], entry["norm"], entry["update"]]).all()
            and entry["norm"] >= 0
            and entry["update"] >= 0,
            "actual update",
        )
    for epoch in range(1, fit.EPOCHS[stage] + 1):
        updates = [h for h in r["history"] if h["epoch"] == epoch]
        ex = [e for h in updates for e in h["examples"]]
        terms = np.asarray([e["parts"] for e in ex])
        stats = np.asarray([e["stats"] for e in ex])
        verify(len(ex) == 15 and np.isfinite(terms).all() and np.isfinite(stats).all(), "epoch samples")
        joint = stage == "joint"
        verify(terms.shape[1] == (15 if joint else 10) and stats.shape[1] == (9 if joint else 2), "loss readout")
        water = terms[:, -10:].mean(1)
        carbon = terms[:, :5].mean(1) if joint else np.zeros(len(terms))
        np.testing.assert_allclose([e["loss"] for e in ex], water + carbon, atol=1e-11, rtol=1e-11)
        if joint:
            verify(stats[:, -2].max() < 1e-8, "training carbon balance")
        rows.append(
            dict(
                group=group,
                stage=stage,
                epoch=epoch,
                years=years,
                updates=len(updates),
                trajectories=len(ex),
                loss=float((water + carbon).mean()),
                boundary=float(water.mean()),
                carbon=float(carbon.mean()) if joint else None,
                stock=float(terms[:, 3].mean()) if joint else None,
                end_stock=float(terms[:, 4].mean()) if joint else None,
                negative_days=int(stats[:, -1].sum()) if joint else None,
                max_residual=float(stats[:, -2].max()) if joint else None,
                max_grad=max(h["norm"] for h in updates),
                clipped=sum(h["norm"] > 1 for h in updates),
                min_update=min(h["update"] for h in updates),
                wall_s=sum(h["wall_s"] for h in updates),
                cpu_s=sum(h["cpu_s"] for h in updates),
            )
        )
    return rows


def check_training(root, ident, tables):
    import jax

    from . import rooted_boundary

    out = root / t.OUT
    evidence = {}
    for group in data.START:
        d = out / group
        prior, receipt = fit.sealed(d / "check01", group, "check")
        entry = evidence[group] = dict(check=receipt, checks=prior["checks"])
        tables["cost"].append(cost(prior, group, "check"))
        info = data.manifest(root, group)
        for stage in fit.EPOCHS:
            folder = d / (stage + "01")
            r, digest = fit.sealed(folder, group, stage)
            verify(r["runtime"] == ident and r["experiment"]["previous"] == receipt, "fit environment or lineage")
            for site, row in r["roster"]["sites"].items():
                before = prior["roster"]["sites"][site]
                path, h, _ = data.label_info(root, site, group, info[site])
                verify(
                    h == row["report"] and all(row[k] == before[k] for k in ("report", "labels", "case", "first")),
                    "lineage",
                )
                if stage == "conditional":
                    for arm, expected in row["labels"].items():
                        t.verified(path / (arm + ".npz"), expected)
            tables["training"].extend(training_rows(group, stage, r))
            tables["cost"].append(cost(r, group, stage))
            start, scales, _ = rooted_boundary.load_fit(folder, 0)
            p, norm, stamp = fit.weights(folder, group, stage)
            jax.tree.map(np.testing.assert_array_equal, norm, scales)
            if stage == "conditional":
                jax.tree.map(np.testing.assert_array_equal, start, rooted_boundary.initialize(**data.NET))
                previous_weights = (p, norm)
            else:
                jax.tree.map(np.testing.assert_array_equal, (start, scales), previous_weights)
                verify(entry["conditional"] == r["starting"], "wrong pretrained model")
            entry[stage] = stamp
            prior, receipt = r, digest
    return evidence


def cost(r, label, stage):
    return dict(
        label=label,
        stage=stage,
        git=r["git"],
        cpu=r["cpu"],
        wall_s=r["wall_s"],
        cpu_s=r["cpu_s"],
        peak_mib=r["peak_mib"],
        command=json.dumps(r["command"]),
    )


def teachers(root, ident, tables):
    stamps = {}
    for site in data.SITES:
        row = stamps[site] = {}
        for kind in ("train", "response"):
            folder = root / t.OUT / site[:3] / (kind + "01")
            r, digest = ev.history.sealed(folder)
            arms, years = t.arm_spec(kind)
            verify(
                r["runtime"] == ident
                and r["years"] == years
                and tuple(r["arms"]) == arms
                and r["inputs"] == t.locked(site)["inputs"]
                and r["protocol"] == t.PROTOCOL,
                "teacher evidence",
            )
            row[kind] = digest
            tables["cost"].append(cost(r, site, kind))
            base = np.asarray(r["params"])
            for k in arms:
                a = r["arms"][k]
                np.testing.assert_array_equal(a["parameters"], base * daily_labels.ARMS[k])
                verify(
                    a["first_control"]["fields"] == 78
                    and a["first_control"]["max_abs"] <= 1e-8
                    and a["audit"]["last_clock"] == years * 17520
                    and a["audit"]["days"] == 365 * years,
                    "first step or horizon",
                )
                verify(
                    a["audit"]["closure"]["live_gC"] < 1e-8 and a["audit"]["closure"]["npp_gC"] < 1e-8,
                    "teacher closure",
                )
                if k == "base":
                    verify(a["prefix_control"]["max_abs"] <= 1e-8, "changed physics")
                tables["teachers"].append(
                    dict(
                        site=site,
                        kind=kind,
                        arm=k,
                        years=years,
                        first=a["first_control"]["max_abs"],
                        prefix=a.get("prefix_control", {}).get("max_abs"),
                        steps_s=a["simulate_s"],
                        size=a["size"],
                        sha=a["sha"],
                        **a["audit"]["closure"],
                    )
                )
    return stamps


def result(folder, row, label):
    """Read each attempt as recorded. A failed strict forecast has no daily values."""
    verify(label == ev.name(*(row[k] for k in ("site", "mode", "origin", "years", "arm"))), "attempt metadata")
    params = t.locked(row["site"])["params"]
    np.testing.assert_array_equal(
        row["parameters"], np.asarray([params[k] for k in ev.compact_run.PARAMS]) * daily_labels.ARMS[row["arm"]]
    )
    path = folder / (label + ".npz")
    if row["status"] == "failed":
        verify(row["error"] and "daily" not in row and not path.exists(), "failed attempt was filled")
        return None
    verify(row["status"] == "ok", "attempt status")
    z = pkg.read_npz(path, row["daily"])
    end = pkg.read_npz(folder / (label + "-end.npz"), row["final"])
    n = row["years"] * 365
    np.testing.assert_array_equal(z["clock"], data.CLOCK[row["origin"]] + 48 * np.arange(1, n + 1))
    verify(
        z["obs"].shape == (n, 6)
        and z["carbon.valid"].all()
        and np.isfinite(z["obs"]).all()
        and int(end["state.clock"]) == int(z["clock"][-1]) == row["audit"]["last_clock"]
        and max(row["audit"]["closure"].values()) < 1e-8,
        "trajectory",
    )
    expected = ev.history.stocks({"column.plant.carbon": end["state.plant.carbon"]})
    np.testing.assert_allclose(expected, z["obs"][-1, 2:4], atol=1e-10, rtol=0)
    verify(int((z["obs"][:, 0] < 0).sum()) == row["negative_days"], "signed record")
    return z
