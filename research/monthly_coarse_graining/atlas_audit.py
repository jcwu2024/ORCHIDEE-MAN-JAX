"""Compare Linux native daily data with Windows inputs and outputs. No label mixing or runtime unpickling."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import atlas_data as data
from . import atlas_plan as plan
from . import atlas_remote as remote
from . import atlas_return as receipts
from . import atlas_solar as solar
from . import large_eval_core as core
from . import multisoil_common as common
from . import multisoil_physical as physical
from . import teacher50_store as store
from .delivery_capture import verify


def compare(ref, alt):
    verify(
        ref.shape == alt.shape == (18250, 6) and np.isfinite(ref).all() and np.isfinite(alt).all(), "six daily series"
    )
    gap = alt - ref
    d = np.vstack((np.zeros((1, 2)), gap[364::365, 2:4]))
    stocks = dict(
        max_daily=abs(gap[:, 2:4]).max(0),
        max_annual=abs(d).max(0),
        max_change=abs(np.diff(d, axis=0)).max(0),
        max_net5=abs(d[5:] - d[:-5]).max(0),
        net15=abs(d[50] - d[35]),
    )
    signs = np.sign(ref[:, 0]) != np.sign(alt[:, 0])
    annual_flux = abs(gap[:, [0, 1, 4, 5]]).reshape(50, 365, 4).sum(1).max(0)
    daily = abs(gap).max(0)
    alert = max(map(np.max, stocks.values())) > 0.001 or daily.max() > 0.001 or annual_flux.max() > 0.05 or signs.any()
    days = np.flatnonzero((abs(gap) > 1e-8).any(axis=1) | signs)
    return dict(
        alert=bool(alert),
        max_by_field=daily.tolist(),
        max_annual_absflux=annual_flux.tolist(),
        sign_days=int(signs.sum()),
        beyond_1e8_days=int(len(days)),
        first_different=int(days[0]) + 1 if len(days) else None,
        **{k: v.tolist() for k, v in stocks.items()},
        end_bias=d[-1].tolist(),
    )


def check(root, ix):
    data.active(root)
    verify(0 <= ix < len(remote.SITES), "registered sample only")
    s = remote.SITES[ix]
    tag = f"native-{ix:02}"
    home = root / data.OUT
    folder = home / "remote" / tag
    marker = json.loads(folder.with_suffix(".checked.json").read_bytes())
    r, pin, m = receipts.identity(root, folder)
    verify(
        marker["site"] == r["site"] == s and marker["run"] == pin and marker["days"] == (18250 if ix else 730),
        "transfer identity",
    )
    source, years = receipts.trajectory(folder, r, m)
    if not ix:
        # This is a two-platform, full/ full check, not a new training comparison.
        base = root / plan.meta.BASE / "expand_837c9fb5" / "sites" / s
        weather = base / "input-01"
        row, token = data.index(root, s)
        w, _ = store.sealed(weather, row["pins"]["inputs"])
        bridge = receipts.bridge(root, years, source)
        verify(bridge == marker["control"], "cross-platform bridge")
        checks = solar.compare(home, s, weather, w, years)
        verify(solar.compatible(checks), "unexplained platform forcing difference")
        directory = home / "checks" / tag
        directory.mkdir(parents=True, exist_ok=False)
        digest = store.seal(
            directory,
            dict(
                site=s,
                tag=tag,
                index=token,
                native=pin,
                protocol=plan.PROTOCOL,
                physics=plan.meta.TREE,
                control=bridge,
                source=common.scripts(("atlas_audit", "atlas_return", "atlas_solar")),
                **checks,
            ),
        )
        print(tag, s, checks["compatibility"], checks["solar"]["max_swdown_W_m2"], digest, flush=True)
        return
    ref = source[:, :6]
    which = "train" if s in plan.TRAIN else "dev"
    out = dict(
        site=s,
        role=which,
        njsc=plan.SITES[s],
        protocol=plan.PROTOCOL,
        physics=plan.meta.TREE,
        native=pin,
        tag=tag,
        annual=core.annual(ref).tolist(),
        compatibility="pending",
        platform="Linux CPU",
        source=common.scripts(("atlas_audit", "atlas_return", "atlas_solar")),
    )
    station = home / "sites" / s
    weather = station / "input-01"
    row = None
    if which == "train" and (station / "index-01/complete.json").exists():
        row, out["index"] = data.index(root, s)
        if row["provider"] in (plan.meta.D2, plan.meta.D3):
            weather = data.legacy_paths(root, s)[0]
        elif row["provider"] != plan.NAME:
            weather = root / plan.meta.BASE / row["provider"] / "sites" / s / "input-01"
    if (weather / "complete.json").exists():
        w, token = store.sealed(weather, row["pins"]["inputs"] if row else None)
        plan.meta.paper(w, s)
        p = receipts.papers(root, s)
        verify(all(w["paper"][k] == p[k] for k in p if k not in ("original", "used")), "paper agreement")
        np.testing.assert_allclose(w["seed_gC"], source[0, 7], rtol=0, atol=1e-10)
        for annual, native in zip(w["years"], years, strict=True):
            verify(
                annual["year"] == native["year"]
                and annual["co2"] == native["co2"]
                and annual["forcing_sha256"] == native["forcing_sha256"],
                "annual drivers",
            )
        out.update(inputs=token, **solar.compare(home, s, weather, w, years))
        alt = None
        if row:
            alt = data.read(root, s, "index-01", out["index"], training=False).obs
            out["eligible"] = row["eligible"]
        elif which == "dev" and (station / "physical-01/complete.json").exists():
            _, out["compact"], daily, _ = physical.load(station / "physical-01", s, token)
            alt = physical.cold.ledger(daily, w["seed_gC"])[:, :6]
        if alt is not None:
            out["comparison"] = compare(ref, alt)
        else:
            failure = next(
                (p for p in sorted(station.glob("*-01/failure.json")) if not p.parent.name.startswith("native")), None
            )
            verify(failure is not None, "station not yet finished " + s)
            out["absence"] = json.loads(failure.read_bytes())["reason"]
    else:
        f = weather / "failure.json"
        verify(f.exists(), "input pending " + s)
        out["absence"] = json.loads(f.read_bytes())["reason"]
        out["compatibility"] = "no local input"
    directory = home / "checks" / tag
    directory.mkdir(parents=True, exist_ok=False)
    digest = store.seal(directory, out)
    print(
        tag, s, out["compatibility"], out.get("comparison", {}).get("alert"), out.get("absence", ""), digest, flush=True
    )


def reviewed(home, s):
    i = remote.SITES.index(s)
    tag = f"native-{i:02}"
    path = home / "checks" / tag
    r, pin = store.sealed(path)
    verify(
        i > 0
        and r["protocol"] == plan.PROTOCOL
        and r["physics"] == plan.meta.TREE
        and r["site"] == s
        and r["tag"] == tag
        and r["source"] == common.scripts(("atlas_audit", "atlas_return", "atlas_solar")),
        "assessment version",
    )
    return r, pin


def pending(root, *, closed=False):
    """Hold newly sampled sites until the external check or documented unavailability."""
    home = root / data.OUT
    out = {}
    for s in remote.TRAIN[1:]:
        if not (home / "sites" / s / "index-01/complete.json").exists():
            continue
        row, token = data.index(root, s)
        if not row["eligible"]:
            continue
        ix = remote.SITES.index(s)
        if not (home / "checks" / f"native-{ix:02}" / "complete.json").exists():
            if row["provider"] == plan.NAME and not closed:
                out[s] = "external check pending"
            continue
        r, _ = reviewed(home, s)
        verify(r["index"] == token, "changed compared inputs")
        if not solar.compatible(r) or r["comparison"]["alert"]:
            out[s] = "cross-platform discrepancy"
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--index", nargs="+", type=int, required=True)
    a = p.parse_args()
    for ix in a.index:
        check(a.root, ix)
