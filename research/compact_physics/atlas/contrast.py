"""Reconstruct searchable event tables from sealed, read-only half-hour interventions."""

import re
from argparse import Namespace

import numpy as np

from jax_orchidee.sechiba import hydrol as hy
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import experiment
from . import census, sensor, source
from .dry_native import SITES, registered


def budget(fields, dz):
    """Measurements for USDA2, full cover and no ice. No alternative model state.

    hydrol_soil 6474–6558, 6584–6601, 6665–6670. Use measured sm and
    smw for ties. The mineral, unfrozen capacity ratio is one. Record the sum
    before normalizing and distinguish zero supply from persistently absent roots.
    """
    residual, wilt, field, pcent = (v[1] for v in (hy.USDA_MCR, hy.USDA_MCW, hy.USDA_MCF, hy.USDA_PCENT))
    verify(residual == wilt == 0.057 and field == 0.071 and pcent == 0.8, "mineral USDA 2")
    depth = dz[1:]  # node distances below the surface
    weights = (np.r_[depth, 0.0] + np.r_[0.0, depth]) / 2
    np.testing.assert_allclose(weights.sum(), 2000.0, rtol=1e-8)
    smw = fields["smw"]
    np.testing.assert_allclose(smw, np.broadcast_to(weights * wilt, smw.shape), rtol=2e-14, atol=1e-14)
    enabled = fields["old_roots"] > 0
    enabled[:, 0] = False
    available = fields["sm"] - smw
    relative = available / (pcent * (field - wilt) * weights)
    candidates = np.where(enabled, np.clip(relative, 0, 1), 0)
    total = candidates.sum(axis=1)
    merged = fields["old_roots"].copy()
    np.divide(candidates, total[:, None], out=merged, where=total[:, None] > 0)
    np.testing.assert_array_equal(merged > 0, fields["roots"] > 0)
    predicted = np.where(fields["under"][:, None], 0, candidates * fields["roots"])
    h = fields["humrel"][:, None]
    take = fields["transpir"][:, None] * np.divide(
        fields["old_us"], h, where=h > 1e-8, out=np.zeros_like(fields["old_us"])
    )
    # Geometry alone. A positive value denotes old column storage below residual in mm.
    diag = dict(
        old_shortage=(residual - fields["old_mc"]) @ weights,
        pre_shortage=(residual - fields["pre_under"]) @ weights,
        new_shortage=(residual - fields["moisture"]) @ weights,
        supported_available=np.sum(np.where(enabled, available, 0), axis=1),
        normalization=total,
        withdrawal=fields["sink"].sum(axis=1),
    )
    return diag, dict(
        root=float(abs(fields["roots"] - merged).max()),
        supply=float(abs(fields["us"] - predicted).max()),
        withdrawal=float(abs(fields["sink"] - take).max()),
        redistributed_mm=float(abs(diag["new_shortage"] - diag["pre_shortage"]).max()),
        retained=int((total == 0).sum()),
    )


def support(x):
    return ",".join(map(str, np.flatnonzero(x > 0) + 1))


def indices(full, compact, probes):
    """First and peak events on the interior. Use write clocks throughout."""
    notes = {}

    def mark(i, what):
        if 0 <= i < len(probes["clock"]):
            notes.setdefault(i, set()).add(what)

    def locate(mask, what):
        hits = np.flatnonzero(mask)
        if len(hits):
            mark(hits[0], "first_" + what)

    for k in (
        "roots",
        "under",
        "us",
        "sink",
        "exit_humrel",
        "gpp",
        "next_gpp",
        "next_active",
        "sm",
        "moisture",
        "excess",
        "exit_limit",
        "tile_ae",
    ):
        if "full_" + k not in probes:
            continue
        a, b = (probes[tag + "_" + k] for tag in ("full", "compact"))
        delta = abs(a.astype(float) - b).reshape(len(a), -1).max(axis=1)
        if delta.max() > 0:
            mark(delta.argmax(), "peak_" + k)
        locate(delta > 1e-8, k + "_above_1e-8")
        if k in ("roots", "us", "sink", "exit_humrel", "exit_limit", "gpp", "next_gpp"):
            h = 1e-8 if k in ("exit_humrel", "exit_limit") else 0
            locate(((a > h) != (b > h)).reshape(len(a), -1).any(axis=1), k + "_gate")
    for name, x in (("full", full), ("compact", compact)):
        root_change = (x["roots"][1:-1] > 0) != (x["old_roots"][1:-1] > 0)
        for i in np.flatnonzero(root_change.any(axis=1)):
            mark(i, name + "_support")
        for k in ("roots", "us", "sink", "exit_humrel", "gpp", "next_gpp", "next_active", "under"):
            recorded = probes[name + "_" + k]
            replay = probes[name + "_same_" + k]
            h = 1e-8 if k in ("exit_humrel", "exit_limit") else 0
            locate(((recorded > h) != (replay > h)).reshape(len(replay), -1).any(axis=1), name + "_same_gate_" + k)
    return notes


def run(args, record):
    name, pin = args.candidate
    base = args.root / source.OUT
    verify(re.fullmatch(re.escape("replicate-" + args.case + "-") + r"\d{2}", name), "replicas")
    r = store.sealed(base / name, pin)[0]
    case, d, full, compact = sensor.read_pair(Namespace(**dict(vars(args), candidate=r["window"])), record)
    verify(
        r["site"] == case.site
        and r["year"] == d["year"]
        and r["identity"] == case.identity
        and r["runtime"] == record["runtime"]
        and r["diagnostic"]
        and not r["usable_for_restart"],
        "case mismatch",
    )
    probes = pkg.read_npz(base / name / "probes.npz", r["replicas"])
    t = probes["clock"]
    a, b, days = registered(case.site, r["year"], full["clock"][0], full["clock"][-1])
    np.testing.assert_array_equal(t, full["clock"][1:-1])
    np.testing.assert_array_equal(t, compact["clock"][1:-1])
    record.update(
        site=case.site,
        identity=case.identity,
        year=r["year"],
        reference=args.candidate,
        steps=len(t),
        start=a,
        end=b,
        diagnostic=True,
        usable_for_restart=False,
        checks={},
        tables={},
    )
    notes = indices(full, compact, probes)
    for i, clock in enumerate(t):
        day = int((clock - 1) % 17520 // 48) + 1
        if day in days:
            notes.setdefault(i, set()).add("daily_intervention")
    rows = []
    carbon = []
    for tag, fields in (("full", full), ("compact", compact)):
        mode = r["modes"][tag]
        verify(not mode["zero"]["bits_different"], "bad identity")
        stats, record["checks"][tag] = budget(fields, np.asarray(case.start["site"].water.dz))
        for j in sorted(notes):
            i = j + 1
            clock = int(t[j])
            d0, h0 = divmod((clock - 1) % 17520, 48)
            item = dict(
                clock=clock,
                day=d0 + 1,
                step=h0 + 1,
                engine=tag,
                events=",".join(sorted(notes[j])),
                **{k: x[i] for k, x in stats.items()},
                rain=full["rain"][i],
                **{
                    k: fields[k][i]
                    for k in (
                        "ground",
                        "tile_ae",
                        "old_limit",
                        "excess",
                        "under",
                        "humrel",
                        "transpir",
                        "gpp",
                        "exit_humrel",
                        "growth",
                    )
                },
                **{
                    k + "_C_minus_F_peak_abs": np.max(abs(compact[k][i] - full[k][i]))
                    for k in ("old_mc", "pre_under", "moisture", "sm", "roots", "us")
                },
                entering=support(fields["old_roots"][i]),
                assigned=support(fields["roots"][i]),
                supplying=support(fields["us"][i]),
                withdrawing=support(fields["sink"][i]),
                next_active=probes[tag + "_next_active"][j],
                next_gpp=fields["gpp"][i + 1],
            )
            for trial in ("same", "profile", "roots", "supply", "ae", "grid", "limit"):
                for key in ("under", "exit_humrel", "next_active", "next_gpp", "exit_limit", "tile_ae"):
                    if tag + "_" + trial + "_" + key not in probes:
                        continue
                    item[trial + "_" + key] = probes[tag + "_" + trial + "_" + key][j]
            rows.append(item)
    for day in days:
        block = d["carbon_cross"][str(day)]
        exchange = d["exchanges"][str(day)]
        verify(not block["identity_bits"] and not exchange["zero"]["bits_different"], "day identity")
        for i, tag in enumerate(("native", "unified", "isolated")):
            delta = block["same_dawn_source"][i - 1] if i else {}
            row = dict(
                day=day,
                series=tag,
                **dict(zip(("gpp", "npp", "agb", "bgb", "maintenance", "growth"), block[tag], strict=True)),
                demand=delta.get("demand", ""),
                credit=delta.get("implied_credit", ""),
                conditional_error=delta.get("vector", {}).get("max_abs", ""),
                local_annual_error=block["control"]["max_abs"] if i else "",
                only_humrel_gpp_minus_native=exchange["isolated_minus_full"] if i == 2 else "",
            )
            carbon.append(row)
    for key, table in (("steps", sorted(rows, key=lambda x: x["clock"])), ("days", carbon)):
        path = args.output / (key + ".tsv")
        census.write(path, table)
        record["tables"][key] = dict(count=len(table), sha256=sha(path.read_bytes()))
    case.db.finish()
    print(case.site, r["year"], record["checks"], record["tables"])


if __name__ == "__main__":
    experiment.execute(run, cases=SITES, candidate=True)
