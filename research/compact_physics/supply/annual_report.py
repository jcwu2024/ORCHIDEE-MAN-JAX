"""Read-only, eight-site decision report. No integration, parameter search, training or release."""

import argparse
import csv
import io
import json
import math
import tarfile
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import bridge_cold_audit as audit
from research.monthly_coarse_graining.delivery_capture import verify

from .. import domain, eco_handoff, phase_pair
from . import annual_archive as archive
from . import paired, portable, resume

YEARS = archive.YEARS


def boundaries(pair):
    """Keep January, December, establishment, and the phase profiles separate in the report."""
    results = {"origin/" + k: pair["origin"][k] for k in ("step1", "day1")}
    for y in YEARS:
        for component in ("january", "state"):
            results[y + "/" + component] = pair["annual"][y][component]
    phase = pair.get("phase_states", {})
    results.update({"phase/" + k: s for k, s in phase.items()})
    bad = {k: d["failed"] for k, d in results.items() if d["beyond"]}
    largest = max(results, key=lambda k: results[k]["max_scaled"])
    return dict(
        beyond=sum(s["beyond"] for s in results.values()),
        phase_beyond=sum(s["beyond"] for s in phase.values()) if phase else None,
        max_scaled=results[largest]["max_scaled"],
        worst_group=largest,
        worst_field=results[largest]["worst"],
        failures=bad,
        join={
            y: {
                k: dict(scaled=pair["annual"][y][k]["max_scaled"], beyond=pair["annual"][y][k]["beyond"])
                for k in ("january", "state")
            }
            for y in ("1995", "1996")
        },
    )


def compare(ref, candidate, pair, *, legacy=False):
    """Verify original results and continuous stock paths. No tolerance refit or label substitution."""
    daily = audit.ten(ref, candidate)
    verify(daily == pair["daily"], "daily disagreement")
    for i, year in enumerate(YEARS):
        sl = slice(365 * i, 365 * (i + 1))
        stored = pair["annual"][year]
        verify(audit.ten(ref[sl], candidate[sl]) == stored["daily"], "annual disagreement")
        np.testing.assert_array_equal(stored["native"], ref[sl][-1, 2:4])
        np.testing.assert_array_equal(stored["compact"], candidate[sl][-1, 2:4])
    bound = boundaries(pair)
    growth = phase_pair.growth(ref, candidate)
    budget = eco_handoff.budget(ref, candidate, pair)
    years = candidate[364::365, 2:4]
    err = years - ref[364::365, 2:4]
    if not legacy:
        verify(
            bound["phase_beyond"] == pair["phase_beyond"]
            and pair["d7"]["biomass"] == budget["biomass"]
            and pair["d7"]["processes"] == budget["processes"]
            and pair["d7"]["signs"] == budget["signs"],
            "gate disagreement",
        )
        np.testing.assert_array_equal(pair["growth"]["increment_delta"], growth["increment_delta"])
        np.testing.assert_array_equal(pair["net15"], err[-1] - err[34])
        np.testing.assert_array_equal(pair["end_difference"], err[-1])
        for k in ("net_change_reference", "net_change_prediction", "net_change_bias"):
            np.testing.assert_array_equal(pair["growth"]["windows"]["late"][k], growth["windows"]["late"][k])
        reason = [domain.Event("pair", "phase_state")] if pair["phase_beyond"] else domain.pair_events(pair)
        verify([asdict(e) for e in reason] == pair["events"], "different route")
    zero = (ref[:, 0] == 0) != (candidate[:, 0] == 0)
    diff = np.abs(candidate - ref)
    by_column = {k: int((d > 1e-8).sum()) for k, d in zip(audit.hybrid_run.FIELDS, diff.T, strict=True)}
    bad = np.flatnonzero((diff.max(1) > 1e-8) | zero)
    first = None
    if len(bad):
        i = int(bad[0])
        j = int(np.argmax(diff[i]))
        first = dict(
            year=1961 + i // 365,
            doy=1 + i % 365,
            end_clock=(i + 1) * 48,
            field=audit.hybrid_run.FIELDS[j],
            abs_diff=float(diff[i, j]),
            zero_gpp=bool(zero[i]),
        )
    return dict(
        daily=daily,
        over_days_by_field=by_column,
        first_daily=first,
        boundary=bound,
        zero_days=int(np.sum(candidate[:, 0] == 0)),
        negative_days=int(np.sum(candidate[:, 0] < 0)),
        historical_passed=pair["passed"] if legacy else None,
        annual={
            year: {
                "daily_max": row["daily"]["max_abs"],
                "over_days": row["daily"]["over_days"],
                "zero_mismatch": row["daily"]["zero_mismatch"],
                "jan_scaled": row["january"]["max_scaled"],
                "dec_scaled": row["state"]["max_scaled"],
            }
            for year, row in pair["annual"].items()
        },
        d7=budget,
        year_end=years.tolist(),
        end_delta=err[-1].tolist(),
        max_year_end_delta=np.abs(err).max(0).tolist(),
        max_increment_delta=growth["max_abs_increment"],
        growth=growth["windows"],
        invalid_years=pair["invalid_years"],
    )


def water(supply):
    """Use the original half-hour audit for acceptance. Aggregates alone are not a gate."""
    records = supply["observed"]
    verify(set(records) == set(YEARS), "missing year")
    for i, y in enumerate(YEARS):
        r = records[y]
        sub = r["readback"]
        verify(
            r["n"] == 17520
            and r["values"] == 11 * 17520
            and r["area_range"] == [1.0, 1.0]
            and sub["first"] == i * 17520 + 1
            and sub["last"] == (i + 1) * 17520
            and r["transpir_mm"] == r["energy_factors"]["actual_mm"]
            and sub["transpot_mm"] == r["energy_factors"]["potential_mm"]
            and max(r["layer_residual"], r["grid_residual"], r["energy_factors"]["max_product_error"]) < 1e-12
            and max(r["errors"].values()) < 1e-8,
            "uptake, energy or closure",
        )
    rows = list(records.values())
    energy = [v["energy_factors"] for v in rows]
    return dict(
        actual_mm=math.fsum(v["actual_mm"] for v in energy),
        potential_mm=math.fsum(v["potential_mm"] for v in energy),
        negative_potential=sum(v["negative"] for v in energy),
        nonzero_steps=sum(v["nonzero"] for v in rows),
        disabled_flow=sum(v["disabled_with_flow"] for v in rows),
        exact_layer_values=sum(v["exact_count"] for v in rows),
        absent_actual=sum(v["distinct_at_zero"] for v in energy),
        layers_mm=[math.fsum(v["layers_mm"][j] for v in rows) for j in range(11)],
        root_proxy_exceedances=sum(v["root_proxy"]["above_1e_minus_8"] for v in rows),
        wrong_time_exceedances=sum(v["wrong_time"]["above_1e_minus_8"] for v in rows),
        gate_disagrees=sum(v["gate_disagrees"] for v in rows),
        supply_gap=max(v["max_supply_gap"] for v in rows),
        max_grid=max(v["grid_residual"] for v in rows),
        max_layer=max(v["layer_residual"] for v in rows),
        max_product=max(v["max_product_error"] for v in energy),
        peak={k: max(v["errors"][k] for v in rows) for k in rows[0]["errors"]},
        side_bytes=sum(v["compressed"] for v in rows),
    )


def control(r):
    a, b = r["control"], r["runs"]["supply"]["unchanged"]
    verify(
        not a["bits_different"] and not b["bits_different"] and not r["reader"]["extra_in_training"],
        "changed physics or inputs",
    )
    verify(
        r["handoff"]["annual"] == {y: (i + 1) * 17520 for i, y in enumerate(YEARS)}
        and len(r["reader"]["blocks"]) == len(r["handoff"]["blocks"]) == 10,
        "handoff",
    )
    for i, k in enumerate(YEARS[4::5]):
        one = r["reader"]["blocks"][k]
        two = r["handoff"]["blocks"][k]
        verify(
            one["first"] == two["first"] == i * 87600 + 1
            and one["last"] == two["last"] == (i + 1) * 87600
            and two["half_hours"] == 87600,
            "block",
        )
        if i:
            verify(r["reader"]["blocks"][YEARS[i * 5 - 1]]["exit"] == one["inlet"], "inlet")
    c = r["cross"]
    rows = r["runs"]["plain"]["years"].values()
    closure = [v["closure"] for v in r["runs"]["labels"]["blocks"].values()]
    verify(
        len(closure) == 10 and all(val < (1e-7 if k == "energy" else 1e-8) for z in closure for k, val in z.items()),
        "closure drift",
    )
    return dict(
        toggles=[a["values"], b["values"]],
        changed=[a["bits_different"], b["bits_different"]],
        cross=c["control"],
        inundation_error=c["inundation_error"],
        root_reset=c["changed_root_weights"],
        thermal_steps=sum(v["summary"]["thermal_steps"] for v in rows),
        hydro_steps=sum(v["summary"]["hydro_steps"] for v in rows),
        min_soil_K=min(v["min_K"] for v in rows),
        closure={k: max(p[k] for p in closure) for k in closure[0]},
        signed_counts=r["signed"]["counts"],
        signed_peak=r["signed"]["max_abs"],
        signed_totals=r["signed"]["totals"],
        first_event=r["signed"]["first"],
        targets=r["reader"]["values"],
        batch=r["reader"]["cache"],
        prefix=r["reader"]["prefix"]["fingerprints"],
    )


def timing(r):
    return dict(
        total=r["verified_total"],
        peak_mib=r["verified_peak_mib"],
        load=r["load"],
        physics=r["physical"],
        passes={name: {k: x["runtime"][k] for k in ("build", "execute")} for name, x in r["runs"].items()},
        cross=r["cross_time"],
        reader=r["readback"],
        pair=r["pair_time"],
        files=len(r["manifest"]),
        bytes=sum(n for n, _ in r["manifest"].values()),
    )


def daily_examples(native, old, values, scores):
    """Retain short windows for locating failed days, without treating threshold crossing as the original cause."""
    indices = set()
    for score in scores:
        if not score["passed"]:
            for day in (score["first_failed_day"], score["extreme_day"]):
                indices.update(range(max(day - 2, 0), min(day + 1, len(native))))
    return [
        dict(
            year=1961 + i // 365,
            doy=i % 365 + 1,
            clock=(i + 1) * 48,
            native=native[i].tolist(),
            old=old[i].tolist(),
            new=values[i].tolist(),
        )
        for i in sorted(indices)
    ]


def station(kit, out, files, study, plan, site, sealed, code, prior):
    job = archive.RECOVERY if site == archive.INTERRUPTED else archive.JOB
    root, r = archive.receipt(out, files, plan, study, site, sealed, job=job)
    values, restored = archive.readback(out, files, root, r, code)
    native, old, prior_pair, commits = archive.reference(kit, plan, site)
    ctrl = control(r)
    legacy = compare(native, old, prior_pair, legacy=True)
    candidate = compare(native, values, r["pair"])
    verify(
        candidate["negative_days"] == len(r["reader"]["negative"]) == ctrl["signed_counts"]["negative_gpp"]
        and audit.ten(old, values) == r["pair"]["legacy"]["ten"],
        "old or signed comparison",
    )
    same = None
    if site in prior["sites"]:
        other = prior["sites"][site]
        verify(other["result"] == "prefix_passed" and other["report"] == study["prior_reports"][site], "wrong trial")
        same = dict(
            fingerprints=ctrl["prefix"] == other["fingerprints"],
            daily=other["daily"] == audit.ten(native[:730], values[:730]),
        )
    return dict(
        site=site,
        job=job,
        attempt=root.removesuffix("/result/"),
        pin=sealed[site][0],
        outcome=r["outcome"],
        historical_commits=commits,
        usda=plan["sites"][site]["usda"],
        inputs=r["pins"],
        identity=r["source"],
        host=r["host"],
        cpu=r["affinity"],
        control=ctrl,
        restored=restored,
        water=water(r["runs"]["supply"]),
        timing=timing(r),
        native_year_end=native[364::365, 2:4].tolist(),
        daily_examples=daily_examples(native, old, values, (legacy["daily"], candidate["daily"])),
        native_zero=int(np.count_nonzero(native[:, 0] == 0)),
        native_negative=int(np.count_nonzero(native[:, 0] < 0)),
        old=legacy,
        new=candidate,
        events=r["pair"]["events"],
        prefix_comparison=same,
        between_versions=r["pair"]["legacy"]["ten"],
        release=False,
        training_ready=False,
    )


def summarize(source, raw, recovery, trio=None):
    """Require every station before claiming a full-panel status."""
    with tarfile.open(source, "r:") as kit, tarfile.open(raw, "r:") as out, tarfile.open(recovery, "r:") as follow:
        assets = archive.members(kit)
        files = archive.members(out)
        study, plan = archive.source(kit, out)
        archive.check_manifest(kit, assets, "payload/data/", plan["files"])
        second = archive.members(follow)
        sealed = archive.recovery_records(out, files, follow, second)
        pin = study["inspection"]
        (name,) = [k for k in files if k.startswith("checks/attempt-") and k.endswith("/run.json")]
        inspection = json.loads(archive.read(out, name, pin))
        prefix = name.removesuffix("run.json") + "result/"
        archive.check_manifest(out, files, prefix, inspection["manifest"])
        path = prefix + "trio.json"
        prior = json.loads(archive.read(out, path, inspection["manifest"]["trio.json"][1]))
        verify(not prior["release"] and not prior["integrated_steps"], "prefix controls")
        with tempfile.TemporaryDirectory(prefix="protocol-") as tmp:
            # Only the three frozen reader fragments, never import an active Hybrid checkout.
            for key, (digest, _) in portable.BLOBS.items():
                f = key + ".src"
                (Path(tmp) / f).write_bytes(archive.read(kit, "payload/data/" + f, digest))
            code = portable.codec(Path(tmp))
            rows = {}
            for site in paired.SITES:
                result, tree = (follow, second) if site == archive.INTERRUPTED else (out, files)
                rows[site] = station(kit, result, tree, study, plan, site, sealed, code, prior)
        incident = archive.reattempt(out, files, follow, second, rows[archive.INTERRUPTED])
        if trio is not None:
            with tarfile.open(trio, "r:") as previous:
                archive.members(previous)
                for site, row in rows.items():
                    if row["prefix_comparison"] is not None:
                        row["prefix_comparison"].update(
                            archive.prior_prefix(previous, out, study["prior_reports"][site], row)
                        )
    original = [r for r in rows.values() if r["job"] == archive.JOB]
    verify(
        len({tuple(v["cpu"]) for v in original}) == 4
        and len({v["host"] for v in original}) == 1
        and all(rows[a]["cpu"] == rows[b]["cpu"] for a, b in zip(paired.SITES[:3], paired.SITES[4:7], strict=True)),
        "unexpected original CPU allocation",
    )
    return dict(
        job=archive.JOB,
        recovery=incident,
        study=archive.STUDY,
        plan=study["plan"],
        code=study["code"],
        candidate=plan["protocol"]["candidate"],
        daily_fields=list(audit.hybrid_run.FIELDS),
        prior_passed=[k for k, v in rows.items() if v["old"]["historical_passed"]],
        paired_passed=[k for k, v in rows.items() if v["outcome"] == "research_pair_passed"],
        sites=rows,
        production=False,
        training_ready=False,
        release=False,
    )


def growth_rows(data):
    """Year 1961 uses the original convention of a zero baseline. Subsequent increments use each own December."""
    for site, row in data["sites"].items():
        states = {"native": row["native_year_end"], "old": row["old"]["year_end"], "new": row["new"]["year_end"]}
        for i, year in enumerate(YEARS):
            result = dict(site=site, year=year, clock=(i + 1) * 17520)
            for name, series in states.items():
                for j, field in enumerate(("agb", "bgb")):
                    result[f"{name}_{field}"] = series[i][j]
                    result[f"{name}_{field}_increment"] = series[i][j] - (series[i - 1][j] if i else 0.0)
                if name != "native":
                    result.update({f"{name}_{k}": v for k, v in row[name]["annual"][year].items()})
            yield result


def decision_rows(data):
    """These rows do not confer training permission, including for the strict daily/state matches."""
    for site, r in data["sites"].items():
        d = dict(
            site=site, job=r["job"], usda=r["usda"], old_passed=r["old"]["historical_passed"], outcome=r["outcome"]
        )
        for name in ("old", "new"):
            p = r[name]
            d.update({name + "_" + k: p["daily"][k] for k in ("max_abs", "over_days", "zero_mismatch")})
            d.update({name + "_" + k: p["boundary"][k] for k in ("beyond", "max_scaled", "worst_group", "worst_field")})
        c, w = r["control"], r["water"]
        d.update(
            d7_biomass=r["new"]["d7"]["biomass"],
            d7_processes=r["new"]["d7"]["processes"],
            phase_beyond=r["new"]["boundary"]["phase_beyond"],
            restart_bits_changed=c["cross"]["bits_different"],
            labels_bits_changed=c["changed"][0],
            supply_bits_changed=c["changed"][1],
            actual_mm=w["actual_mm"],
            potential_mm=w["potential_mm"],
            negative_potential=w["negative_potential"],
            max_grid=w["max_grid"],
            max_layer=w["max_layer"],
            reader_values=c["targets"],
            zero_days=r["new"]["zero_days"],
            negative_days=r["new"]["negative_days"],
            negative_substeps=c["signed_totals"]["negative_half_hours"],
            root_floor_days=c["signed_counts"]["root_floor"],
            reserve_floor_days=c["signed_counts"]["reserve_floor"],
            release=r["release"],
            training_ready=r["training_ready"],
            sha256=r["pin"],
        )
        yield d


def tables(data):
    for name, rows in (("sites", decision_rows), ("years", growth_rows)):
        records = list(rows(data))
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(records[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
        yield name + ".tsv", buf.getvalue().encode()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Deployed eight-site payload.tar")
    p.add_argument("raw", type=Path, help="Consolidated raw Slurm results")
    p.add_argument("recovery", type=Path, help="Separate 329 transaction and original worker reuse receipts")
    p.add_argument("--trio", type=Path, help="Also compare both two-year prefixes with job 17763127")
    args = p.parse_args()
    print(resume.dump(summarize(args.source, args.raw, args.recovery, args.trio)).decode(), end="")
