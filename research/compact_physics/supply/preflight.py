"""Small, read-only evidence for the actual portable reader. There is no integrator call here."""

import tempfile
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import bridge_origin_labels as origin
from research.monthly_coarse_graining import multisoil_cache as cache
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment, phase_reader
from .. import phase_long as base
from ..readiness import raw
from . import match, protocol, stream
from . import portable as port


def existing(data, case, days, code, temp):
    """Original Windows 141 prefix and main flux probe. No synthesized observations."""
    src = match.archived(data, case)
    home = data / "windows"
    start = case.start
    plain = src["runs"]["plain"]
    first = base.restore(base.read(home / "plain", plain, "day1"), 48)
    old = base.restore(base.read(home / "plain", plain, "1961"), 17520)
    last = base.restore(base.read(home / "plain", plain, "1962"), 35040)
    z = base.read(home / "labels", src["runs"]["labels"], "labels-1962")
    checks = origin.audit(z, days.end_clock, start["column"], first.column, last.column, start["seed"])
    signed = stream.signed(z, start, days)
    entry = {k: float(getattr(start["column"].fast, k)) for k in ("humrel", "qsurf")}
    for i in (0, 365):
        if i:
            for k, v in entry.items():
                np.testing.assert_array_equal(v, getattr(old.column.fast, k))
        entry = raw.validate(code, {k: v[i : i + 365] for k, v in z.items()}, 365, entry)
    daily = base.read(home / "plain", plain, "daily")
    store.equal(daily, {k: z[k] for k in daily})
    fields = {k: z[k] for k in cache.TARGETS}
    ex = cache.example(start, days, fields, start["params"])
    cache_check = phase_reader.check_example(ex, fields)
    with tempfile.TemporaryDirectory(dir=temp, prefix="prefix-read-") as tmp:
        prefix = match.prefix_codec(code, Path(tmp) / "prefix.npz", ex)
    verified = match.small(home, src, case)
    q, s = match.main_probe(data)
    errors = {k: float(abs(z[k][365:394] - v).max()) for k, v in q.items()}
    verify(
        len(z) == 54 and len(fields) == 15 and verified["prefix_passed"] and max(errors.values()) < 1e-8,
        "Windows prefix or main control",
    )
    return dict(
        source=port.WINDOWS,
        days=730,
        fields=54,
        targets=15,
        values=sum(x.size for x in fields.values()),
        signed=signed,
        closure=checks["closure"],
        reader=cache_check,
        prefix=prefix,
        strict_prefix=verified,
        main_max_abs=errors,
        main=dict(
            transpir=float(s["transpir"].sum()),
            transpot=float(s["transpot"].sum()),
            rootsink=float(s["rootsink"].sum()),
            negative=int((s["transpot"] < 0).sum()),
        ),
        new_side_observed=False,
    )


def inspect(data, m, temp):
    verify(m["protocol"] == port.identity("pilot"), "preflight roster")
    code = port.codec(data)
    cases = {}
    for site in m["protocol"]["roster"]:
        case = port.Packet(data, m, site)
        days, detail = case.met()
        verify(
            (detail["first"], detail["last"]) == (1, 35040) and days.met.shape == (730, 48, 13), "clock or day count"
        )
        w = case.weather
        r = cases[site] = dict(
            weather=detail,
            usda=w["njsc"],
            pins=case.pins,
            deck=w["paper"]["deck"],
            material=case.material,
            flags=case.flags,
            params=w["paper"]["parameter_readback"],
            arjv=w["paper"]["arjv"],
            met_shape=list(days.met.shape),
        )
        if site == port.CONTROL:
            r["archived"] = existing(data, case, days, code, temp)
        elif case.ref:
            r["years"] = {
                key: dict(days=len(series), first=len(jan), last=len(dec), phase=len(phase))
                for key, _, series, jan, dec, phase in match.reference_prefix(case)
            }
            verify(set(r["years"]) == {"1961", "1962"}, "missing years")
        else:
            missing = match.pair(None, None, case)
            verify(
                missing["reason"] == "missing_independent_reference" and not missing["release"], "unverified admitted"
            )
            r["blocked"] = missing
    return cases


def signed_events(root, data):
    """Check the archived negative-day records themselves, never infer a new event from a count."""
    rows = port.registry.unique(port.registry.table((data / "fourteen.tsv").read_bytes(), port.TABLE))
    summary = {}
    for site in port.PROFILES["negative"][1]:
        item = rows[site]
        event = store.sealed(root / port.source.HOME / "domain" / site, item["old_event"])[0]
        f = port.source.checked(root / port.source.HOME / "sites" / site / "physical-01/failure.json", event["failure"])
        year, doy = event["year"], event["doy"]
        verify(
            f["site"] == event["site"] == site
            and f["inputs"] == event["inputs"] == item["input_report"]
            and f["active"] == year == int(item["old_year"])
            and event["exact_prefix"] == doy == int(item["old_doy"])
            and event["clock"] == ((year - 1961) * 365 + doy) * 48 == int(item["old_clock"])
            and event["reasons"] == ["negative_gpp"]
            and event["gpp"] == float(item["old_gpp"]) < 0
            and event["npp"] == float(item["old_npp"])
            and event["before"]["valid"]
            and event["after"]["valid"]
            and event["after"]["leaf"] == float(item["old_leaf"]) > 0
            and f["physics"] == port.source.PHYSICS,
            "unmatched daily failure",
        )
        summary[site] = dict(
            old=event["failure"],
            detail=item["old_event"],
            version=f["git"],
            year=year,
            doy=doy,
            clock=event["clock"],
            gpp=event["gpp"],
            npp=event["npp"],
            post=event["after"],
            screened_count=int(item["observed_negative_days"]),
            screen=item["earlier_pin"],
            pilot_contains_event=False,
            unified_clock=None,
            paired=False,
        )
    return summary


def run(args, record):
    db, _ = protocol.prepare(args, record)
    name, receipt = args.candidate
    verify(Path(name).name == name and name.startswith("plan-"), "plan run name")
    home = args.output.parent / name
    staged = store.sealed(home, receipt)[0]
    verify(staged["commit"] == record["commit"] and staged["support"] == record["support"], "code drift")
    folder = home / "payload"
    m = port.check_kit(folder, staged["plan"])
    record.update(
        kit=receipt,
        plan=staged["plan"],
        script=staged["script"],
        integrated_steps=0,
        simulation=False,
        signed_events=signed_events(args.root, folder / "data"),
        sites=inspect(folder / "data", m, args.cache.parent),
    )
    verify(m == port.check_kit(folder, staged["plan"]), "input changed")
    protocol.finish(db)


if __name__ == "__main__":
    experiment.execute(run, candidate=True)
