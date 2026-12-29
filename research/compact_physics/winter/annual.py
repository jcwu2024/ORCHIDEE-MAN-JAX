"""Offline checks of the two *local*, pinned, program-owned 249 annual chains.

The compute entry point never imports this module. The optional observer
below reads only the three packet types covered by the original manifest,
after verifying the 249 site, year, hash, explicit deployment root and role.
No native packet is decoded as a Compact state.
"""

from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import multisoil_pairs as pairs

from .. import phase_pair as phase
from ..global_validation.domain_readback import U, require
from . import compare, findings, windows
from .records import RESPONSE

ORIGINAL = U / "response-249.0-113.0-vcmax25_plus-02"
ROOT = Path("E:/ORCHIDEE-MAN-JAX/outputs/research")
PHASE = ("liquid", "frozen")


def packet(data, path, row, key):
    """Use only the pinned native reader on the registered local evidence tree."""
    yr = row["year"]
    numeric, when, pin = {
        "step1": (1, 0, row.get("cold", {}).get("first_half_hour_sha")),
        "day1": (48, 47, row["first_sha"]),
        "final": (17520, 17519, row["final"]),
    }[key]
    stop = 1965 + 5 * ((yr - 1961) // 5)
    official = windows.BASE / str(yr)
    perturbed = U / f"native-{windows.SITE}-vcmax25_plus-{stop}-01" / str(yr)
    require(
        (path == official and data.folder == ROOT) or (path == perturbed and data.folder == ROOT / "compact-physics"),
        "untrusted station tree",
    )
    loc = data.folder / path
    require(
        row["site"] == windows.SITE and pin and (loc / (key + ".pkl")).resolve() == loc / (key + ".pkl"),
        "packet boundary",
    )
    x = pairs.checkpoint(loc, key, pin, (yr - 1961) * 17520 + numeric, when, row["njsc"])
    data.pins[(path / (key + ".pkl")).as_posix()] = pin
    if key == "final":
        require(pairs.digest_state(x) == row["final_state"], "native state digest")
    return x


def projection(state):
    """The explicit column already stores grid AE; soil.ae is the tile debit."""
    s = pairs.check.carried(phase.column_only(state))
    return {**s, pairs.AE: state["pack.ae_ns"][0]}


def at(x, fields, *, step=False):
    fast = {k: v for k, v in fields.items() if k not in PHASE} if step else projection(fields)
    native = pairs.check.packet_fields(x, step=step)
    scores = {
        "column": pairs.state_score(native, fast),
        "phase": pairs.state_score(phase.profiles(x), phase.phase_only(fields)),
    }
    if not step:
        depths = np.asarray(x.fields_by_component[pairs.SLOW]["altmax"])[0, [0, 13]]
        scores["depth"] = pairs.state_score({"altmax": depths}, {"altmax": fields["active.altmax"][0]})
    return scores


def row(arrays, i):
    return {k: np.asarray(v[i]) for k, v in arrays.items()}


def meteorology(a, native):
    require(a["year"] == native["year"] and a["co2"] == native["co2"], "year or CO2")
    x, y = a["first_forcing"], native["first_forcing"]
    require(x.keys() == y.keys() and len(x) == 14, "annual driver schema")
    return [k for k in x if x[k] != y[k]]


def check(run, december, dawn, table, *, observe_december=None):
    m = run.meta
    opts = m["input"]
    require(
        run.arm in ("tail-natural", "tail-plus", "resume", "sun-check", "sun-natural", "sun-plus")
        and opts["site"] == windows.SITE
        and len(opts["weather"]) == len(m["january"]) == 50,
        "annual archive",
    )
    origin = run.read("step1")
    summary = {}
    weather = {}
    seals = {}

    def observe(data, path, raw, days):
        i = raw["year"] - 1961
        require(
            raw["njsc"] == opts["njsc"]
            and raw["parameters"] == opts["parameters"]
            and raw["arjv"] == opts["arjv"]
            and raw["before"] == opts["executed"]
            and [r["days"] for r in raw["calls"]] == [28] * 13,
            "annual inputs",
        )
        delta = meteorology(m["january"][i], raw)
        if delta:
            weather[raw["year"]] = delta
        if i >= len(dawn["column.clock"]):
            return
        y = raw["year"]
        loc = summary[y] = {}
        if not i:
            start = packet(data, path, raw, "step1")
            clock = start.source_clock_runtime.binding
            require(clock.calendar == "noleap" and clock.dt == 1800 and clock.date0 == opts["date0"], "start clock")
            np.testing.assert_array_equal(start.fields_by_component[pairs.SLOW]["biomass"], 0)
            loc["origin"] = at(start, origin, step=True)
        loc["january"] = at(packet(data, path, raw, "day1"), row(dawn, i))
        if i < len(december):
            last = packet(data, path, raw, "final")
            loc["december"] = at(last, december[i])
            if observe_december is not None:
                # Reuse the authenticated complete-JAX packet. Never hand out
                # the state itself, mutate it or inject it into the other run.
                observe_december(y, np.array(last.fields_by_component[pairs.SLOW]["biomass"][0, 13, :, 0], copy=True))
        for k, v in (("day1", raw["first_sha"]), ("final", raw["final"])):
            if k == "day1" or i < len(december):
                seals[str(y) + "-" + k] = v

    if run.arm in ("tail-natural", "resume", "sun-check", "sun-natural"):
        native, pins = windows.nominal(run.archive, run.decks[1], opts["effective"], opts["weather"], observer=observe)
    else:
        parent = run.archive.run(ORIGINAL, RESPONSE)
        native = windows.selected(run.archive, parent, run.decks[1], opts["weather"], observer=observe)
        pins = {}
    require(len(summary) == len(dawn["column.clock"]), "missing years")
    metrics = [(y, t, k, score) for y, d in summary.items() for t, blocks in d.items() for k, score in blocks.items()]
    worst = max(metrics, key=lambda x: x[-1]["max_scaled"])
    tests = compare.daily(native, table, 1)
    budget = findings.budget(native)
    over = [(y, t, k, v["failed"]) for y, t, k, v in metrics if v["beyond"]]
    return native, dict(
        calendar=summary,
        windows_pins=pins,
        annual_hashes=seals,
        unmatched_first_weather=weather,
        first_weather_records=50 * 14,
        checked_states=sum(len(d) for d in summary.values()),
        values=sum(z["samples"] for *_, z in metrics),
        beyond=sum(z["beyond"] for *_, z in metrics),
        worst=list(worst[:3]) + [worst[3]["worst"], worst[3]["max_scaled"]],
        failed_fields=over,
        daily=tests,
        daily_over_by_field=dict(
            zip(windows.FIELDS, (abs(native[: len(table)] - table) > 1e-8).sum(0).tolist(), strict=True)
        ),
        native_budget=budget,
        state_values_ok=not over,
        daily_ok=not (tests["over"] or tests["signs"] or tests["zero_gpp_errors"]),
        weather_equal=not weather,
        release=False,
    )
