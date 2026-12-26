"""Five-year segments of an independent, matched VCMAX25 full-JAX experiment.

Each segment uses the original D6 native simulator. Only its own predecessor
can supply the annual restart state. No nominal state enters an intervention.
"""

import json
import re
from types import SimpleNamespace

import numpy as np

from research.monthly_coarse_graining import multisoil_labels as labels
from research.monthly_coarse_graining import multisoil_native as native
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import experiment, native_check, unified
from .evidence import Frozen, audit
from .native_cycle import PILOTS

ARMS = ("vcmax25_minus", "vcmax25_plus")
STAGE = "matched_native"


def scenario(case, arm):
    """Vary exactly one input in an in-memory copy of the verified paper deck."""
    verify(arm in ARMS, "one registered VCMAX25 perturbation")
    scales = labels.ARMS[arm]
    params = np.asarray(case.weather["paper"]["parameter_readback"], dtype=np.float64)
    verify(params.shape == (4,) and tuple(scales[1:]) == (1.0,) * 3 and scales[0] in (0.9, 1.1), "parameter axis")
    actual = params * scales
    line = b"VCMAX25__00014 = "
    (original,) = [s for s in case.deck.splitlines() if s.startswith(line)]
    verify(float(original[len(line) :]) == params[0], "base value")
    revised, n = re.subn(rb"(?m)^VCMAX25__00014 = [^\r\n]+", line + format(actual[0], ".17g").encode(), case.deck)
    verify(n == 1 and revised != case.deck, "changed VCMAX25 only")
    paper = dict(case.weather["paper"], deck=sha(revised), parameter_readback=actual.tolist())
    effective = dict(case.weather["effective"], VCMAX25=float(actual[0]))
    key = dict(base=case.identity, arm=arm, params=actual.tolist(), arjv=paper["arjv"], deck=paper["deck"])
    return dict(case.weather, paper=paper, effective=effective), revised, sha(json.dumps(key, sort_keys=True).encode())


def prepare(args, record):
    verify(len(args.sites) == 1 and args.sites[0] in PILOTS, "one intervention site")
    case = Frozen(args.root, args.sites[0])
    verify(
        record["physics"] == case.ref["physics"] and record["runtime"] == case.ref["runtime"],
        "same physics and precision",
    )
    events, record["weather"] = case.forcing()
    verify(not events, "pilot forcing changed")
    weather, deck, key = scenario(case, args.case)
    record.update(
        site=case.site,
        identity=key,
        base_identity=case.identity,
        arm=args.case,
        inputs=case.pins["input"],
        reference=case.pins["native"],
        campaign_table=case.table_sha,
        deck=weather["paper"]["deck"],
        parameters=weather["paper"]["parameter_readback"],
        arjv=weather["paper"]["arjv"],
        diagnostic=True,
        registered=False,
        training_ready=False,
    )
    return case, weather, deck


def check_segment(row, record):
    verify(row["stage"] == STAGE and row["through"] in store.ENDS, "native experiment segment")
    for k in (
        "runtime",
        "physics",
        "site",
        "identity",
        "base_identity",
        "arm",
        "inputs",
        "reference",
        "campaign_table",
        "deck",
        "parameters",
        "arjv",
    ):
        verify(row[k] == record[k], "segment identity: " + k)
    verify(row["sources"]["native_response.py"] == record["sources"]["native_response.py"], "intervention version")
    years = range(row["through"] - 4, row["through"] + 1)
    verify(
        list(row["years"]) == list(map(str, years))
        and row["first_clock"] == 17520 * (years.start - 1961) + 1
        and row["last_clock"] == 17520 * (years.stop - 1961),
        "segment clocks",
    )
    verify((row["previous"] == row["station"]) == (years.start == 1961), "only the first segment starts cold")


def base(folder, row, case, pin):
    verify(
        row["site"] == case.site
        and row["identity"] == case.identity
        and row["arm"] == "base"
        and unified.selected(folder, pin).engine == "compact",
        "paired nominal station required",
    )


def simulate(args, record):
    """Continue only the matching sealed intervention. Fresh process every five model years."""
    case, weather, deck = prepare(args, record)
    path, prior = native_check.linked(args, args.candidate)
    if prior.get("stage") == STAGE:
        check_segment(prior, record)
        year = prior["through"] + 1
        verify(year <= 2010, "already complete")
        previous = prior["years"][str(year - 1)]
        state = native.previous_state(path, year - 1, previous, case.site)
        stock = prior["closing_live"]
        station = prior["station"]
    else:
        base(path, prior, case, args.candidate[1])
        previous, state, year, stock, station = "-", None, 1961, 0.0, args.candidate
    record.update(
        stage=STAGE,
        years={},
        station=station,
        previous=args.candidate,
        through=year + 4,
        first_clock=(year - 1961) * 17520 + 1,
    )
    for y in range(year, year + 5):
        folder = args.output / str(y)
        state, pin = native.simulate(
            SimpleNamespace(root=args.root, site=case.site), weather["paper"], deck, folder, state, y
        )
        link = dict(year=y, previous=previous, annual=pin)
        (folder / "link.json").write_text(json.dumps(link), encoding="utf8")
        row, daily, _, _ = pairs.native_year(folder, y, weather, pin, previous, stock)
        if y == 1961:
            audit.checked(folder / "step1.pkl", row["cold"]["first_half_hour_sha"])
        record["years"][str(y)] = pin
        previous, stock = pin, float(daily[-1, 6])
        record.update(last_clock=row["last_clock"], closing_live=stock)
    check_segment(record, record)


def chain(args, record, case):
    """Authenticate every segment and annual link before opening locally produced packets."""
    token = args.candidate
    folders, years = {}, {}
    segments = []
    for end in reversed(store.ENDS):
        folder, row = native_check.linked(args, token)
        check_segment(row, record)
        verify(row["through"] == end, "chain must end in 2010 and have no gaps")
        if not segments:
            station = row["station"]
        verify(row["station"] == station, "wrong nominal source")
        for year, pin in row["years"].items():
            where = folder / year
            info = json.loads(audit.checked(where / "year.json", pin))
            verify(
                info["deck_sha256"] == record["deck"]
                and info["parameters"] == record["parameters"]
                and info["arjv"] == record["arjv"],
                "annual arm",
            )
            folders[year], years[year] = where, pin
        segments.append(token)
        token = row["previous"]
    verify(token == station, "wrong chain origin")
    path, row = native_check.linked(args, station)
    base(path, row, case, station[1])
    record.update(station=station, segments=list(reversed(segments)))
    return folders, years, path, row


if __name__ == "__main__":
    experiment.execute(simulate, sites=PILOTS, cases=ARMS, candidate=True)
