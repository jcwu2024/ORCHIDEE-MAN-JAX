"""Input scope. No labels or predictions are consumed by the physical panel."""

import json
from collections import Counter
from contextlib import contextmanager
from itertools import islice
from pathlib import Path

import numpy as np

from jax_orchidee.driver import orchestration as driver
from research.monthly_coarse_graining import teacher50_source as source
from research.monthly_coarse_graining.delivery_capture import verify

from .. import snow
from ..global_validation import drivers
from ..global_validation import inventory as inv
from ..supply.quota import RT
from ..winter.forcing import COLUMNS, TR, unpack

ROSTER = "fa4eec45a08a8127b67d51ebbcfc33230b5a9554652b29522861fa7dd13c95ae"
WARM = "141.0-075.0"
NATURAL = "249.0-113.0"
PLUS = NATURAL + "-vc110"
MINUS = NATURAL + "-vc090"
WARM_PLUS = WARM + "-vc110"
WARM_MINUS = WARM + "-vc090"
PERTURB = {PLUS: 1.1, MINUS: 0.9, WARM_PLUS: 1.1, WARM_MINUS: 0.9}
PROBES = (
    ("319.0-057.0", WARM, "183.0-097.0"),
    ("329.0-053.0", NATURAL, "185.0-097.0"),
    ("221.0-107.0", "225.0-101.0", PLUS, MINUS),
    ("181.0-097.0", "249.0-115.0", "247.0-115.0", WARM_PLUS, WARM_MINUS),
)
WITNESSES = (WARM, NATURAL, "319.0-057.0", "329.0-053.0", "221.0-107.0")
ROLES = ("train", "dev", "test")


def roster():
    data = inv.pinned(Path(__file__).with_name("roster.txt"), ROSTER)
    rows = {}
    for line in data.decode().splitlines():
        site, role, reason, first = line.split()
        verify(site not in rows and role in ROLES and 1 <= int(first) <= 876000, "roster")
        group = dict(
            first_air="snow", first_snow="snow", soil_at_or_below_zero="cold", leaf_floor="leaf", soil_balance="water"
        )[reason]
        rows[site] = dict(site=site, role=role, previous=reason, group=group, old_k=int(first))
    verify(Counter(r["group"] for r in rows.values()) == dict(snow=46, cold=20, leaf=26, water=3), "population")
    verify(Counter(r["role"] for r in rows.values()) == dict(train=55, dev=3, test=37), "splits")
    for key in (WARM, NATURAL, *PERTURB):
        verify(key not in rows, "control in panel")
        rows[key] = dict(site=key.split("-vc")[0], role="train", previous=None, group="control", old_k=None)
    return rows


def order(scope):
    rows = roster()
    probes = sum(PROBES, ())
    verify(len(probes) == len(set(probes)) == 15 and all(rows[k]["role"] == "train" for k in probes), "probe boundary")
    if scope == "probes":
        return probes
    if scope == "panel":
        return tuple(k for k in rows if k not in probes)
    if scope == "pilot":
        return ("221.0-107.0",)
    if scope == "witness":
        return WITNESSES
    raise ValueError(scope)


def parameters(key, base, row):
    """Change one of four live values. All paper controls and ARJV stay fixed."""
    params = base.copy()
    if key in PERTURB:
        site = key.split("-vc")[0]
        verify(
            row["site"] == site
            and row["isolation"] == "train"
            and params[0] == {WARM: 65.811563, NATURAL: 55.9375}[site],
            "parameter baseline",
        )
        params[0] *= PERTURB[key]
    return params


class Assets:
    def __init__(self):
        plan = json.loads(inv.pinned(TR / "population.json", inv.PLAN))
        self.rows = plan["sites"]
        self.scope = roster()
        for case in self.scope.values():
            s = case["site"]
            verify(self.rows[s]["site"] == s and case["role"] == self.rows[s]["isolation"], "physical split")
        inv.pinned(TR / "decks.zip", plan["decks"])
        self.raw = json.loads(inv.pinned(TR / "raw-01/receipt.json", COLUMNS))
        verify(self.raw["plan"] == inv.PLAN and self.raw["order"] == list(self.rows), "raw identity")
        self.records = drivers.assets(RT, plan)
        self.weather = drivers.weather_reader(TR / "decks.zip")

    def bind(self, key, home, log, years):
        with self.open(key, home, log, years) as (start, days, _):
            return start, days

    @contextmanager
    def open(self, key, home, log, years):
        """Keep the authenticated raw reader alive for independent native checks."""
        case = self.scope[key]
        row = self.rows[case["site"]]
        log.update(**case, key=key, plan=inv.PLAN, columns=COLUMNS, deck=row["paper"]["deck"], weather=[])
        with drivers.raw_reader(TR, self.raw, row, self.records):
            start, ctx, payload = drivers.cold_inputs(RT, TR, row, home, log)
            verify(ctx.hydrol_humcste[13] == 0.8 and ctx.hydrol_ok_leak and not ctx.hydrol_ok_pc, "root controls")
            clock = driver._source_clock_setup(ctx).runtime.binding
            pieces = []
            for entry, raw, part in islice(self.weather(ctx, payload, self.records), years):
                log["weather"].append(
                    dict(
                        year=entry["year"],
                        original_sha=entry["forcing_sha256"],
                        raw=drivers.arrays_sha(raw),
                        half=drivers.arrays_sha(part),
                        co2=entry["co2"],
                        first_forcing=entry["first_forcing"],
                        min_air=float(part["temp_air"].min()),
                        rain=float(part["precip_rain"].sum()),
                        snow=float(part["precip_snow"].sum()),
                    )
                )
                pieces.append(part)
            verify([v["year"] for v in log["weather"]] == list(range(1961, 1961 + years)), "forcing span")
            data = source.join(pieces)
            for k in source.STATIC:
                np.testing.assert_array_equal(data[k], getattr(payload, k))
            days = unpack(data, clock)
            params = parameters(key, start["params"], row)
            site = start["site"]
            optics = snow.optics(ctx.run_def_values)
            site = site._replace(snow=dict(site.snow, optics=optics))
            log.update(
                parameters=params.tolist(),
                arjv=float(site.arjv),
                executed=dict(log["effective"], VCMAX25=float(params[0])),
                dz_mm=np.asarray(site.water.dz).tolist(),
                znh_m=(np.asarray(site.water.zz) / 1000).tolist(),
                optics={k: np.asarray(v).tolist() for k, v in optics["albedo"].items()}
                | dict(snowcri_alb=optics["cri"]),
            )
            yield dict(start, site=site, params=params), days, ctx
