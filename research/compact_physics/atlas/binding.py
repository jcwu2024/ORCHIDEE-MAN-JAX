"""Bind a local, pinned full-JAX control to the identical archived D9 training input."""

import re

import numpy as np

from jax_orchidee.runners.run_identity import runtime_identity
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import teacher50_source
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import domain
from . import native, source


def sealed(root, link, kind, site):
    name, pin = link
    verify(
        re.fullmatch(re.escape(f"{kind}-{site}-") + r"\d{2}", name) and re.fullmatch("[a-f0-9]{64}", pin),
        "named and pinned run required",
    )
    folder = root / source.OUT / name
    verify(folder.resolve().parent == (root / source.OUT).resolve() and not folder.is_symlink(), "campaign boundary")
    record = store.sealed(folder, pin)[0]
    verify(
        record["site"] == site
        and record["snapshot"] == source.PIN
        and record["runtime"] == runtime_identity()
        and record["physics"] == source.PHYSICS
        and record["arm"] == "base"
        and record["first_clock"] == 1
        and record["last_clock"] == 876000
        and record["through"] == 2010,
        "reference scope",
    )
    return folder, record


class Bound(source.Input):
    """Only trusted annual references can enter pairs.native_year and its packet reader."""

    def __init__(self, root, site, link):
        db = source.Snapshot(root, dict(runtime=runtime_identity(), physics=source.PHYSICS))
        verify(site in db.failed, "no matching legacy rejection")
        super().__init__(db, site)
        self.paths["native"], r = sealed(root, link, "native", site)
        self.ref = r
        self.pins["native"] = link[1]
        self.table_sha = source.SPLIT
        self.deck_record = dict(d9=self.weather["paper"]["deck"], local=self.local_deck_sha)
        verify(
            all(r[k] == v for k, v in native.settings(self).items())
            and list(r["years"]) == list(map(str, store.YEARS))
            and r["shared"] == db.record["shared"],
            "native identity",
        )
        req = source.checked(self.paths["native"] / "request.json", r["request"])
        verify(req["identity"] == self.identity and req["commit"] == r["commit"], "wrong native request")

    def annotate(self, record):
        """Keep the actual D9 provenance distinct from the selector used by the older shared modules."""
        meta = self.db.record
        verify(all(record[k] == meta[k] for k in ("runtime", "physics")), "wrong producer runtime")
        record.update({k: v for k, v in meta.items() if k not in ("runtime", "physics")})
        record["legacy_failure"] = self.rejection_pin()[1]

    def rejection_pin(self):
        return "physical-01", self.db.rows[self.site]["physical-01"][1]

    def inputs(self, last):
        verify(last in store.ENDS, "weather cutoff")
        parts = []
        for end in store.ENDS:
            block = self.block(end)
            events = domain.forcing_events(block["istp"], block["temp_air"], block["precip_snow"])
            if events:
                raise domain.OutOfDomain(events[0])
            parts.append(block)
            if end == last:
                break
        days = teacher50_source.check_weather(
            teacher50_source.join(parts), self.weather["years"][: last - 1960], self.start
        )
        return self.start, days

    def full(self):
        previous, stock, chunks = "-", 0.0, []
        for year in store.YEARS:
            key = str(year)
            folder = self.paths["native"] / key
            pin = self.ref["years"][key]
            row, daily, _, _ = pairs.native_year(folder, year, self.weather, pin, previous, stock)
            if year == 1961:
                cold = row["cold"]
                verify(
                    cold["mode"] == "cold_start_no_restart"
                    and cold["first_istp"] == 1
                    and cold["initial_carbon"] == row["initial"] == 0
                    and cold["pre_main_lai"] == 0
                    and cold["pre_main_veget"] == 1
                    and sha((folder / "step1.pkl").read_bytes()) == cold["first_half_hour_sha"],
                    "cold native boundary",
                )
            previous, stock = pin, float(daily[-1, 6])
            chunks.append(daily)
        result = domain.Series("full_jax", self.identity, 1, 876000, np.concatenate(chunks))
        result.check("full_jax", self.identity)
        return result
