"""Bind a nominal request to its own training input and full independent control."""

import csv
import json
import re
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import bridge_cold_audit as audit
from research.monthly_coarse_graining import bridge_cold_run as cold
from research.monthly_coarse_graining import compact_package as package
from research.monthly_coarse_graining import expand_direct, expand_plan, expand_results, hybrid_run
from research.monthly_coarse_graining import multisoil_common as common
from research.monthly_coarse_graining import multisoil_input as inputs
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import scope
from .domain import Series, forcing_events

D6 = bool(common.CAMPAIGN)
SITES = expand_plan.SITES if D6 else common.SITES
TABLE = "EXPAND_RUNS.tsv" if D6 else "MULTISOIL_RUNS.tsv"
YEARS = expand_direct.YEARS


def match_deck(root, site, weather, folder):
    """Recreate the original literal path in memory only. Never remap actual drivers."""
    proof, local = common.paper(root, site)
    expected = weather["paper"]
    original = audit.checked(folder / "1961/used_run.def", expected["deck"])
    verify(dict(proof, deck=expected["deck"]) == expected, "changed reference, parameters or config")
    old = Path(weather["module"]).parents[1] / "data/INPUTDIR_ZZ/PFT1860_mangr_025deg.nc"
    old_line = f"VEGETATION_FILE = {old.as_posix()}".encode()
    (local_line,) = [x for x in local.splitlines() if x.startswith(b"VEGETATION_FILE = ")]
    verify(
        local_line == f"VEGETATION_FILE = {root.resolve().as_posix()}/data/INPUTDIR_ZZ/{old.name}".encode(),
        "set ORCHIDEE_DATA_ROOT to the shared project data directory",
    )
    verify(b"\nIMPOSE_VEG = y\n" in local and local.replace(local_line, old_line) == original, "paper deck mismatch")
    return original, dict(
        original=expected["deck"],
        local=proof["deck"],
        local_assignment=local_line.decode(),
        original_assignment=old_line.decode(),
        imposed=True,
    )


def open_case(root, site):
    if site in scope.ATLAS:
        from .atlas.binding import Bound

        return Bound(root, site, scope.ATLAS[site])
    return Frozen(root, site)


class Frozen:
    def __init__(self, root, site):
        verify(site in SITES, "outside the registered training pilot")
        self.site = site
        self.parent = common.station(root, site)
        raw = (common.HERE / TABLE).read_bytes()
        self.table_sha = sha(raw)
        self.rows = [r for r in csv.DictReader(raw.decode().splitlines(), delimiter="\t") if r["site"] == site]
        self.pins = {}
        self.paths = {}
        self.records = {}
        self.weather = self.read("input")
        self.ref = self.read("native")
        self.deck, self.deck_record = match_deck(root, site, self.weather, self.paths["native"])
        verify(
            self.ref["paper"] == self.weather["paper"]
            and self.weather["initial_clock"] == 0
            and self.ref["runtime"] == self.weather["runtime"]
            and self.ref["last_clock"] == 876000
            and tuple(self.ref["years"]) == YEARS
            and len(self.weather["years"]) == 50,
            "native scope or identity",
        )
        self.identity = sha(
            json.dumps(
                dict(
                    site=site,
                    deck=self.weather["paper"]["deck"],
                    input=self.pins["input"],
                    arm="base",
                    physics=self.ref["physics"],
                    years=[1961, 2010],
                    cold=True,
                ),
                sort_keys=True,
            ).encode()
        )

    def inputs(self, last):
        start, days, _, _ = inputs.load(self.paths["input"], self.site, last=last, digest=self.pins["input"])
        return start, days

    def rejection_pin(self):
        failed = [r for r in self.rows if re.fullmatch(r"physical-\d{2}_failed", r["stage"])]
        if not failed:
            return None
        verify(
            D6 and len(failed) == 1 and not any(re.fullmatch(r"pairs-\d{2}", r["stage"]) for r in self.rows),
            "ambiguous interrupted or paired attempt",
        )
        return failed[0]["stage"].removesuffix("_failed"), failed[0]["sha256"]

    def read(self, name):
        (row,) = [r for r in self.rows if re.fullmatch(name + r"-\d{2}", r["stage"])]
        folder = self.parent / row["stage"]
        token = row["sha256" if D6 else "receipt"]
        record, pin = common.verified(folder, self.site, name, token)
        verify(record["backend"] == "cpu" and record["precision"] == "float64", "platform")
        verify(record["git"] == row["git" if D6 else "head_at_start"], "producer version")
        if D6:
            hashes = common.scripts(record["source"])
            for module in ("archive_panel", "compact_audit"):
                # git ls-files --eol on the producer was i/lf w/crlf for just these files.
                if module in hashes:
                    raw = (common.HERE / f"{module}.py").read_bytes()
                    hashes[module] = sha(raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
            verify(record["source"] == hashes, "D6 source mismatch")
        else:
            verify(sha(json.dumps(record["source"], sort_keys=True).encode()) == row["script_manifest"], "D5 code")
        self.pins[name], self.paths[name], self.records[name] = pin, folder, record
        return record

    def forcing(self):
        """Check the complete meteorological series, including snow, before conversion to Days."""
        events = {}
        low, high = np.inf, 0.0
        for i, end in enumerate(common.store.ENDS):
            item = self.weather["blocks"][str(end)]
            block = package.read_npz(self.paths["input"] / f"half-{end}.npz", item["half"])
            air, snow, clock = (block[k] for k in ("temp_air", "precip_snow", "istp"))
            verify(air.shape == (1825, 48) and clock[0, 0] == i * 87600 + 1, "weather block")
            for event in forcing_events(clock, air, snow):
                events.setdefault(event.reason, event)
            low, high = min(low, float(air.min())), max(high, float(snow.max()))
        return list(events.values()), dict(min_air_K=low, max_snowfall=high)

    def full(self):
        """Verify every annual link back to the original native cold first step."""
        folder = self.paths["native"]
        previous, stock, chunks = "-", 0.0, []
        for year, pin in self.ref["years"].items():
            f = folder / year
            if D6:
                row = json.loads(audit.checked(f / "year.json", pin))
                link = json.loads((f / "link.json").read_bytes())
                verify(link["annual"] == pin and link["previous"] == previous and link["year"] == int(year), "handoff")
                audit.checked(f / "used_run.def", self.weather["paper"]["deck"])
                audit.checked(f / "day1.pkl", row["first_sha"])
                audit.checked(f / "final.pkl", row["final"])
                verify([c["days"] for c in row["calls"]] == [28] * 13, "native blocks")
            else:
                # The D5 producer predates D6 campaign selection. Use its original
                # verified reader, including checks of the trusted local restart packets.
                row, days, _, _ = pairs.native_year(f, int(year), self.weather, pin, previous, stock)
                chunks.append(days)
                stock = days[-1, 6]
            if year == "1961":
                origin = row["cold"]
                verify(
                    origin["mode"] == "cold_start_no_restart"
                    and origin["first_istp"] == 1
                    and origin["initial_carbon"] == row["initial"] == 0,
                    "native cold start",
                )
                audit.checked(f / "step1.pkl", origin["first_half_hour_sha"])
            previous = pin
        if D6:
            series = expand_direct.native_series(folder, self.ref, self.weather)
        else:
            series = np.concatenate(chunks)
            np.testing.assert_allclose(series[0, 7], self.weather["seed_gC"], rtol=0, atol=1e-12)
            np.testing.assert_array_equal(series[1:, 7], 0)
            hybrid_run.audit(series, 0.0)
        return Series("full_jax", self.identity, 1, self.ref["last_clock"], series)

    def paired(self, native):
        """Recompute all daily and annual decisions. State counts use pinned D5/D6 pair reports."""
        pair = self.read("pairs")
        for stage in ("control", "labels", "physical"):
            self.read(stage)
        physical_run, _, daily, snapshots = physical.load(
            self.paths["physical"], self.site, self.pins["input"], pin=self.pins["physical"]
        )
        verify(physical_run["paper"] == self.weather["paper"], "candidate deck")
        series = cold.ledger(daily, self.weather["seed_gC"])
        native.check("full_jax", self.identity)
        expand_results.paired(native.days, series, self.records, self.pins)
        candidate = Series("compact", self.identity, 1, int(daily["clock"][-1]), series)
        return candidate, dict(pair, input_identity=self.identity), daily, snapshots
