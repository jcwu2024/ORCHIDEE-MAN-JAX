"""Read only the approved v6 windows. Keep reference arrays separate from model inputs."""

import json
import sqlite3
from contextlib import closing
from typing import NamedTuple

import numpy as np

from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference

from .audit_v6 import EDGES, MANIFEST, SITES, SLOW, V6, digest, extract, read_year, require
from .carbon_audit import demand_parts, invert, settings
from .turnover_audit import root_limits

WINDOWS = {
    "ordinary": (SITES[2], 1963, 1963, 1),
    "shortfall": (SITES[1], 1990, 1990, 12),
    "transition": (SITES[2], 1968, 1972, 1),
}


class Window(NamedTuple):
    states: np.ndarray
    params: np.ndarray
    forcing: np.ndarray
    reference: dict
    lengths: np.ndarray
    sources: list

    def inputs(self, count):
        require(0 < count <= len(self.lengths), "months")
        lengths = self.lengths[:count]
        padded = np.zeros((count, 31, self.forcing.shape[1] + 1))
        mask = np.arange(31) < lengths[:, None]
        padded[mask, :-1] = self.forcing[: lengths.sum()]
        padded[~mask, :-1] = self.forcing[0]  # finite inactive branch also under vmap
        padded[:, :, -1] = mask
        return self.states[0], self.params, padded


def parameters(ref):
    settings(ref)
    deck = {
        k.strip(): v.strip()
        for x in ref.used_run_def.read_text().splitlines()
        if "=" in x and not x.strip().startswith("#")
        for k, v in [x.split("=", 1)]
    }
    expected = {"F_FRUIT": 0.025, "MIN_LTOLSR": 0.2, "MAX_LTOLSR": 0.5, "Z_NITROGEN": 0.2}
    pft = {
        "SLA": 0.0153,
        "SLA_MAX": 0.0153,
        "SLA_MIN": 0.0153,
        "S0": 0.35,
        "R0": 0.35,
        "LAI_MAX": 12,
        "EXT_COEFF": 0.5,
        "ECUREUIL": 0,
        "ALLOC_AGR_ST": 0.25,
        "ALLOC_AGR_PN": 0.05,
        "ALLOC_MAX": 0.8,
        "DEMI_ALLOC": 5,
        "TAU_FRUIT": 90,
        "LEAFAGECRIT": 730,
    }
    expected.update({k + "__00014": v for k, v in pft.items()})
    for k, v in expected.items():
        require(float(deck[k]) == v, k)
    return np.array([float(deck[k + "__00014"]) for k in ("ALLOC_MIN", "RESIDENCE_TIME")])


def load_window(root, archive, name, *, extra_fields=None, window=None):
    raw = (root / "runtime/outputs/training/pft14-daily-teacher-v6/dataset_manifest.json").read_bytes()
    require(
        digest(raw) == MANIFEST
        and json.loads((archive / "teacher-storage.json").read_bytes())["dataset_manifest_sha256"] == MANIFEST,
        "manifest",
    )
    manifest = json.loads(raw)
    contract = manifest["markov_contract"]
    require(manifest["teacher_git_head"] == V6 and contract["active_pft_indices"] == [0, 13], "v6 contract")
    site, start, end, month = WINDOWS[name] if window is None else window
    ref = resolve_paper_landpoint_reference(root, site)
    require(ref.layout == "raw_server_copy", "layout")
    params = parameters(ref)
    deck_hash = digest(ref.used_run_def.read_bytes())
    states, inputs, refs, sources = [], [], [], []
    path = archive / "points" / (site + ".sqlite")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        for year in range(start, end + 1):
            (row,) = [r for r in manifest["shards"] if r["landpoint_id"] == site and r["year"] == year]
            if sources:
                require(row["preceding_checkpoint_sha256"] == sources[-1]["checkpoint_sha256"], "year boundary")
            sources.append(
                dict(
                    window=name,
                    site=site,
                    year=year,
                    deck=deck_hash,
                    **{k: v for k, v in row.items() if k.endswith("_sha256")},
                )
            )
            z = read_year(db, row, manifest["markov_contract_sha256"])
            d = extract(z, contract)
            parts = demand_parts(z, contract)
            inv, _ = invert(d, parts, settings(ref))
            (clock,) = [r for r in contract["state_leaves"] if r["key"] == SLOW + ".when_growthinit"]
            require(
                clock["shape"] == [1, 2] and (z["state_trajectory"][:, clock["start"] + 1] >= 30).all(),
                "growth initialization",
            )
            require(not z["state_discrete__" + SLOW + ".senescence"][:, 0, 1].any(), "senescence")
            require((d["biomass"][:, 0] > 1e-8).all() and (d["biomass"][:, 3] > 0).all(), "occupied tree")
            np.testing.assert_allclose(d["lai"], 0.0153 * d["biomass"][:, 0], rtol=0, atol=1e-12)
            offset = EDGES[month - 1] if year == start else 0
            state = np.column_stack((d["biomass"], d["age"], d["leaf_age"], d["leaf_frac"]))[offset:]
            if states:
                np.testing.assert_array_equal(state[0], states[-1][-1])
            states.append(state[1:] if states else state)
            resource = root_limits(z, contract, d)[1]
            inputs.append(np.column_stack((d["GPP"], parts, resource))[offset:])
            refs.append(
                dict(
                    allocation=inv["alloc"],
                    draw=inv["draw"],
                    credit=inv["repair"],
                    dead=d["bm_to_litter"][1:],
                    turnover=d["turnover_daily"][1:],
                    maintenance=d["MAINT_RESP"],
                    growth=d["GROWTH_RESP"],
                    npp=d["NPP"],
                    agb=d["AGB"][1:],
                    bgb=d["BGB"][1:],
                )
            )
            if extra_fields is not None:
                refs[-1].update(extra_fields(z, contract, d))
    reference = {k: np.concatenate([r[k] for r in refs])[EDGES[month - 1] :] for k in refs[0]}
    lengths = np.tile(np.diff(EDGES), end - start + 1)[month - 1 :]
    return Window(np.concatenate(states), params, np.concatenate(inputs), reference, lengths, sources)
