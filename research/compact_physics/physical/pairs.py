"""Read approved original-parameter physics only. Never promote a partial ledger.

The 28-day archive comparisons use the original alignment functions and
tolerances. The two 7-day, six-column sources have no complete clock or
state projection. These remain descriptive even with a perfect match.
"""

import numpy as np

from research.monthly_coarse_graining import bridge_cold_audit, hybrid_run
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import eco_handoff
from ..global_validation import baseline, oracle, references
from ..renewal import alignment, records
from ..winter import paired
from . import archive_view, reference, window_review

CACHE = "ea204b316bd00840ccb909943e498ce333f302011555ee465c8c380b7f752fcc"
CODE = "90b30d9a7d7b11fdc0447c9ec459e8a3558b1cf8"
READS = {
    "181.0-097.0": (0, "6ff50d9f7167e9f8ff19ac53330e6c3d78f08b26184d73e42f65486ba841c4bc"),
    "185.0-097.0": (1, "f728f74ce71a57752be0623a56d570db3685c0db601839b67e936656e6d1c4ea"),
}
PROBES = {"231.0-115.0": "1bcbeb491fac5dcd8387f7afe03610e8d8b361dca1fa38aef8464e1aae9f52bb", **window_review.OLD}


def earlier(campaign, k):
    if k in READS:
        return campaign.parent / "20261230-source-water/results/nine-01/train" / k, reference.PINS[k]
    branch = "panel-01" if k == "231.0-115.0" else "probes-01"
    return campaign.parent / "20261229-candidate-95/results" / branch / "train" / k, PROBES[k]


def control(campaign, doc, payload):
    """Confirm that a targeted diagnostic applies to this version. Never insert its values."""
    k = doc["key"]
    folder, pin = earlier(campaign, k)
    ref = records.data(folder / "run.json", pin)
    verify(
        doc["role"] == ref["input"]["role"] == "train" and ref["key"] == k and ref["status"] == "complete",
        "original control scope",
    )
    mismatch = [j for j in doc["input"] if j != "days_digest" and doc["input"][j] != ref["input"].get(j)]
    test = {}
    for name in ("first", "jan", "dec"):
        test[name] = records.tree_signature(alignment.by_stage(payload, name)) == ref["files"][name]["arrays"]
    h = records.load(folder, ref, "history")
    for name in (
        "days",
        "uncut",
        "vegetation",
        "clock",
        "bits",
        "supply_end",
        "supply_first",
        "growth_water",
        "swe_end",
        "ice_end",
        "uptake",
        "leaf",
        "carbon_first",
    ):
        if name == "leaf":
            arr = h["carbon"][:, 0]
        elif name == "carbon_first":
            arr = h["carbon"][:730]
        else:
            arr = h[name] if name in ("days", "uncut", "vegetation") else h[name][:730]
        test[name] = records.tree_signature({name: arr}) == records.tree_signature({name: payload[name]})
    return dict(old=ref["code"], pin=pin, input_changes=mismatch, equal=test, exact=not mismatch and all(test.values()))


def fresh(home, key):
    """Read each newly integrated full site and project only station-owned numerical fields."""
    index, pin = READS[key]
    r = records.data(home / f"read-{index}.json", pin)
    verify(
        r["site"] == key and r["job"] == "17805489" and r["code"] == CODE and r["days"] == 18250 and not r["release"],
        "new reference",
    )
    p = home / key
    m, table, token = reference.readback(p, CODE, key, False, r["pin"])
    source = m["input"]
    verify(m["through"] == 2010 and len(source["weather"]) == 50 and source["role"] == "train", "incomplete run")

    def table_at(name):
        return reference.pkg.read_npz(p / (name + ".npz"), m["files"][name])

    fields = {"first." + k: v[None] for k, v in table_at("origin").items()}
    columns = {}
    for y in range(1961, 2011):
        z = table_at(f"y-{y}")
        for section, tag in (("first", "jan"), ("last", "dec")):
            for n, v in alignment.by_stage(z, section).items():
                columns.setdefault(tag + "." + n, []).append(v)
    fields.update({k: np.stack(v) for k, v in columns.items()})
    meta = dict(
        site=key,
        role="train",
        ledger=sha(table.tobytes()),
        engine=references.ENGINE,
        platform="Linux",
        pin=token,
        compatibility=[],
        effective=source["effective"],
        deck=source["deck"],
        signature=records.tree_signature(fields),
        wall_s=m["wall_s"],
        cpu_s=m["cpu_s"],
        rss_kib=m["rss_kib"],
        source=[
            dict(year=x["year"], co2=x["co2"], forcing_sha256=x["original_sha"], first_forcing=x["first_forcing"])
            for x in source["weather"]
        ],
    )
    return meta, fields, table, source


def six(full, col):
    verify(full.shape == (18250, 6) and col.shape == (18250, 10) and np.isfinite(full).all(), "six daily fields")
    gaps = abs(col[:, :6] - full)
    zeros = (full[:, 0] == 0) != (col[:, 0] == 0)
    signs = np.sign(full[:, 0]) != np.sign(col[:, 0])
    return dict(
        values=int(gaps.size),
        peak=gaps.max(0).tolist(),
        over=int((gaps > 1e-8).sum()),
        zero_mismatch=int(zeros.sum()),
        signs=int(signs.sum()),
        columns=list(hybrid_run.FIELDS[:6]),
        all_six=not (np.any(gaps > 1e-8) or np.any(signs)),
        matched=False,
        reason="no complete endpoint or forcing fingerprint",
    )


def compare(meta, fields, full, inputs, payload):
    verify(
        meta["ledger"] == sha(full.tobytes()) and meta["signature"] == records.tree_signature(fields),
        "different reference values",
    )
    gaps = alignment.check_origin(inputs, meta)
    col = payload["days"]
    np.testing.assert_allclose(col[0, 7], full[0, 7], rtol=0, atol=1e-12)
    summary = paired.summary(full, col)
    day = bridge_cold_audit.ten(full, col)
    usage = dict(daily=day)
    state = alignment.state_match(fields, *(alignment.by_stage(payload, s) for s in ("first", "jan", "dec")), usage)
    budget = eco_handoff.budget(full, col, usage)
    checks = dict(
        daily=summary["daily_ok"] and day["passed"],
        annual=not state["over"],
        root_mask=not state["mask"],
        carbon=summary["full_budget"]["all_ok"] and summary["compact_budget"]["all_ok"],
    )
    first = alignment.earliest(
        full, dict(days=col, carbon=payload["leaf"][:, None], uncut=payload["uncut"], vegetation=payload["vegetation"])
    )
    return dict(
        first_weather_differences=gaps,
        calendar_match=not gaps,
        summary=summary,
        daily=day,
        states=state,
        checks=checks,
        numeric=all(checks.values()),
        matched=all(checks.values()) and not gaps,
        use_budget=budget,
        growth=paired.growth(full, col),
        first_difference=first,
        terminal_gap=(col[-1, 2:4] - full[-1, 2:4]).tolist(),
    )


class Archive:
    def __init__(self, campaign):
        self.home = campaign
        self.old = campaign.parent / "20261228-compact-669"
        self.cache = campaign / "packet-read-01"
        self.group = archive_view.load(self.cache, CACHE)
        self.plan, origins, official = references.read(campaign.parents[3], self.old)
        self.keys = set(official) | set(READS)
        verify(
            set(self.group["items"]) == set(origins) and not self.group["failures"] and len(self.keys) == 67,
            "reference scope",
        )

    def pairing(self, doc, payload, paper):
        k = doc["key"]
        role = doc["role"]
        row = self.plan["sites"][k]
        verify(role == row["isolation"] and role in ("train", "dev") and k in self.keys, "reference isolation")
        inp = doc["input"]
        if k in READS:
            meta, fields, full, source = fresh(self.home / "paired-01", k)
            reference.verify_origin(k, source, doc)
            origin = "paired-01"
        else:
            m, full = baseline.native(self.old, row)
            if k in self.group["items"]:
                meta, fields = archive_view.read_group(self.group, self.cache, role, k)
                verify(
                    meta["pin"] == m["pin"] and meta["source"] == m["source"] and m["effective"] == meta["effective"],
                    "separate archives",
                )
            else:
                verify(m["schema"] == "7d" and k in self.group["daily_only"], "unsupported daily ledger")
                meta, fields = m, None
            origin = "existing"
        means = oracle.year_means(full)
        vals = full[364::365, 2:4]
        verify(meta["role"] == role and inp["executed"] == meta["effective"], "deployment")
        result = dict(
            site=k,
            role=role,
            reference=meta["pin"],
            platform=meta["platform"],
            source=origin,
            engine=references.ENGINE,
            columns=full.shape[1],
            full_paper=oracle.original_score(means, paper),
            full_ends=vals.tolist(),
            full_means=means.tolist(),
            compatibility=meta.get("compatibility"),
            deck_filter=inp["deck"] == meta.get("deck"),
            matched=False,
            release=False,
        )
        if fields is None:
            result["partial"] = six(full, payload["days"])
        else:
            result.update(compare(meta, fields, full, inp, payload))
            if k in READS:
                result["new_cost"] = {s: meta[s] for s in ("wall_s", "cpu_s", "rss_kib")}
        return result
