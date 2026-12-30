"""Make separate, human-readable physical result sheets and count changes.

Only archived physical readbacks enter this comparison. Old outcomes define
strata and NEVER contribute an endpoint or decision to the current run.
No target, training selection, new tolerance or model execution.
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import verify

from ..global_validation import inventory
from ..renewal import records
from . import metrics, verification
from .metrics import flag
from .route_audit import write_table
from .window_review import source

PREVIOUS = "f2e6fada8d8416e14a139803542664a55e0c7a2edf611256c408ee6b6d0976a0"
AUDIT = "dca52ad5c0d73ebfd2511d595b72597391a184a9d29f841007721b90f7acaffa"
REASONS = {
    "first_air": "初始低温入口",
    "first_snow": "降雪输入",
    "leaf_floor": "微量叶碳",
    "soil_balance": "土壤水账",
    "soil_at_or_below_zero": "土温至零",
    "ran_587ed91e": "完成",
}
CHANGE = {
    "remained": "保留通过",
    "regressed": "旧过本次超差",
    "improved": "旧超本次通过",
    "both_failed": "两版超差",
    "recovered_pass": "旧退出本次通过",
    "recovered_fail": "旧退出本次超差",
    "incomplete": "本次未完成",
}
SCOPES = ("train", "dev", "test")


def previous(folder):
    stations = source(folder / "stations-669.tsv", PREVIOUS)
    old = {r["site"]: r for r in stations}
    verify(
        len(stations) == len(old) == 669 and Counter(r["role"] for r in stations) == metrics.N,
        "historical physics strata",
    )
    archive = {}
    for r in source(folder / "annual-errors.tsv", AUDIT):
        model = r["model"]
        if model not in ("compact", "C108"):
            continue
        key = r["site"], model
        v = old[key[0]]
        verify(r["role"] == v["role"] and key not in archive, "historical annual identity")
        if model == "compact":
            verify(
                [r[k] for k in ("passed", "annual", "series", "first")]
                == [v[k] for k in ("paper_annual", "paper_points", "paper_series", "paper_first_fail")],
                "old compact decision",
            )
        else:
            verify(r["role"] != "test" and v["paper_C108"] == r["passed"], "historical C108")
        archive[key] = r
    for k, v in old.items():
        done = flag(v["integrated"])
        verify(
            done == ((k, "compact") in archive) == (not v["first_reason"])
            and (v["role"] != "test") == ((k, "C108") in archive),
            "old availability",
        )
    verify(
        sum(flag(r["integrated"]) for r in stations) == 574
        and sum(r["paper_annual"] == "True" for r in stations) == 524,
        "prior denominator",
    )
    return old, archive


def change(earlier, now):
    """None means not completed. Never convert a missing result to a failed science test."""
    if now is None:
        return "incomplete"
    if earlier is None:
        return "recovered_pass" if now else "recovered_fail"
    if earlier:
        return "remained" if now else "regressed"
    return "improved" if now else "both_failed"


def comparison(r, old, archive, prior, pair, detail):
    site = r["site"]
    active = flag(r["complete"])
    before = flag(old["paper_annual"]) if flag(old["integrated"]) else None
    now = flag(r["paper"]) if active else None
    water = flag(r["strict_water"]) if active else None
    role = r["role"]
    verify(
        old["site"] == site
        and old["role"] == role
        and old["usda"] == r["usda"]
        and all(float(old[k]) == float(r[k]) for k in ("latitude", "longitude"))
        and (old["first_reason"] or "ran_587ed91e") == r["prior"]
        and all(not flag(r[k]) for k in ("teacher", "release", "gradient", "assimilation")),
        "record ownership or release",
    )
    verify(
        (prior is not None) == (active and role != "test")
        and (pair is not None) == (detail is not None) == (active and flag(r["reference_available"]))
        and (role != "test" or not flag(r["reference_available"])),
        "unavailable or unexpected history",
    )
    item = dict(
        site=site,
        role=role,
        prior=r["prior"],
        old_platform=old["compact_host"],
        old=before,
        latest=now,
        delta=change(before, now),
        water=water,
        C108=flag(r["C108"]),
        rain_mm_year=float(old["rain_mm_yr"]),
        latitude=float(r["latitude"]),
    )
    if not active:
        return item
    first = r["first"]
    verify((int(r["annual"]) == 200) == (not first) and (int(r["warnings"]) == 0) == water, "evidence")
    item.update(
        warnings=int(r["warnings"]),
        first=first,
        first_fields=r["first_fields"],
        year_annual=int(r["annual"]),
        year_series=int(r["series"]),
        read=flag(r["read"]),
        under_mcr_steps=int(r["under_mcr"]),
    )
    if r["first_warning"]:
        year = 1961 + (int(r["first_warning"]) - 1) // 17520
        item["warn_year"] = year
        item["exceeded_before_warning"] = bool(first and int(first) < year)
    if prior:
        ref = archive[(site, "C108")]
        verify(
            [ref[k] for k in ("passed", "annual", "series", "first")]
            == [prior[k] for k in ("other_pass", "annual", "series", "first")]
            and set(ref["first_fields"].split()) == set(filter(None, prior["first_fields"].split(",")))
            and flag(prior["other_pass"]) == item["C108"]
            and flag(prior["candidate_pass"]) == now,
            "historical reference changed",
        )
        if first and prior["first"]:
            item["same_first"] = flag(prior["same_first_year"])
            item["same_fields"] = flag(prior["same_first_fields"])
    if before is not None:
        prev = archive[(site, "compact")]
        if first and prev["first"]:
            item["old_same_first"] = first == prev["first"]
            item["old_same_fields"] = set(r["first_fields"].split(",")) == set(prev["first_fields"].split())
        for f in metrics.STOCK:
            verify(float(old["paper_end2010_" + f]) == float(r[f + "_paper_2010"]), "different paper stock")
            item.update(
                {
                    "vs_old_" + f + "_" + tag: float(r[f + "_" + k]) - float(old[old_name + "_" + f])
                    for tag, k, old_name in (
                        ("end", "2010", "end"),
                        ("growth", "gain1", "growth_2010"),
                        ("net15", "gain15", "net_1996_2010"),
                    )
                }
            )
    item.update({f + "_late": float(r["paper_end_" + f + "_final"]) for f in metrics.STOCK})
    if pair:
        checked = metrics.pair_row(pair, detail)
        item["ref"] = checked["columns"]
        if item["ref"] == 10:
            item.update(
                first_weather=checked["first_weather"],
                deck=checked["deck_bytes"],
                matched=checked["matched"],
                numeric=checked["numeric"],
                reference_platform=checked["platform"],
                reference_science=flag(pair["native_paper"]),
                mask=checked["root_mask"],
                zero=checked["zero_gpp"] == 0,
                full_stock=checked["paired_stock"],
                full_process=checked["paired_process"],
            )
    return item


def vote(v):
    return "" if v is None else ("过" if v else "未过")


def brief(row, item, pair):
    """A compact view. Exact values remain in the separate role-specific readbacks."""
    name = item["site"]
    key = item.get("ref")
    if key is None:
        status = "无当期配对" if item["role"] != "test" else "仅独立物理"
    elif key == 6:
        status = "仅六列"
    elif not item["first_weather"]:
        status = "首日气象不同"
    else:
        status = "通过" if item["matched"] else "未过"
    entry = {
        "站号": name,
        "组": item["role"],
        "USDA": row["usda"],
        "旧版范围": REASONS[item["prior"]],
        "旧版论文": vote(item["old"]),
        "本次轨迹": row["status"],
        "截至年": row["through"],
        "退出读回": vote(flag(row["read"])),
        "原200值": row["annual"],
        "原4序列": row["series"],
        "本次论文": vote(item["latest"]),
        "新旧变化": CHANGE[item["delta"]],
        "严格水账": vote(item["water"]),
        "水警次数": item.get("warnings"),
        "水警首年": item.get("warn_year"),
        "论文首超年": item.get("first"),
        "首超项": item.get("first_fields"),
        "历史C108论文": vote(item["C108"]),
        "本期完整JAX配对": status,
        "完整JAX平台": item.get("reference_platform"),
        "十列及状态数值": vote(item.get("numeric")),
        "教师": "未认证",
    }
    if item["latest"] is not None:
        for f in metrics.STOCK:
            entry.update(
                {
                    f + "年均最大绝差": row[f + "_peak"],
                    f + "最大绝差年": row[f + "_year"],
                    f + "末值": row[f + "_2010"],
                    f + "末值减原生": row["paper_end_" + f + "_final"],
                    f + "末年增长": row[f + "_gain1"],
                    f + "末年增长减原生": row["paper_g1_" + f + "_final"],
                    f + "后15年净增": row[f + "_gain15"],
                    f + "后15年净增减完整JAX": pair["g15_" + f + "_final"] if pair else None,
                }
            )
    else:
        entry["退出原因"] = row.get("exit_reason") or row.get("reason", row["status"])
    return entry


def strata(rows):
    """Each category is descriptive. Climate splits are not model switches or admission rules."""

    def add(tag, name, group):
        v = list(group)
        if not v:
            return
        totals = Counter(t["delta"] for t in v)
        finished = [x for x in v if x["latest"] is not None]
        yield dict(
            factor=tag,
            group=name,
            n=len(v),
            complete=len(finished),
            old_pass=sum(t["old"] is True for t in v),
            new_pass=sum(bool(t["latest"]) for t in finished),
            water=sum(t["water"] for t in finished),
            paper_and_water=sum(t["water"] and t["latest"] for t in finished),
            both_c108_fail=sum(not x["C108"] and not x["latest"] for x in finished),
            only_compact=sum(not x["C108"] and x["latest"] for x in finished),
            only_c108=sum(x["C108"] and not x["latest"] for x in finished),
            first_known=sum("same_first" in x for x in finished),
            first_year=sum(x.get("same_first", False) for x in finished),
            first_year_fields=sum(x.get("same_first", False) and x.get("same_fields", False) for x in finished),
            **{k: totals[k] for k in CHANGE},
        )

    yield from add("panel", "all", rows)
    for key in ("role", "prior", "old_platform"):
        for group in sorted({x[key] for x in rows}):
            yield from add(key, group or "not_launched", (x for x in rows if x[key] == group))
    for var, cutpoints in (("abs_latitude", (0, 10, 20, 91)), ("rain_mm_year", (0, 500, 1000, 2000, np.inf))):
        for lo, hi in zip(cutpoints, cutpoints[1:]):
            yield from add(
                var,
                f"[{lo},{hi})",
                (x for x in rows if lo <= (abs(x["latitude"]) if var == "abs_latitude" else x[var]) < hi),
            )


def views(tables, details, old, archive):
    past = {r["site"]: r for r in tables.get("history", [])}
    pairs = {r["site"]: r for r in tables.get("pairs", [])}
    for r in tables["sites"]:
        site = r["site"]
        p = pairs.get(site)
        item = comparison(r, old[site], archive, past.get(site), p, details.get(site))
        yield item, brief(r, item, p)


def run(check, totals, pin, folder):
    derived = records.data(totals / "index.json", pin)
    header = records.data(check / "index.json", derived["verification"])
    verify(
        header["producer"] == derived["producer"] == verification.PRODUCER
        and header["reader"] == verification.READER
        and header["source"] == derived["source"]
        and header["plan"] == inventory.PLAN
        and not any(derived[k] for k in ("release", "teacher", "gradient", "assimilation"))
        and not header["release"]
        and set(header["groups"]) == set(SCOPES),
        "role manifest",
    )
    old, archive = previous(check.parent.parent / "20261228-compact-669/review/final")
    rows = []
    maps = {}
    for role in SCOPES:
        tables, details = metrics.read(check / role, header["groups"][role], role)
        one, small = zip(*views(tables, details, old, archive), strict=True)
        verify(len(one) == metrics.N[role], "role count")
        rows.extend(one)
        maps[role + "/compare"] = one
        maps[role + "/sites"] = small
    verify(len(rows) == len({r["site"] for r in rows}) == 669 and {r["site"] for r in rows} == set(old), "station keys")
    group = list(strata(rows))
    counts = source(totals / "counts.tsv", derived["tables"]["counts"]["sha"])
    all_sites = next(r for r in counts if r["section"] == "panel" and r["group"] == "all")
    for variable, reference in (
        ("complete", "complete"),
        ("new_pass", "paper"),
        ("water", "strict_water"),
        ("paper_and_water", "both"),
    ):
        verify(group[0][variable] == int(all_sites[reference]), "decision summary " + variable)
    for label in ("prior", "role", "old_platform", "abs_latitude", "rain_mm_year"):
        verify(sum(r["n"] for r in group if r["factor"] == label) == 669, "stratum lost")
    maps["changes"] = group
    folder.mkdir()
    files = {}
    for k, v in maps.items():
        path = folder / (k + ".tsv")
        path.parent.mkdir(exist_ok=True)
        files[k] = dict(rows=len(v), sha=write_table(path, v))
        verify(len(source(path, files[k]["sha"])) == len(v), "readback")
    doc = dict(
        files=files, latest=pin, archive=PREVIOUS, prior_errors=AUDIT, producer=header["producer"], release=False
    )
    return records.write(folder / "index.json", records.encode(doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("check", "totals", "pin", "out"):
        p.add_argument(name, type=str if name == "pin" else Path)
    a = p.parse_args()
    print(run(a.check.resolve(), a.totals.resolve(), a.pin, a.out.resolve()))
