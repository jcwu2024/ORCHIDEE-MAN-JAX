"""Readable disposition, reference gaps and effect sizes, independent of teacher registration.

End-of-run tails use absolute Mg dry matter/ha for display only. Exact signs,
the original paper, D7 and strict decisions all remain separately available.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import certify, evidence, ledger, synthesis
from . import inventory as inv

SOIL = "f453790962ab52cc7eac03c3119ababdae151c1b0d82b473077cfb012463fbda"
STOCK = synthesis.STOCK
PANEL = (
    ("site", "完整站号"),
    ("role", "隔离组"),
    ("longitude", "经度"),
    ("latitude", "纬度"),
    ("usda", "USDA"),
    ("stage", "双程"),
    ("decision", "同参用途"),
    ("paper_check", "论文年均"),
    ("pair_check", "当前完整 JAX 数值比较"),
    ("same_jan_forcing", "历年首日驱动一致"),
    ("first_day_failed_years", "首日不一致年数"),
    ("aux_weather_mismatch_years", "另对旧物理输入包的半小时摘要差异年数"),
    ("simultaneous_strict", "输入输出合格"),
    ("route_now", "严格参照路径"),
    ("trigger", "首因"),
    ("first_year", "年"),
    ("first_day", "年内日"),
    ("from_k", "起步"),
    ("to_k", "止步"),
    ("stop_value", "越界值"),
    ("leaf_after", "退出叶碳"),
    ("end_AGB", "末 AGB"),
    ("end_BGB", "末 BGB"),
    ("growth_2010_AGB", "末年增 AGB"),
    ("growth_2010_BGB", "末年增 BGB"),
    ("net_1996_2010_AGB", "后15年净增 AGB"),
    ("net_1996_2010_BGB", "后15年净增 BGB"),
    ("paper_end_delta_AGB", "对论文末差 AGB"),
    ("paper_end_delta_BGB", "对论文末差 BGB"),
    ("current_end_AGB", "对完整末差 AGB"),
    ("current_end_BGB", "对完整末差 BGB"),
    ("current_peak_inc_AGB", "对完整年增差峰 AGB"),
    ("current_peak_inc_BGB", "对完整年增差峰 BGB"),
    ("current_net15_AGB", "对完整后15年净增差 AGB"),
    ("current_net15_BGB", "对完整后15年净增差 BGB"),
    ("flags", "复核提示"),
    ("neg", "负 GPP 日"),
    ("zero", "零 GPP 日"),
    ("zero_flips", "对完整零日错位"),
    ("thermal_steps", "热过渡步"),
    ("hydro_steps", "正水文冰步"),
    ("dry_days", "无光水共现日"),
    ("old_train", "原 D9"),
    ("reader_evidence", "旧读取证据"),
    ("certified_50y_supervision", "50年监督认证"),
    ("paper_points", "年均通过数"),
    ("paper_series", "序列通过数"),
    ("paper_full_annual", "完整对论文通过"),
    ("daily_first", "首次日量超限序号"),
    ("daily_over", "逐日超绝差天数"),
    ("bad_full_boundary", "状态超限数"),
    ("full_daily_max_GPP", "逐日 GPP 绝差峰"),
    ("full_daily_max_NPP", "逐日 NPP 绝差峰"),
    ("compact_host", "统一平台"),
    ("full_host", "完整平台"),
    ("readback", "读回包"),
)
STATUS = {
    "completed": "完成",
    "physical_exit": "运行退出",
    "forcing_excluded": "入口超域",
    "task_error": "程序中断",
    "audit_failed": "审计拒绝",
}
CAUSE = {
    "first_air": "先低温",
    "first_snow": "先降雪",
    "soil_at_or_below_zero": "土温过零或到零",
    "leaf_floor": "微量叶碳",
    "soil_balance": "土壤水残差",
    "icy_year_boundary": "年界相态",
    "": "",
}
USES = {
    "weather_mismatch": "首日驱动不一致，仅查差",
    "strict": "严格研究参照",
    "D7_only": "仅 D7 用途对照",
    "paper_disagrees": "隔离年均分离",
    "full_disagrees": "隔离轨迹分离",
    "paper_only": "仅论文年均复现",
    "paper_and_partial": "年均与六列对照",
    "partial_disagrees": "隔离部分超限",
    "D7_biomass_only": "仅生物量研究",
}
PAIR = {
    "strict": "数值通过",
    "D7_only": "严格未过，D7 两项过",
    "D7_biomass_only": "仅 D7 生物量",
    "partial_pair": "六列，未做十列判定",
    "divergence": "未达 D7 双项",
    "no_current_full": "缺参照",
    "": "无全期配对",
}


def comparison_route(r):
    """Availability is based on the primary trajectory's own comparison with Fortran."""
    if r["needs_driver_resolution"] == "True":
        return "先对齐驱动，仅查差"
    if r["simultaneous_strict"] == "True" and r["paper_annual"] == "True" and r["paper_full_annual"] == "True":
        return "同参严格通过"
    if r["paper_full_annual"] == "False":
        return "完整也超限，仅查差"
    if r["full_fields"] == "6":
        return "仅有六列，待补"
    if r["full_fields"] == "10" and r["paper_full_annual"] == "True":
        return "有完整日参照可用"
    return "待补完整参照"


def flag(r):
    """No new acceptance rule. These flags help readers distinguish scale and evidence."""
    if r["integrated"] != "True":
        return []
    flags = []
    if r["needs_driver_resolution"] == "True":
        flags.append("年首日驱动不一致")
    if r.get("aux_weather_mismatch_years") and int(r["aux_weather_mismatch_years"]) > 0:
        flags.append("两平台物理输入包有差异")
    for key, name in (
        ("paper_end_delta_", "论文末差"),
        ("paper_increment2010_delta_", "论文末年增差"),
        ("current_end_", "完整末差"),
        ("current_peak_inc_", "完整年增差峰"),
        ("current_net15_", "完整后15年差"),
    ):
        if any(r.get(key + k) and abs(float(r[key + k])) > 1 for k in STOCK):
            flags.append(name + "超1")
    for k in STOCK:
        if r["paper_growth_sign_flipped_" + k] == "True":
            flags.append("论文末年增异号" + k)
        if int(r.get("current_annual_flips_" + k) or 0) > 0:
            flags.append("完整年增异号" + k)
        if r.get("current_net15_flipped_" + k) == "True":
            flags.append("完整后15年异号" + k)
    if int(r.get("zero_flips") or 0):
        flags.append("零日错位")
    return flags


def translate(r):
    a = dict(r)
    a.update(
        stage=STATUS.get(r["status"], "待检"),
        decision=USES.get(r["use"], "暂无全期结论"),
        pair_check=PAIR[r["pairs"]],
        route_now=comparison_route(r),
        paper_check={"True": "通过", "False": "超限", "": "未比"}[r["paper_annual"]],
        flags="、".join(flag(r)),
        trigger=CAUSE.get(r["first_reason"], r["first_reason"]),
    )
    if r["status"] in ("task_error", "audit_failed"):
        a["trigger"] = r["error"]
    return {label: a.get(k, "") for k, label in PANEL}


def prior_water(root, rows):
    """The old within-day time is not transplanted into the new daily extremum."""
    h = root / inv.ROOT / "20261228-teacher-readiness/soil_terms-01/run.json"
    raw = json.loads(inv.pinned(h, SOIL))
    verify(raw["candidate_revision"] == inv.RC and raw["coverage"] == "old_warm_entry_only", "historic horizon")
    output = []
    for s, d in raw["sites"].items():
        x = rows[s]
        verify(x["role"] == "train" and x["usda"] == "1", "prior water")
        z = d["through_failure"][str(d["step"])]
        verify(
            all(a["bits_different"] == 0 and a["passed"] for a in d["control"].values())
            and z["rejected"]
            and z["implicit_drain"] < 0
            and z["drain"] == z["runoff"] == 0
            and z["ledger"] > 1.0e-8
            and all(not a["rejected"] for k, a in d["through_failure"].items() if int(k) < d["step"]),
            "old control",
        )
        aligned = x["first_reason"] == "soil_balance" and int(x["from_k"]) <= d["clock"] <= int(x["to_k"])
        output.append(
            dict(
                site=s,
                old_step=d["step"],
                old_clock=d["clock"],
                old_implicit=z["implicit_drain"],
                old_observed=z["ledger"],
                old_before=z["used"],
                old_after=z["bottom_after"],
                old_zero=z["bottom_zero"],
                old_unchanged=sum(a["values"] for a in d["control"].values()),
                new_status=x["status"],
                new_cause=x["first_reason"],
                first_year=x["first_year"],
                first_day=x["first_day"],
                new_low_k=x["from_k"],
                new_high_k=x["to_k"],
                new_daily_peak=x["stop_value"] if x["first_reason"] == "soil_balance" else None,
                same_day=aligned,
                new_step=x["first_step"],
            )
        )
    return output


def estimate(rows):
    n = len(rows)
    good = [r for r in rows if r["integrated"] == "True"]

    def sites(key):
        return sum(r[key] == "True" for r in rows)

    return dict(
        total=n,
        completed=len(good),
        air_or_snow=sum(r["status"] == "forcing_excluded" for r in rows),
        leaf=sum(r["first_reason"] == "leaf_floor" for r in rows),
        soil=sum(r["first_reason"] == "soil_at_or_below_zero" for r in rows),
        water=sum(r["first_reason"] == "soil_balance" for r in rows),
        paper_passed=sites("paper_annual"),
        paper_missed=len(good) - sites("paper_annual"),
        sign_2010=sum(any(r["paper_growth_sign_flipped_" + k] == "True" for k in STOCK) for r in good),
        end_gt1=sum(any(abs(float(r["paper_end_delta_" + k])) > 1 for k in STOCK) for r in good),
        current_strict_scope=sum(bool(r["full_strict"]) for r in good),
        outputs_passed=sites("full_strict"),
        drivers_mismatched=sites("needs_driver_resolution"),
        same_input_pairs=sites("same_input_pair"),
        strict_passed=sites("simultaneous_strict"),
        same_input_d7=sites("simultaneous_d7"),
        d7_both=sum(r["d7_biomass"] == r["d7_processes"] == "True" for r in good),
        dry_gt365=sum(int(r["dry_days"]) > 365 for r in good),
        neg=sum(int(r["neg"]) > 0 for r in good),
        thermal=sum(int(r["thermal_steps"]) > 0 for r in good),
        ice=sum(int(r["hydro_steps"]) > 0 for r in good),
        zero_flip=sum(int(r["zero_flips"] or 0) > 0 for r in good),
        full_missing=sum(r["full_fields"] != "10" for r in rows),
        available_reference=sites("paper_full_annual"),
        certified=sites("certified_50y_supervision"),
    )


def environment(rows):
    partition = {
        "texture": lambda r: "1,2" if r["usda"] in ("1", "2") else "3,4,5,7",
        "dry_gt365": lambda r: int(r["dry_days"]) > 365 if r["dry_days"] else None,
        "usda_by_dry_gt365": lambda r: r["usda"] + "/" + str(int(r["dry_days"]) > 365) if r["dry_days"] else None,
        "role": lambda r: r["role"],
        "d9": lambda r: r["old_train"] or None,
        "reference_role": lambda r: comparison_route(r),
        "ref_full": lambda r: r["paper_full_annual"] or None,
        "current_fortran": lambda r: r["paper_annual"] or None,
        "old_paper_by_new": lambda r: (
            (r["paper_C108"] + "/" + r["paper_annual"]) if r["paper_C108"] and r["paper_annual"] else None
        ),
        "annual_health": lambda r: r["use"],
        "gpp_sign": lambda r: int(r["neg"]) > 0 if r["neg"] else None,
    }
    for k, f in partition.items():
        for key in sorted({f(r) for r in rows if f(r) is not None}):
            yield dict(group=k, level=key, **estimate([r for r in rows if f(r) == key]))


def tails(rows):
    """Magnitude of positive and negative errors and direction reversals with denominators."""
    for field in (
        "paper_end_delta",
        "paper_increment2010_delta",
        "current_end",
        "current_peak_end",
        "current_peak_inc",
        "current_net15",
        "current_net49",
        "current_growth5_peak",
        "old_end",
        "old_peak_inc",
        "old_net15",
        "old_net49",
        "native_paper_end",
        "C108_paper_end",
    ):
        for stock in STOCK:
            metric = field + "_" + stock
            observations = [(r["site"], float(r[metric])) for r in rows if r.get(metric)]
            if not observations:
                continue
            values = np.asarray([x for s, x in observations])
            high = observations[int(values.argmax())]
            low = observations[int(values.argmin())]
            yield dict(
                metric=metric,
                **synthesis.quantiles(abs(values).tolist()),
                mean_signed=float(values.mean()),
                rmse=float(np.sqrt((values**2).mean())),
                gt1=int((abs(values) > 1).sum()),
                gt5=int((abs(values) > 5).sum()),
                gt10=int((abs(values) > 10).sum()),
                max_signed=high[1],
                max_site=high[0],
                min_signed=low[1],
                min_site=low[0],
            )


def run(root, source, dest):
    dest.mkdir(exist_ok=True)
    h = json.loads((source / "summary.json").read_bytes())
    verify(h["plan"] == inv.PLAN and not (h["train"] or h["release"]), "physical scope")
    tab = inv.pinned(source / "stations-669.tsv", h["files"]["stations-669.tsv"])
    station = certify.keyed(certify.table(tab))
    verify(len(station) == 669 and sum(r["role"] == "test" for r in station.values()) == 150, "site list")
    rows = list(station.values())
    public = [translate(r) for r in rows]
    impact = [
        a
        for a, r in zip(public, rows, strict=True)
        if flag(r) or r["paper_annual"] == "False" or r["pairs"] == "divergence" or r["use"] == "partial_disagrees"
    ]
    controls = prior_water(root, station)
    valid = [r for r in rows if r["integrated"] == "True"]
    statistics = dict(
        stations=estimate(rows),
        routes=dict(Counter(comparison_route(r) for r in rows)),
        uses=dict(Counter(r["use"] for r in rows)),
        impact_count=len(impact),
        flags=dict(Counter(f for r in valid for f in flag(r))),
        urgency=dict(Counter((r["role"] + "/" + r["status"]) for r in rows if r["full_fields"] != "10")),
        signed_coverage=sum(r["signed_record"] == "True" for r in valid),
        outside_nonnegative=sum(int(r["neg"]) == 0 and r["paper_annual"] == "False" for r in valid),
        missing_daily=sum(r["full_fields"] == "0" for r in rows),
        soil_controls=SOIL,
        source=sha(tab),
        final=h["final"],
        training=False,
        files={},
    )
    if h["final"]:
        verify(all(r["status"] in STATUS for r in rows), "unterminated")
        verify(statistics["stations"]["completed"] == h["decisions"]["paper_compared"], "denominator")
    for name, data in (
        ("overview-669.tsv", public),
        ("effects.tsv", impact),
        ("prior-water.tsv", controls),
        ("conditions.tsv", list(environment(rows))),
        ("effect-sizes.tsv", list(tails(rows))),
    ):
        payload = ledger.table(data)
        if name in ("overview-669.tsv", "effects.tsv"):
            # Excel can detect UTF-8 from the BOM. The machine-readable source has no locale assumptions.
            payload = b"\xef\xbb\xbf" + payload
        verify(len(certify.table(payload)) == len(data), "table readback")
        statistics["files"][name] = evidence.write_once(dest / name, payload)
    print(
        evidence.write_once(dest / "outcomes.json", ledger.dump(statistics)),
        statistics["routes"],
        statistics["stations"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "dest"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.root, a.source, a.dest)
