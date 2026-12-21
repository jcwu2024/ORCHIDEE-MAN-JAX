"""Reproduce the four-mask scores and compare common complete training station cohorts."""

import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import bridge_swap as b
from . import bridge_swap_summary as bs
from . import bridge_trace, shared_score
from . import bridge_wide as w
from . import compact_package as package
from .compact_audit import read_json
from .delivery_capture import sha, verify
from .fit_water import scripts

COHORTS = ("long8", "other50", "all58")


def b3_reference(args, seed):
    folder = args.trace / "extended" / str(seed)
    seal = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", seal["run"])
    verify(
        seal["sites"] == 58
        and r["seed"] == seed
        and r["mode"] == "extended"
        and r["source"] == scripts(bridge_trace.SOURCES)
        and r["protocol"] == bridge_trace.PLAN_SHA,
        "B3 trace receipt",
    )
    scores, evidence = w.metric_receipt(args.metrics, seed, seal["run"], r["checkpoint"])
    return folder, r, scores, evidence


def wide_record(folder, seed):
    folder = folder / f"seed{seed}"
    raw = (folder / "run.json").read_bytes()
    r = json.loads(raw)
    verify(read_json(folder / "complete.json") == dict(run=sha(raw), sites=50), "wide completion")
    verify(
        r["source"] == scripts(w.SOURCES)
        and r["protocol"] == sha(w.PLAN.read_bytes())
        and r["seed"] == seed
        and r["mask_order"] == list(w.MASKS)
        and r["arms"] == list(b.ARMS)
        and len(r["sites"]) == 50
        and r["sites"] == list(r["results"]),
        "wide identity",
    )
    return folder, r


def score_arms(physical, predicted, shared):
    """Preserve individual finite-response arm errors, including directly summed Ra."""
    score = shared["shared"]
    physical_ra, predicted_ra = {}, {}
    for a in physical:
        v = shared_score.periods(physical[a])
        x = shared_score.periods(predicted[a])
        physical_ra[a] = v[4] + v[5]
        predicted_ra[a] = x[4] + x[5]
    errors = {a: predicted_ra[a] - physical_ra[a] for a in physical}
    rows = {}
    for arm in physical:
        traj = dict(score["trajectory"][arm], Ra=float(shared_score.rms(errors[arm]) / shared["Ra_scale"]))
        response = (
            dict(score["response"][arm], Ra=float(shared_score.rms(errors[arm] - errors["base"]) / shared["Ra_scale"]))
            if arm != "base"
            else {}
        )
        rows[arm] = {**{f"A.{k}": v for k, v in traj.items()}, **{f"D.{k}": response.get(k, "") for k in traj}}
    return rows


def score_packet(arrays, recorded):
    physical = {arm: arrays[f"physical.{arm}.obs"] for arm in b.ARMS}
    scores, arms = {}, []
    for bits in w.MASKS:
        predicted = {arm: arrays[f"{bits}.{arm}.obs"] for arm in b.ARMS if f"{bits}.{arm}.obs" in arrays}
        if set(predicted) == set(b.ARMS):
            scores[bits] = b.error_channels(physical, predicted)
            bs.numerics_close(scores[bits], recorded[str(bits)])
            arms.extend(
                dict(mask=bits, arm=arm, **row) for arm, row in score_arms(physical, predicted, scores[bits]).items()
            )
    return scores, arms


def baseline_readback(folder, trace_record, site, arrays, source, worker=None):
    """Re-read B3 daily observations and final state from the independent trace archive."""
    ticket = read_json(folder / site / "site.json", trace_record["receipts"][site])
    verify(
        ticket["site"] == site
        and ticket["case"] == source["case"]
        and ticket["report"] == source["report"]
        and ticket["reference"] == source["arms"],
        "B3 site identity",
    )
    result = []
    for arm in b.ARMS:
        entry = ticket["arms"][arm]
        if entry["status"] != "ok" or f"0.{arm}.obs" not in arrays:
            result.append(dict(arm=arm, fields=0, max_abs="", mismatch="", passed=False, trace_sha=""))
            continue
        trace = package.read_npz(folder / site / f"{arm}.npz", entry["sha"])
        actual = {"obs": arrays[f"0.{arm}.obs"], "clock": arrays["clock"]}
        prefix = f"0.{arm}.end."
        actual.update({"column." + k[len(prefix) :]: v for k, v in arrays.items() if k.startswith(prefix)})
        comparisons = {k: b.compare(trace[k], v) for k, v in actual.items()}
        if worker is not None:
            saved = worker["masks"]["0"][arm].get("control", {})
            verify(all(saved[k] == v for k, v in comparisons.items()), "B3 baseline proof reproduces")
        maximum = max(r["max_abs"] for r in comparisons.values())
        mismatch = sum(r["mismatch"] for r in comparisons.values())
        result.append(
            dict(
                arm=arm,
                fields=len(comparisons),
                max_abs=maximum,
                mismatch=mismatch,
                passed=mismatch == 0,
                trace_sha=entry["sha"],
            )
        )
    return result


def group_controls(rows, seed, site, mask, arm, record):
    for field, value in (record.get("control") or {}).items():
        key = (seed, site, mask, field)
        if key not in rows:
            rows[key] = dict(
                seed=seed,
                site=site,
                mask=mask,
                field=field,
                arms=0,
                count=0,
                exact=0,
                mismatch=0,
                max_abs=0.0,
                worst_arm="",
                first_failed_arm="",
                first_failed_index="",
            )
        r = rows[key]
        r["arms"] += 1
        for k in ("count", "exact", "mismatch"):
            r[k] += value[k]
        if value["max_abs"] > r["max_abs"]:
            r["max_abs"] = value["max_abs"]
            r["worst_arm"] = arm
        if value["mismatch"] and not r["first_failed_arm"]:
            r["first_failed_arm"] = arm
            r["first_failed_index"] = value["first_mismatch"]


def result_site(seed, cohort, site, record, arrays, trace_folder, trace_record, b3_score):
    scores, details = score_packet(arrays, record["scores"])
    readback = baseline_readback(
        trace_folder, trace_record, site, arrays, record["source"], worker=record if cohort == "other50" else None
    )
    baseline = [dict(seed=seed, cohort=cohort, site=site, **r) for r in readback]
    score_control = (
        {k: b.compare(b3_score[k], scores[0]["metrics"][k]) for k in ("A", "D")}
        if b3_score is not None and 0 in scores
        else {}
    )
    if cohort == "other50":
        verify(score_control == record["score_control"], "score control reproduces")
    all_pass = (
        set(scores) == set(w.MASKS)
        and len(score_control) == 2
        and all(v["passed"] for v in readback)
        and all(not r["mismatch"] for r in score_control.values())
        and all(record["masks"][str(bits)][arm]["gate"] for bits in w.MASKS for arm in b.ARMS)
    )
    if cohort == "other50":
        verify(all_pass == record["gated"], "wide gate reproduces")
    effects = None
    if all_pass:
        effects = {k: w.factorial({bits: v["metrics"][k] for bits, v in scores.items()}) for k in scores[0]["metrics"]}
        if cohort == "other50":
            bs.numerics_close(effects, record["attribution"])
    for metric, proof in score_control.items():
        baseline.append(
            dict(
                seed=seed,
                cohort=cohort,
                site=site,
                arm=f"score_{metric}",
                fields=1,
                max_abs=proof["max_abs"],
                mismatch=proof["mismatch"],
                passed=not proof["mismatch"],
                trace_sha="",
            )
        )
    return effects, [dict(seed=seed, cohort=cohort, site=site, **r) for r in details], baseline


def read(args):
    reports, complete, membership, attempts, controls, arm_rows, baseline, status = {}, {}, {}, [], {}, [], [], []
    for seed in b.SEEDS:
        trace_folder, trace_record, b3_scores, b3_evidence = b3_reference(args, seed)
        wide_folder, wide = wide_record(args.wide, seed)
        swap_folder, swap = bs.sealed(args.swap, seed, scripts(b.SOURCES))
        verify(
            wide["B3"] == b3_evidence
            and wide["checkpoint"] == trace_record["checkpoint"]
            and swap["weights"] == wide["checkpoint"]["weights"]
            and swap["catalog"] == wide["selection"] == trace_record["selection"]
            and set(wide["sites"]).isdisjoint(swap["site_order"])
            and set(wide["sites"]) | set(swap["site_order"]) == set(trace_record["sites"]),
            "merged roster or weight",
        )
        reports[seed] = wide
        for cohort, folder, records in (
            ("long8", swap_folder, swap["sites"]),
            ("other50", wide_folder, wide["results"]),
        ):
            if cohort not in membership:
                membership[cohort] = list(records)
            verify(membership[cohort] == list(records), "matching seed rosters")
            for site, record in records.items():
                arrays = package.read_npz(folder / f"{site}.npz", record["npz_sha"])
                hashes = record["array_sha"] if cohort == "long8" else record["arrays"]
                verify(hashes == {k: b.digest_array(v) for k, v in arrays.items()}, "array fingerprints")
                np.testing.assert_array_equal(arrays["clock"], 35040 + 48 * np.arange(1, 2191))
                effects, detail, proof = result_site(
                    seed, cohort, site, record, arrays, trace_folder, trace_record, b3_scores.get(site)
                )
                status.append(dict(seed=seed, site=site, cohort=cohort, passed=effects is not None))
                arm_rows.extend(detail)
                baseline.extend(proof)
                if effects is not None:
                    complete[seed, site] = effects
                if cohort == "other50":
                    for mask, group in record["masks"].items():
                        for arm, r in group.items():
                            attempts.append(
                                dict(
                                    seed=seed,
                                    site=site,
                                    mask=mask,
                                    arm=arm,
                                    status=r["status"],
                                    gate=r["gate"],
                                    failed_fields=",".join(r.get("failed_fields", [])),
                                    missing_fields=",".join(r.get("missing_fields", [])),
                                    reason=r.get("reason", ""),
                                    cpu_s=r.get("timing", {}).get("cpu_s", ""),
                                    wall_s=r.get("timing", {}).get("wall_s", ""),
                                    live_C=r.get("audit", {}).get("closure", {}).get("live_gC", ""),
                                )
                            )
                            group_controls(controls, seed, site, mask, arm, r)
        print("readback seed", seed, flush=True)
    membership["all58"] = membership["long8"] + membership["other50"]
    return reports, complete, membership, attempts, list(controls.values()), arm_rows, baseline, status


def matched_sites(sites, complete):
    return [site for site in sites if all((seed, site) in complete for seed in b.SEEDS)]


def mean_effect(group, metric):
    rows = [r[metric] for r in group]
    r = dict(n=len(rows), **{f"E{i}": float(np.mean([v["errors"][i] for v in rows])) for i in w.MASKS})
    for key in ("W", "Q", "joint", "interaction", "shapley_W", "shapley_Q"):
        values = [v[key] for v in rows]
        r[key] = float(np.mean(values))
        r[key + "_min"] = float(min(values))
        r[key + "_max"] = float(max(values))
    return r


def report_groups(complete, membership):
    groups = {}
    for cohort, sites in membership.items():
        paired = matched_sites(sites, complete)
        groups[cohort] = [complete[seed, site] for site in paired for seed in b.SEEDS]
        for seed in b.SEEDS:
            groups[f"{cohort}/seed{seed}"] = [complete[seed, site] for site in paired]
        if cohort != "all58":
            for site in sites:
                groups[site] = [complete[seed, site] for seed in b.SEEDS if (seed, site) in complete]
                for seed in b.SEEDS:
                    if (seed, site) in complete:
                        groups[f"{site}/seed{seed}"] = [complete[seed, site]]
    return {k: v for k, v in groups.items() if v}


def exceptions(complete, membership):
    rows = []
    for cohort in COHORTS[:2]:
        for site in membership[cohort]:
            if site not in matched_sites(membership[cohort], complete):
                continue
            group = [complete[seed, site] for seed in b.SEEDS]
            for metric in ("A", "D"):
                r = mean_effect(group, metric)
                rows.append(
                    dict(
                        site=site,
                        cohort=cohort,
                        metric=metric,
                        E0=r["E0"],
                        E_W=r["E1"],
                        E_Q=r["E2"],
                        E_WQ=r["E3"],
                        W=r["W"],
                        Q=r["Q"],
                        joint=r["joint"],
                        interaction=r["interaction"],
                        shapley_W=r["shapley_W"],
                        shapley_Q=r["shapley_Q"],
                        WQ_worse=r["joint"] <= 0,
                        Q_dominant=r["shapley_Q"] > r["shapley_W"],
                        W_alone_worse=r["W"] <= 0,
                        Q_alone_worse=r["Q"] <= 0,
                    )
                )
    return rows


def render(args, reports, complete, membership, attempts, controls, baseline, exceptions_table, groups, elapsed):
    lines = [
        "# B4c 湿度条件诊断的五十站扩展",
        "",
        "按 [BRIDGE_WIDE_PROTOCOL.md](BRIDGE_WIDE_PROTOCOL.md) 使用剩余 50 个训练站，种子 43、71 的相同延长权重及五组训练参数，各运行 2190 天。W 使用原物理湿度剖面，并显式传播根系、供水和生长供水。Q 使用原物理地表比湿。土温保持网络预测。原 8 站沿用 B4 已复跑核对的四组结果。",
        "",
        "## 数值控制",
        "",
        f"新增 {len(attempts)} / 2000 条尝试，成功 {sum(r['status'] == 'ok' for r in attempts)} 条，状态或控制失败 {sum(not r['gate'] for r in attempts)} 条。此处使用有符号训练方程。",
        f"50 站按半小时的 B3 无替换过程量控制与 W/Q 替换入口控制，最大绝差 {max(r['max_abs'] for r in controls):.3g}，超门限元素 {sum(r['mismatch'] for r in controls)}。重新读取 B3 原始日观测和完整终态及 A/D 分数，最大绝差 {max(r['max_abs'] for r in baseline if r['max_abs'] != ''):.3g}，未通过 {sum(not r['passed'] for r in baseline)} 项。",
        "连续量绝对门限 1e−8，离散量精确匹配。土温一直预测，因此没有加入全教师替换。B4 原八站已核对过同一算法的全教师数值控制。",
        "",
        "## 共同完整站的误差比较",
        "",
        "A 为五个参数组的轨迹误差，D 为四个变化组相对原参数的响应增量误差。六分量尺度沿用 B4，站和种子等权。以下两因素 Shapley 是土温预测时的平均边际下降量。",
        "",
        "|站组|完整站 / 预定站|指标|无替换|W|Q|W+Q|W Shapley|Q Shapley|W×Q 交互|",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cohort in COHORTS:
        n = len(matched_sites(membership[cohort], complete))
        if cohort not in groups:
            lines.append(f"|{cohort}|0 / {len(membership[cohort])}|A/D|—|—|—|—|—|—|—|")
            continue
        for metric in ("A", "D"):
            r = mean_effect(groups[cohort], metric)
            lines.append(
                f"|{cohort}|{n} / {len(membership[cohort])}|{metric}|"
                + "|".join(f"{r[k]:.6g}" for k in ("E0", "E1", "E2", "E3", "shapley_W", "shapley_Q", "interaction"))
                + "|"
            )
    lines += ["", "|站组|指标|W 单项下降|Q 单项下降|W+Q 共同下降|剩余误差 / 原误差|", "|---|---|---:|---:|---:|---:|"]
    for cohort in COHORTS:
        if cohort not in groups:
            continue
        for metric in ("A", "D"):
            r = mean_effect(groups[cohort], metric)
            lines.append(
                f"|{cohort}|{metric}|{r['W']:.6g}|{r['Q']:.6g}|{r['joint']:.6g}|{100 * r['E3'] / r['E0']:.1f}%|"
            )
    if all(k in groups for k in COHORTS[:2]):
        for metric in ("A", "D"):
            long = mean_effect(groups["long8"], metric)
            other = mean_effect(groups["other50"], metric)
            change = 100 * (other["E3"] / other["E0"] - long["E3"] / long["E0"])
            lines.append(f"\n{metric} 的其余50站共同替换后残余比例与原8站相差 {change:+.1f} 个百分点。")
    lines += [
        "",
        "GPP、总自养呼吸及两个碳库的响应误差 D。在两项共同替换下的剩余误差如下。",
        "",
        "|站组|D.GPP 原值→WQ|D.Ra 原值→WQ|D.AGB 原值→WQ|D.BGB 原值→WQ|",
        "|---|---:|---:|---:|---:|",
    ]
    for cohort in COHORTS:
        if cohort not in groups:
            continue
        rows = [mean_effect(groups[cohort], "D." + k) for k in ("GPP", "Ra", "AGB", "BGB")]
        lines.append(f"|{cohort}|" + "|".join(f"{r['E0']:.5f}→{r['E3']:.5f}" for r in rows) + "|")
    lines += [
        "",
        "## 站间差异",
        "",
        "|站组|指标|W+Q 未改善|Q 的贡献大于 W|W 单项未改善|Q 单项未改善|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for cohort in COHORTS:
        for metric in ("A", "D"):
            rows = [
                r for r in exceptions_table if r["metric"] == metric and (cohort == "all58" or r["cohort"] == cohort)
            ]
            lines.append(
                f"|{cohort}|{metric}|"
                + "|".join(
                    f"{sum(r[k] for r in rows)}/{len(rows)}"
                    for k in ("WQ_worse", "Q_dominant", "W_alone_worse", "Q_alone_worse")
                )
                + "|"
            )
    for cohort in COHORTS[:2]:
        for metric in ("A", "D"):
            rows = [r for r in exceptions_table if r["metric"] == metric and r["cohort"] == cohort]
            if not rows:
                continue
            worse = [r["site"] for r in rows if r["WQ_worse"]]
            q_bigger = [r["site"] for r in rows if r["Q_dominant"]]
            worst = max(rows, key=lambda r: r["E_WQ"])
            lines.append(
                f"{cohort} {metric} 共同替换后的最大残差在 {worst['site']}（{worst['E_WQ']:.4f}）。共同替换未改善站为 {', '.join(worse) or '无'}。Q 贡献较大站为 {', '.join(q_bigger) or '无'}。"
            )
    lines += ["", "|站组|种子|A 剩余比例|D 剩余比例|D W Shapley|D Q Shapley|", "|---|---:|---:|---:|---:|---:|"]
    for cohort in COHORTS:
        for seed in b.SEEDS:
            group = groups.get(f"{cohort}/seed{seed}")
            if not group:
                continue
            a, d = mean_effect(group, "A"), mean_effect(group, "D")
            lines.append(
                f"|{cohort}|{seed}|{100 * a['E3'] / a['E0']:.1f}%|{100 * d['E3'] / d['E0']:.1f}%|{d['shapley_W']:.5f}|{d['shapley_Q']:.5f}|"
            )
    for metric in ("A", "D"):
        paired = matched_sites(membership["all58"], complete)
        switches = sum(
            (complete[43, site][metric]["shapley_W"] > complete[43, site][metric]["shapley_Q"])
            != (complete[71, site][metric]["shapley_W"] > complete[71, site][metric]["shapley_Q"])
            for site in paired
        )
        lines.append(f"\n同一站的两个种子按贡献较大者比较，{metric} 的次序改变 {switches}/{len(paired)} 站。")
    lines += [
        "",
        "所有样本来自已有训练站。两个种子共享同一物理材料，站点分组和替换结果用于解释已有训练误差传播。湿度剖面的贡献包括供水及根权重变化。",
        "",
        "## 复算与执行",
        "",
        f"两进程 CPU 合计 {sum(r['cpu_s'] for r in reports.values()) / 3600:.3f} 核时，最大单进程工作集 {max(r['peak_mib'] for r in reports.values()):.1f} MiB。汇总读回 {elapsed:.1f} CPU 秒。",
        "所有原始数组指纹、封存权重及同站教师标签已复核，重新计算归一化误差与两因素贡献。",
        "",
        "- [各分组、种子和站的全部误差分量](BRIDGE_WIDE_EFFECTS.tsv)",
        "- [逐站例外与贡献](BRIDGE_WIDE_EXCEPTIONS.tsv)",
        "- [各参数组六分量和总自养呼吸](BRIDGE_WIDE_ARMS.tsv)",
        "- [2000 条实际尝试](BRIDGE_WIDE_ATTEMPTS.tsv)",
        "- [新增站逐过程控制](BRIDGE_WIDE_CONTROLS.tsv)",
        "- [独立 B3 原数组、终态和评分读回](BRIDGE_WIDE_BASELINE.tsv)",
        "- [完整组与失败的分母](BRIDGE_WIDE_STATUS.tsv)",
        f"- [新原始证据]({args.wide.as_posix()})",
        f"- [原八站 B4 原始证据]({args.swap.as_posix()})",
        "",
        "```powershell",
        "$env:PJRT_NPROC='1'; $env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'",
        "$env:MKL_NUM_THREADS='1'; $env:JAX_PLATFORMS='cpu'; $env:JAX_ENABLE_X64='1'",
        f"conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_wide --root E:/ORCHIDEE-MAN-JAX --trace {args.trace.as_posix()} --metrics {args.metrics.as_posix()} --cache tmp/bridge_wide/cache43 --output {args.wide.as_posix()}/seed43 --seed 43 --cpu 10",
        "# 另一份将目录和种子替换为71，并将 CPU 替换为14。",
        f"conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_wide_summary --wide {args.wide.as_posix()} --swap {args.swap.as_posix()} --trace {args.trace.as_posix()} --metrics {args.metrics.as_posix()} --output research/monthly_coarse_graining",
        "```",
        "",
    ]
    return "\n".join(lines)


def main(args):
    start = process_time()
    reports, complete, membership, attempts, controls, arm_rows, baseline, status = read(args)
    groups = report_groups(complete, membership)
    exceptional = exceptions(complete, membership)
    effects = [dict(group=name, metric=k, **mean_effect(group, k)) for name, group in groups.items() for k in group[0]]
    for name, rows in (
        ("EFFECTS", effects),
        ("EXCEPTIONS", exceptional),
        ("ARMS", arm_rows),
        ("ATTEMPTS", attempts),
        ("CONTROLS", controls),
        ("BASELINE", baseline),
        ("STATUS", status),
    ):
        bs.tsv(args.output / f"BRIDGE_WIDE_{name}.tsv", rows)
    elapsed = process_time() - start
    (args.output / "BRIDGE_WIDE_RESULTS.md").write_text(
        render(args, reports, complete, membership, attempts, controls, baseline, exceptional, groups, elapsed),
        encoding="utf8",
    )
    print("complete", len(complete), "attempts", len(attempts), "readback cpu_s", elapsed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("wide", "swap", "trace", "metrics", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    main(parser.parse_args())
