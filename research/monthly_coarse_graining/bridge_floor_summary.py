"""Independent archive readback and paired B6b score comparison."""

import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_floor as f
from . import bridge_read, bridge_trace, bridge_wide, shared_data
from . import bridge_swap as b
from . import bridge_swap_summary as bs
from . import compact_package as package
from .compact_audit import read_json
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime


def sealed(folder, seed, ident, dataset, trace_digest, checkpoint, gate, metric):
    seal = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", seal["run"])
    verify(
        seal["sites"] == 58
        and r["source"] == scripts(f.SOURCES)
        and r["protocol"] == f.PLAN_SHA
        and r["runtime"] == ident
        and r["seed"] == seed
        and r["checkpoint"] == checkpoint
        and r["selection"] == dataset.evidence
        and r["gate"] == gate
        and r["B3"] == metric
        and r["B3"]["trace"] == trace_digest
        and r["arms"] == list(b.ARMS)
        and set(r["sites"]) == set(dataset.rows)
        and r["sites"] == list(r["results"]),
        "floor identity",
    )
    return r


def read_control(folder, seed, dataset, trace_folder, trace_record, record):
    directory = folder / "control"
    seal = read_json(directory / "complete.json")
    r = read_json(directory / "run.json", seal["run"])
    verify(seal["arms"] == 5 and r == record["control"] and r["site"] == bridge_trace.REFERENCE, "zero receipt")
    case, _, row, ticket = f.b3_site(dataset, r["site"], trace_folder, trace_record)
    verify(r["source"] == row and list(r["arms"]) == list(b.ARMS), "zero source")
    rows = []
    for arm in b.ARMS:
        a = r["arms"][arm]
        verify(
            a["status"] == "ok" and a["control"]["pass_all"] and a["control"]["max_abs"] <= b.ATOL,
            "original signed gate",
        )
        old = bridge_read.load_forecast(trace_folder / r["site"] / f"{arm}.npz", ticket["arms"][arm], case)
        verify(a["B3"] == ticket["arms"][arm]["sha"], "B3 zero trace")
        packet = package.read_npz(directory / f"{arm}.npz", a["archive"])
        verify(set(old) == set(packet), "zero schema")
        proofs = {k: b.compare(old[k], v) for k, v in packet.items()}
        verify(proofs == a["comparison"] and not any(v["mismatch"] for v in proofs.values()), "zero control readback")
        for name, proof in proofs.items():
            rows.append(
                dict(
                    seed=seed,
                    arm=arm,
                    kind="B3",
                    field=name,
                    count=proof["count"],
                    mismatch=proof["mismatch"],
                    max_abs=proof["max_abs"],
                )
            )
        p = a["control"]
        rows.append(
            dict(
                seed=seed,
                arm=arm,
                kind="signed",
                field="complete_tree",
                count=p["count"],
                mismatch=p["mismatch"],
                max_abs=p["max_abs"],
            )
        )
    return rows


def read_site(folder, seed, site, record, dataset, trace_folder, trace_record, original_score):
    arrays = package.read_npz(folder / f"{site}.npz", record["npz_sha"])
    verify(record["array_sha"] == {k: b.digest_array(v) for k, v in arrays.items()}, "floor array hashes")
    case, source_folder, row, ticket = f.b3_site(dataset, site, trace_folder, trace_record)
    verify(row == record["source"] and record["B3_ticket"] == trace_record["receipts"][site], "site source")
    np.testing.assert_array_equal(arrays["clock"], case.days.end_clock)
    np.testing.assert_array_equal(arrays["qair"], case.days.air.qair)
    qair, sw = np.asarray(case.days.air.qair), np.asarray(case.days.air.swdown)
    physical, before, after, attempts, q_stats = {}, {}, {}, [], []
    for arm in b.ARMS:
        params, z = shared_data.reference(source_folder, row, case, arm)
        physical[arm] = arrays[f"physical.{arm}.obs"]
        np.testing.assert_array_equal(physical[arm], z["obs"])
        source = ticket["arms"][arm]
        arm_record = record["arms"][arm]
        ref = None
        if source["status"] == "ok":
            np.testing.assert_array_equal(params, source["params"])
            ref = bridge_read.load_forecast(trace_folder / site / f"{arm}.npz", source, case)
            before[arm] = ref["obs"]
        key = f"floor.{arm}."
        ok = arm_record["status"] == "ok"
        lower = {}
        if key + "obs" in arrays:
            q, gpp, active = (arrays[key + k] for k in ("qsurf", "gpp", "active"))
            lower = f.floor_check(q, arrays[key + "column.qsurf"], qair, case.state.fast.qsurf)
            verify(lower == arm_record["lower"], "floor proof readback")
            verify(not ok or lower["negative"] == 0, "applied floor violation")
            obs = arrays[key + "obs"]
            np.testing.assert_allclose(gpp.sum(axis=1), obs[:, 0], atol=1e-12, rtol=1e-13)
            np.testing.assert_array_equal(gpp[~active], 0)
            np.testing.assert_array_equal(arrays[key + "column.clock"], arrays["clock"][-1])
            np.testing.assert_array_equal(params, arm_record["params"])
            verify(
                np.abs(obs[:, 0] - obs[:, 1] - obs[:, 4:].sum(axis=1)).max() < b.ATOL
                and max(arm_record["closure"].values()) < b.ATOL,
                "floor carbon checks",
            )
            if ref is not None:
                verify(arm_record["B3"] == source["sha"], "baseline arm")
                q_error = f.q_errors(z, ref["qsurf"], q, sw)
                bs.numerics_close(q_error, arm_record["q"])
                q_stats.extend(
                    dict(seed=seed, site=site, cohort=record["cohort"], arm=arm, stratum=k, **v)
                    for k, v in q_error.items()
                )
            if ok:
                after[arm] = obs
        attempts.append(
            dict(
                seed=seed,
                site=site,
                cohort=record["cohort"],
                arm=arm,
                status=arm_record["status"],
                reason=arm_record.get("reason", ""),
                steps=lower.get("steps", ""),
                below=lower.get("below", ""),
                negative=lower.get("negative", ""),
                max_deficit=lower.get("max_deficit", ""),
                at_floor=lower.get("at_floor", ""),
                cpu_s=arm_record.get("timing", {}).get("cpu_s", ""),
                wall_s=arm_record.get("timing", {}).get("wall_s", ""),
                live_C=arm_record.get("closure", {}).get("live_gC", ""),
                npp_C=arm_record.get("closure", {}).get("npp_gC", ""),
                negative_days=arm_record.get("negative_days", ""),
            )
        )
    old = b.error_channels(physical, before) if set(before) == set(b.ARMS) else None
    new = b.error_channels(physical, after) if set(after) == set(b.ARMS) else None
    bs.numerics_close(old, record["baseline_score"])
    bs.numerics_close(new, record["floor_score"])
    score = (
        {k: b.compare(original_score[k], old["metrics"][k]) for k in ("A", "D")}
        if original_score is not None and old is not None
        else {}
    )
    verify(score == record["score_control"], "B3 score receipt readback")
    ok = old is not None and new is not None and len(score) == 2 and not any(r["mismatch"] for r in score.values())
    verify(ok == (record["status"] == "ok"), "site completeness")
    rows = [
        dict(seed=seed, site=site, metric=k, mismatch=v["mismatch"], max_abs=v["max_abs"]) for k, v in score.items()
    ]
    return (dict(before=old["metrics"], floor=new["metrics"]) if ok else None), attempts, q_stats, rows


def read(args, ident, dataset):
    reports, complete, controls, attempts, humidity, basis = {}, {}, [], [], [], []
    cohorts = {
        "long8": list(dataset.extended),
        "other50": [s for s in dataset.rows if s not in dataset.extended],
        "all58": list(dataset.rows),
    }
    for seed in b.SEEDS:
        trace_folder = args.trace / "extended" / str(seed)
        trace_record, digest = bridge_read.trace_receipt(trace_folder, ident, dataset, "extended", seed, False)
        checkpoint = trace_record["checkpoint"]
        gate = f.gate_receipt(args.humidity, seed, digest)
        original, metric = bridge_wide.metric_receipt(args.metrics, seed, digest, checkpoint)
        folder = args.floor / f"seed{seed}"
        r = sealed(folder, seed, ident, dataset, digest, checkpoint, gate, metric)
        controls += read_control(folder, seed, dataset, trace_folder, trace_record, r)
        reports[seed] = r
        for site, result in r["results"].items():
            effects, tries, q, proof = read_site(
                folder, seed, site, result, dataset, trace_folder, trace_record, original.get(site)
            )
            attempts += tries
            humidity += q
            basis += proof
            if effects is not None:
                complete[seed, site] = effects
        print("readback", seed, len(r["results"]), flush=True)
    return reports, complete, cohorts, controls, attempts, humidity, basis


def matched(complete, sites):
    return [site for site in sites if all((seed, site) in complete for seed in b.SEEDS)]


def means(complete, sites, seeds, metric):
    levels = np.array(
        [[[complete[seed, site][k][metric] for k in ("before", "floor")] for seed in seeds] for site in sites]
    ).mean(axis=1)
    before, after = levels.T
    return dict(
        n=len(sites),
        before=float(before.mean()),
        floor=float(after.mean()),
        change=float((after - before).mean()),
        improved=int((after < before).sum()),
        worsened=int((after > before).sum()),
        exact=int((after == before).sum()),
    )


def effects(complete, cohorts):
    metrics = list(next(iter(complete.values()))["before"])
    rows, sites = [], []
    for cohort in ("long8", "other50", "all58"):
        common = matched(complete, cohorts[cohort])
        if not common:
            continue
        for name, seeds in (("43", (43,)), ("71", (71,)), ("paired", b.SEEDS)):
            for metric in metrics:
                rows.append(dict(cohort=cohort, seed=name, metric=metric, **means(complete, common, seeds, metric)))
            if cohort != "all58":
                for site in common:
                    for metric in metrics:
                        sites.append(
                            dict(
                                cohort=cohort,
                                seed=name,
                                site=site,
                                metric=metric,
                                **means(complete, [site], seeds, metric),
                            )
                        )
    return rows, sites


def q_summary(humidity, complete, cohorts):
    rows = []
    for cohort, sites in cohorts.items():
        common = set(matched(complete, sites))
        for name, seeds in (("43", (43,)), ("71", (71,)), ("paired", b.SEEDS)):
            for stratum in ("all", "light", "light_wet"):
                q = [
                    r
                    for r in humidity
                    if r["stratum"] == stratum and r["site"] in common and r["seed"] in seeds and r["steps"] > 0
                ]
                per_site = []
                for site in common:
                    selected = [r for r in q if r["site"] == site]
                    if selected:
                        per_site.append(
                            {
                                k: float(np.mean([v[k] for v in selected]))
                                for k in ("before_bias", "before_mae", "floor_bias", "floor_mae")
                            }
                        )
                if per_site:
                    rows.append(
                        dict(
                            cohort=cohort,
                            seed=name,
                            stratum=stratum,
                            sites=len(per_site),
                            arm_rows=len(q),
                            **{k: float(np.mean([v[k] for v in per_site])) for k in per_site[0]},
                        )
                    )
    return rows


def render(args, reports, complete, cohorts, controls, attempts, q_levels, summary, basis, elapsed, peak):
    lookup = {(r["cohort"], r["seed"], r["metric"]): r for r in summary}
    full = matched(complete, cohorts["all58"])
    per_seed = (
        all(lookup["all58", str(seed), k]["change"] < 0 for seed in b.SEEDS for k in ("A", "D")) if full else False
    )
    site_majority = all(lookup["all58", "paired", k]["improved"] > len(full) / 2 for k in ("A", "D")) if full else False
    stable = per_seed and site_majority
    successful = [r for r in attempts if r["status"] == "ok"]
    steps = sum(r["steps"] for r in successful)
    at_floor = sum(r["at_floor"] for r in successful)
    lines = [
        "# B6b 气象比湿下限的自主推演",
        "",
        "按 [BRIDGE_HUMIDITY_PROTOCOL.md](BRIDGE_HUMIDITY_PROTOCOL.md) 使用 B3 的原门控延长权重（43、71），58 个训练站五组参数各运行 1963–1968 年。B6a 已封存受光入口低于气象下限 37.11%，将原预测逐点投影的比湿 MAE 改善 8.31%，达到本项启动条件。",
        "基于 [地表比湿下限的物理来源](BRIDGE_HUMIDITY_SOURCE.md)，唯一干预是每个半小时预测完成后取 `max(qsurf_pred,qair)`。原初态比湿仍用于首个 C3 入口，日末修正值传给次日首步。其余状态继续自主反馈。各臂由训练标签计算误差，标签不进入预测。",
        "",
        "## 数值控制",
        "",
        f"完成 {len(successful)}/{len(attempts)} 条自主预测，两个种子共同完整 {len(full)}/58 站。关闭干预时 021 两种子五臂全部核对原 signed 入口和 B3 逐半小时过程量、日观测及完整终态，原 signed 最大绝差 {max(r['max_abs'] for r in controls if r['kind'] == 'signed'):.3g}，B3 最大绝差 {max(r['max_abs'] for r in controls if r['kind'] == 'B3'):.3g}。离散量无变化。",
        f"开启下限后的 {steps} 个步末中低于气象比湿 {sum(r['negative'] for r in successful)} 个，实际贴在下限容差 1e−12 kg kg⁻¹ 内的比例 {100 * at_floor / steps:.2f}%。最大日活体碳残差 {max(r['live_C'] for r in successful):.3g}，最大 NPP 恒等式残差 {max(r['npp_C'] for r in successful):.3g}。原 B3 A/D 评分重新读回最大绝差 {max(r['max_abs'] for r in basis):.3g}。",
        "",
        "## 原指标和判据",
        "",
        "A 为五个参数组的轨迹误差，D 为四个变化组相对原配置的响应增量误差。原物理原配置 RMS 与下限、月均通量和年末碳库等口径沿用 B3。",
        "",
        "|站组|种子|指标|原始|气象下限|变化（下限减原始）|改善站数|",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for seed in ("43", "71", "paired"):
        for cohort in ("all58", "long8", "other50"):
            for k in ("A", "D"):
                if (cohort, seed, k) not in lookup:
                    continue
                r = lookup[cohort, seed, k]
                lines.append(
                    f"|{cohort}|{seed}|{k}|{r['before']:.6f}|{r['floor']:.6f}|{r['change']:+.6f}|{r['improved']}/{r['n']}|"
                )
    lines += [
        "",
        f"两种子均降低 A、D 的判据{'通过' if per_seed else '未通过'}。按同站两个种子平均，两项均过半改善的判据{'通过' if site_majority else '未通过'}。按预设规则，{'支持在该训练域直接加入下限具有稳定净收益' if stable else '本轮只保留物理约束和误差补偿的证据'}。",
        "",
        "|58 站等权分量|指标|原始|气象下限|变化|",
        "|---|---|---:|---:|---:|",
    ]
    for k in ("GPP", "Ra", "NPP", "AGB", "BGB", "resp_maint", "resp_growth"):
        for prefix in ("A", "D"):
            metric = prefix + "." + k
            if ("all58", "paired", metric) in lookup:
                r = lookup["all58", "paired", metric]
                lines.append(f"|{k}|{prefix}|{r['before']:.6f}|{r['floor']:.6f}|{r['change']:+.6f}|")
    lines += [
        "",
        "## 比湿变化",
        "",
        "可比较的 C3 入口不含首步。以下等权平均先在站内对参数组及种子取均值，单位 g kg⁻¹。受光组用同一步短波，受光有水组另要求原物理供水大于 1e−8。",
        "",
        "|58 站|原有偏差|下限后偏差|原有 MAE|下限后 MAE|",
        "|---|---:|---:|---:|---:|",
    ]
    for r in q_levels:
        if r["cohort"] == "all58" and r["seed"] == "paired":
            lines.append(
                f"|{r['stratum']}|{r['before_bias']:.6f}|{r['floor_bias']:.6f}|{r['before_mae']:.6f}|{r['floor_mae']:.6f}|"
            )
    lines += [
        "",
        "这一自主干预同时改变后续冠层与网络状态，因此其比湿和碳误差变化与 B6a 在固定轨迹上的逐点投影有不同含义。所有站均已参与训练。",
        "",
        "## 原始证据与复算",
        "",
        f"两个单核工作进程合计 {sum(r['cpu_s'] for r in reports.values()) / 3600:.3f} 核时，最大工作集 {max(r['peak_mib'] for r in reports.values()):.1f} MiB。独立读回 {elapsed:.1f} CPU 秒，最大工作集 {peak:.1f} MiB。",
        "- [逐站、种子及六分量误差](BRIDGE_FLOOR_SITES.tsv)",
        "- [共同完整站及分量汇总](BRIDGE_FLOOR_EFFECTS.tsv)",
        "- [逐臂数值与计时](BRIDGE_FLOOR_ATTEMPTS.tsv)",
        "- [零改动原始控制](BRIDGE_FLOOR_CONTROLS.tsv)",
        "- [原 B3 评分重读](BRIDGE_FLOOR_BASIS.tsv)",
        "- [逐臂比湿与供水分组](BRIDGE_FLOOR_HUMIDITY.tsv)",
        "- [比湿统计汇总](BRIDGE_FLOOR_QLEVELS.tsv)",
        f"- [原始证据]({args.floor.as_posix()})",
        "",
        "```powershell",
        "$env:PJRT_NPROC='1'; $env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'",
        "$env:MKL_NUM_THREADS='1'; $env:JAX_PLATFORMS='cpu'; $env:JAX_ENABLE_X64='1'",
        f"conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_floor --root {args.root.as_posix()} --trace {args.trace.as_posix()} --metrics {args.metrics.as_posix()} --humidity {args.humidity.as_posix()} --cache tmp/bridge_traces/cache --output {args.floor.as_posix()}/seed43 --seed 43 --cpu 10",
        "# 另一份将目录和种子换成 71，CPU 换成 14。",
        f"conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_floor_summary --root {args.root.as_posix()} --trace {args.trace.as_posix()} --metrics {args.metrics.as_posix()} --humidity {args.humidity.as_posix()} --floor {args.floor.as_posix()} --cache tmp/bridge_traces/cache --output research/monthly_coarse_graining --cpu 10",
        "```",
        "",
    ]
    return "\n".join(lines)


def main(args):
    c, t = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    bridge_trace.batch_parents.check_runtime(args, ids)
    verify(sha(f.PLAN.read_bytes()) == f.PLAN_SHA, "B6 protocol")
    dataset = bridge_trace.inputs(args.root, ident)
    reports, complete, cohorts, controls, attempts, humidity, basis = read(args, ident, dataset)
    summary, sites = effects(complete, cohorts)
    q_levels = q_summary(humidity, complete, cohorts)
    proofs = {}
    for name, rows in (
        ("ATTEMPTS", attempts),
        ("CONTROLS", controls),
        ("HUMIDITY", humidity),
        ("BASIS", basis),
        ("EFFECTS", summary),
        ("SITES", sites),
        ("QLEVELS", q_levels),
    ):
        path = args.output / f"BRIDGE_FLOOR_{name}.tsv"
        bs.tsv(path, rows)
        proofs[name] = dict(rows=len(rows), sha=sha(path.read_bytes()))
    peak = proc.memory_info().peak_wset / 2**20
    elapsed = process_time() - c
    verify(peak < 1.8 * 1024, "summary resource ceiling")
    note = args.output / "BRIDGE_FLOOR_RESULTS.md"
    note.write_text(
        render(args, reports, complete, cohorts, controls, attempts, q_levels, summary, basis, elapsed, peak),
        encoding="utf8",
    )
    write(
        args.floor / "summary.json",
        dict(
            **ids,
            runtime=ident,
            protocol=f.PLAN_SHA,
            source=scripts(f.SOURCES + ("bridge_floor_summary",)),
            inputs={seed: sha((args.floor / f"seed{seed}" / "run.json").read_bytes()) for seed in b.SEEDS},
            B3={seed: r["B3"] for seed, r in reports.items()},
            gate=reports[43]["gate"],
            matched=matched(complete, cohorts["all58"]),
            seed_site_count=len(complete),
            attempts=len(attempts),
            files=proofs,
            report=sha(note.read_bytes()),
            cpu_s=elapsed,
            wall_s=perf_counter() - t,
            peak_mib=peak,
        ),
    )
    write(args.floor / "summary.complete.json", dict(run=sha((args.floor / "summary.json").read_bytes())))
    print(
        "complete",
        len(complete),
        "attempts",
        len(attempts),
        "readback cpu_s",
        elapsed,
        "wall_s",
        perf_counter() - t,
        "peak MiB",
        peak,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "trace", "metrics", "humidity", "floor", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=10)
    main(parser.parse_args())
