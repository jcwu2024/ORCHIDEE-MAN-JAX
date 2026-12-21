"""Re-read split packets and their independent B4 controls, then reproduce every score."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import bridge_split as s
from . import bridge_swap as b
from . import compact_package as package
from .bridge_swap_summary import groups, numerics_close, tsv
from .delivery_capture import sha, verify
from .fit_water import scripts


def read(root):
    reports, complete, attempts, controls, processes = {}, {}, [], [], []
    for seed in b.SEEDS:
        folder = root / f"seed{seed}"
        raw = (folder / "run.json").read_bytes()
        run = json.loads(raw)
        seal = json.loads((folder / "complete.json").read_bytes())
        verify(seal == {"run": sha(raw), "sites": len(b.SITES)}, "worker completion")
        verify(
            run["source"] == scripts(s.SOURCES) and run["protocol"] == sha(s.PLAN.read_bytes()), "source or protocol"
        )
        verify(
            sha((folder / "bridge_split_executed.py").read_bytes()) == run["source"]["bridge_split"], "executed source"
        )
        verify(
            run["seed"] == seed
            and run["arms"] == list(b.ARMS)
            and run["factors"] == list(s.FACTORS)
            and run["masks"] == list(s.MASKS)
            and run["overlap"] == {str(k): v for k, v in s.OVERLAP.items()},
            "split scope",
        )
        prior, digest = s.load_b4(Path(run["b4"]), seed)
        verify(digest == run["b4_run"], "B4 run receipt")
        verify(
            all(
                run[k] == prior[k]
                for k in ("fit", "weights", "checkpoint_report", "catalog", "site_order", "arms", "runtime")
            ),
            "inputs",
        )
        verify(set(run["sites"]) == set(run["site_order"]), "site coverage")
        reports[seed] = run
        for site in run["site_order"]:
            record = run["sites"][site]
            arrays = package.read_npz(folder / f"{site}.npz", record["npz_sha"])
            verify(record["array_sha"] == {k: b.digest_array(v) for k, v in arrays.items()}, "array fingerprints")
            original = s.b4_site(Path(run["b4"]), seed, prior, site)
            verify(
                record["b4_npz_sha"] == prior["sites"][site]["npz_sha"]
                and record["source"] == prior["sites"][site]["source"],
                "site identity",
            )
            np.testing.assert_array_equal(arrays["clock"], original["clock"])
            np.testing.assert_array_equal(arrays["clock"], 35040 + 48 * np.arange(1, 2191))
            physical = {arm: arrays[f"physical.{arm}.obs"] for arm in b.ARMS}
            for arm in b.ARMS:
                np.testing.assert_array_equal(physical[arm], original[f"physical.{arm}.obs"])
            scores = {}
            verify(set(record["masks"]) == set(map(str, range(8))), "all mask attempts")
            for mask, group in record["masks"].items():
                bits = int(mask)
                forecast = {}
                verify(set(group) == set(b.ARMS), "all arm attempts")
                for arm, result in group.items():
                    status = result["status"]
                    attempts.append(
                        dict(
                            seed=seed,
                            site=site,
                            arm=arm,
                            mask=s.MASKS[bits],
                            status=status,
                            gate=result["gate"],
                            error=result.get("reason", ""),
                            failed_fields=",".join(result.get("failed_fields", [])),
                            cpu_s=result.get("timing", {}).get("cpu_s", ""),
                            wall_s=result.get("timing", {}).get("wall_s", ""),
                            live_C=result.get("checks", {}).get("closure", {}).get("live_gC", ""),
                            npp_C=result.get("checks", {}).get("closure", {}).get("npp_gC", ""),
                        )
                    )
                    if status != "ok":
                        verify(not result["gate"], "failed event gate")
                        continue
                    prefix = f"{bits}.{arm}."
                    observed = forecast[arm] = arrays[prefix + "obs"]
                    end = {k.removeprefix(prefix): v for k, v in arrays.items() if k.startswith(prefix + "end.")}
                    proof = s.overlap_control(original, arm, bits, observed, end) if bits in s.OVERLAP else None
                    verify(result["control"] == proof, "recomputed B4 control")
                    failed = [k for k, val in (proof or {}).items() if val["mismatch"]]
                    verify(
                        set(result["failed_fields"]) == set(failed) and result["gate"] == (not failed), "control gate"
                    )
                    for field, val in (proof or {}).items():
                        controls.append(
                            dict(
                                seed=seed,
                                site=site,
                                arm=arm,
                                mask=s.MASKS[bits],
                                b4_mask=s.OVERLAP[bits],
                                field=field,
                                **val,
                            )
                        )
                    proc = s.process_summary(arrays[prefix + "process"])
                    numerics_close(result["process"], proc)
                    process = dict(seed=seed, site=site, arm=arm, mask=s.MASKS[bits], **proc)
                    process.update(
                        root_layer_mae=float(
                            np.mean(np.abs(np.asarray(proc["root_layers"]) - np.asarray(proc["reference_root_layers"])))
                        ),
                        final_roots=proc["root_layers"][-1],
                        physical_final_roots=proc["reference_root_layers"][-1],
                        final_AGB=float(observed[-1, 2]),
                        physical_final_AGB=float(physical[arm][-1, 2]),
                        final_BGB=float(observed[-1, 3]),
                        physical_final_BGB=float(physical[arm][-1, 3]),
                    )
                    processes.append(process)
                if set(forecast) == set(b.ARMS):
                    scores[bits] = b.error_channels(physical, forecast)
            numerics_close(record["scores"], scores)
            gate = len(scores) == 8 and all(r["gate"] for group in record["masks"].values() for r in group.values())
            verify(gate == record["gated"] and record["complete"] == (len(scores) == 8), "gate reproduction")
            if gate:
                attribution = {
                    k: s.factorial({bits: v["metrics"][k] for bits, v in scores.items()}) for k in scores[0]["metrics"]
                }
                numerics_close(record["attribution"], attribution)
                complete[seed, site] = attribution
    return reports, complete, attempts, controls, processes


def mean_effect(group, metric):
    rows = [x[metric] for x in group]
    result = {f"E{mask}": float(np.mean([x["errors"][i] for x in rows])) for i, mask in enumerate(s.MASKS)}
    result["n"] = len(rows)
    for kind in ("singletons", "shapley", "interactions", "Q0", "Q1"):
        for factor in rows[0][kind]:
            result[f"{kind}.{factor}"] = float(np.mean([x[kind][factor] for x in rows]))
    for factor in ("G", "P", "GP"):
        result[f"deltaQ.{factor}"] = result[f"Q1.{factor}"] - result[f"Q0.{factor}"]
    return result


def process_means(rows, mask):
    selected = [row for row in rows if row["mask"] == mask]
    return {
        key: float(np.mean([row[key] for row in selected]))
        for key in ("light_gate_error", "light_humrel_mae", "growth_mae", "root_layer_mae")
    }


def render(reports, complete, attempts, controls, proc, paired, grouped, root):
    n_ok = sum(a["status"] == "ok" for a in attempts)
    n_gate = sum(a["gate"] for a in attempts)
    fail = sum(r["mismatch"] for r in controls)
    peak = max((v["max_abs"] for v in controls), default=float("nan"))
    covered = len({(x["seed"], x["site"], x["arm"], x["mask"]) for x in controls})
    lines = [
        "# B4b 土壤湿度零值门控与非零湿度值的条件替换",
        "",
        "按 [预先冻结的方案](BRIDGE_SPLIT_PROTOCOL.md) 执行。8 个长训练站的前六年、五组参数、两个 m48 延长末步；保留实际携带的活体碳、根系、神经记忆和相同年界逻辑。",
        "G 使用物理零/非零湿度门控，P 使用物理湿层的湿度值（物理干层仍用网络条件量），Q 使用物理地表比湿，土温始终为网络值。G 或 P 被选时重做根系与两类供水计算。",
        "",
        "## 完整性",
        "",
        f"运行成功 {n_ok}/{len(attempts)}，通过状态及相关控制 {n_gate}/{len(attempts)}。B4 重叠控制 {covered}/320 组、{len(controls)} 个数组、{sum(r['count'] for r in controls)} 个元素，最大绝差 {peak:.4g}，超门限元素 {fail}。完整站－种子组 {len(complete)}/16，两种子共同完整站 {len(paired)}/8。",
    ]
    primary = grouped.get("paired", [])
    if primary:
        lines += [
            "",
            "## 轨迹和参数响应误差",
            "",
            "下表为两种子共同完整站、站及种子等权的标准化误差。A 五组轨迹，D 四组相对原参数增量，六分量尺度及权重沿用 B4。",
            "",
            "|指标|无替换|G|P|GP|Q|GQ|PQ|GPQ|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for metric in ("A", "D"):
            row = mean_effect(primary, metric)
            lines += ["|" + metric + "|" + "|".join(f"{row['E' + k]:.6g}" for k in s.MASKS) + "|"]
        lines += [
            "",
            "固定 Q 状态下，G 和 P 各自为两种替换顺序的平均边际下降。GP 为两者合计。正数为误差下降。",
            "",
            "|指标|G（Q 不换）|P（Q 不换）|GP|G（Q 换）|P（Q 换）|GP|G 变化|P 变化|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for metric in (
            "A",
            "D",
            "A.GPP",
            "D.GPP",
            "A.Ra",
            "D.Ra",
            "A.AGB",
            "D.AGB",
            "A.BGB",
            "D.BGB",
            "A.NPP",
            "D.NPP",
            "A.resp_maint",
            "D.resp_maint",
            "A.resp_growth",
            "D.resp_growth",
        ):
            row = mean_effect(primary, metric)
            keys = [f"Q{i}.{k}" for i in (0, 1) for k in ("G", "P", "GP")] + ["deltaQ.G", "deltaQ.P"]
            lines += ["|" + metric + "|" + "|".join(f"{row[k]:+.5g}" for k in keys) + "|"]
        lines += [
            "",
            "|指标|G Shapley|P Shapley|Q Shapley|G×P|G×Q|P×Q|G×P×Q|",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for metric in ("A", "D"):
            row = mean_effect(primary, metric)
            keys = [f"shapley.{k}" for k in s.FACTORS] + [f"interactions.{k}" for k in ("G+P", "G+Q", "P+Q", "G+P+Q")]
            lines += ["|" + metric + "|" + "|".join(f"{row[k]:+.6g}" for k in keys) + "|"]
        paired_processes = [p for p in proc if p["site"] in paired]
        lines += [
            "",
            "## 过程检查",
            "",
            "光下供水开关为 `humrel > 1e−8`，光照为 `swdown > 1e−8`。使用光合实际入口供水和步末生长供水。表中按站、种子、参数等权，年末根系统计为六个年末支持层数的绝对差均值。",
            "",
            "|替换|光下供水开关错误率|光下供水 MAE|生长供水 MAE|年末根支持层数 MAE|",
            "|---|---:|---:|---:|---:|",
        ]
        for mask in s.MASKS:
            p = process_means(paired_processes, mask)
            lines += [
                f"|{mask}|{100 * p['light_gate_error']:.4g}%|{p['light_humrel_mae']:.5g}|{p['growth_mae']:.5g}|{p['root_layer_mae']:.5g}|"
            ]
        lines += [
            "",
            "## 站间和种子差异",
            "",
            "|站/种子|A G/P（Q 不换）|A G/P（Q 换）|D G/P（Q 不换）|D G/P（Q 换）|",
            "|---|---:|---:|---:|---:|",
        ]
        for name in [*(f"seed{i}" for i in b.SEEDS), *reports[b.SEEDS[0]]["site_order"]]:
            if name not in grouped:
                continue
            a, d = (mean_effect(grouped[name], metric) for metric in ("A", "D"))
            lines += [
                "|"
                + name
                + f" ({len(grouped[name])})|"
                + "|".join(f"{r[f'Q{i}.G']:+.5g}/{r[f'Q{i}.P']:+.5g}" for r in (a, d) for i in (0, 1))
                + "|"
            ]
        lines += ["", "以下站－种子条目出现至少一个负边际下降（误差增加）。"]
        exceptions = []
        for (seed, site), item in complete.items():
            details = [
                f"{metric}/{q}/{k}={item[metric][q][k]:+.4g}"
                for metric in ("A", "D")
                for q in ("Q0", "Q1")
                for k in ("G", "P")
                if item[metric][q][k] < 0
            ]
            if details:
                exceptions.append(f"- {seed}/{site}，" + "、".join(details))
        lines += exceptions or ["无。"]
        lines += [
            "",
            "## 解释范围",
            "",
            "本次的湿度拆分依赖相同训练站的物理序列及各条轨迹携带的状态。各项边际描述指定替换对训练拟合和改参响应误差的影响，需继续用自主运行检验学习目标改动。",
        ]
    else:
        lines += ["", "两个种子没有共同完整站，无法按预定主表汇总。"]
    lines += [
        "",
        "## 可复核性及成本",
        "",
        "读取独立 B4 归档的原始日观测及终态、核对所有包及数组的 SHA-256，复算本次的逐量控制、所有分量误差、条件边际及全组合分摊，重新计算过程充分统计量的汇总。",
        f"两次固定 CPU2、CPU4 工作者合计 {sum(r['cpu_s'] for r in reports.values()) / 3600:.4f} 核时，最大单进程工作集 {max(r['peak_mib'] for r in reports.values()):.1f} MiB。",
        "",
        "- [分量与贡献、交互](BRIDGE_SPLIT_EFFECTS.tsv)",
        "- [B4 重叠配置逐量控制](BRIDGE_SPLIT_CONTROLS.tsv)",
        "- [各次状态与成本](BRIDGE_SPLIT_ATTEMPTS.tsv)",
        "- [逐条过程统计和末年生物量](BRIDGE_SPLIT_PROCESS.tsv)",
        f"- 原始逐日数据包及清单： [43]({(root / 'seed43').as_posix()}) · [71]({(root / 'seed71').as_posix()})",
        "",
        "```powershell",
        "$env:PJRT_NPROC='1'; $env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'",
        "$env:MKL_NUM_THREADS='1'; $env:JAX_PLATFORMS='cpu'; $env:JAX_ENABLE_X64='1'",
        f"conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_split --root E:/ORCHIDEE-MAN-JAX --b4 {reports[b.SEEDS[0]]['b4']} --cache tmp/bridge_split/cache43 --output {root.as_posix()}/seed43 --seed 43 --cpu 2",
        "# 种子 71 改为 cache71、seed71 和 CPU4。",
        f"conda run -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_split_summary --input {root.as_posix()} --output research/monthly_coarse_graining",
        "```",
        "",
    ]
    return "\n".join(lines)


def main(args):
    reports, complete, attempts, controls, proc = read(args.input)
    paired, grouped = groups(complete, reports[b.SEEDS[0]]["site_order"])
    effects = [
        dict(group=name, metric=metric, **mean_effect(group, metric))
        for name, group in grouped.items()
        for metric in group[0]
    ]
    if effects:
        tsv(args.output / "BRIDGE_SPLIT_EFFECTS.tsv", effects)
    if controls:
        tsv(args.output / "BRIDGE_SPLIT_CONTROLS.tsv", controls)
    if proc:
        tsv(args.output / "BRIDGE_SPLIT_PROCESS.tsv", proc)
    tsv(args.output / "BRIDGE_SPLIT_ATTEMPTS.tsv", attempts)
    (args.output / "BRIDGE_SPLIT_RESULTS.md").write_text(
        render(reports, complete, attempts, controls, proc, paired, grouped, args.input), encoding="utf8"
    )
    print("complete site/seed groups", len(complete), "paired sites", paired, "attempts", len(attempts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
