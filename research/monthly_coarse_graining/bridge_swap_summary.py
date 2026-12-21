"""Re-read substitution packets, verify the stored controls and reproduce the training-only scores."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import bridge_swap as b
from . import compact_package as package
from .delivery_capture import sha, verify
from .fit_water import scripts


def tsv(path, rows):
    verify(rows, f"empty table {path}")
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def numerics_close(a, b):
    # JSON turns integer dictionary keys into strings. Round-trip before comparing.
    a = json.loads(json.dumps(a))
    b = json.loads(json.dumps(b))
    if isinstance(a, dict):
        verify(a.keys() == b.keys(), "score keys")
        for k in a:
            numerics_close(a[k], b[k])
    elif isinstance(a, float):
        verify(np.isclose(a, b, rtol=0, atol=1e-13), "score reproduces")
    else:
        verify(a == b, "score value")


def sealed(root, seed, source):
    folder = root / f"seed{seed}"
    raw = (folder / "run.json").read_bytes()
    record = json.loads(raw)
    seal = json.loads((folder / "complete.json").read_bytes())
    verify(seal == {"run": sha(raw), "sites": len(b.SITES)}, "worker completion")
    verify(record["source"] == source and record["protocol"] == sha(b.PLAN.read_bytes()), "source fingerprint")
    return folder, record


def arrays_checked(folder, site, record):
    arrays = package.read_npz(folder / f"{site}.npz", record["npz_sha"])
    verify(record["array_sha"] == {k: b.digest_array(v) for k, v in arrays.items()}, "array fingerprints")
    return arrays


def replicate(new, old, new_arrays, old_arrays):
    verify(new["source"] == old["source"] and new_arrays.keys() == old_arrays.keys(), "replication inputs or schema")
    difference = {k: b.compare(old_arrays[k], v) for k, v in new_arrays.items()}
    old_controls, new_controls = {}, {}
    for record, receipt in ((old, old_controls), (new, new_controls)):
        for bit, group in record["masks"].items():
            for arm, row in group.items():
                for key, proof in (row.get("control") or {}).items():
                    if key != "gs_zero":  # Added only in the replicated diagnostic checks.
                        receipt[bit, arm, key] = (proof["reference_sha"], proof["actual_sha"])
    verify(old_controls.keys() == new_controls.keys(), "replicated control schema")
    return dict(
        arrays=len(difference),
        elements=sum(d["count"] for d in difference.values()),
        numeric_unequal=sum(d["count"] - d["exact"] for d in difference.values()),
        bitwise_arrays=sum(d["reference_sha"] == d["actual_sha"] for d in difference.values()),
        max_abs=max(d["max_abs"] for d in difference.values()),
        control_arrays=2 * len(old_controls),
        unequal_control_hashes=sum(
            a != c for k in old_controls for a, c in zip(old_controls[k], new_controls[k], strict=True)
        ),
    )


def read(root, original):
    reports, original_reports, complete, attempts, controls, replication = {}, {}, {}, [], [], []
    source = scripts(b.SOURCES)
    old_source = dict(source, bridge_swap=sha((original / "bridge_swap_executed.py").read_bytes()))
    for seed in b.SEEDS:
        folder, r = sealed(root, seed, source)
        old_folder, prior = sealed(original, seed, old_source)
        verify(
            all(
                r[k] == prior[k]
                for k in ("fit", "weights", "checkpoint_report", "catalog", "site_order", "arms", "factors", "runtime")
            ),
            "replication identity",
        )
        verify(r["seed"] == seed and r["arms"] == list(b.ARMS) and r["factors"] == list(b.FACTORS), "scientific scope")
        verify([s.split(".")[0] for s in r["site_order"]] == list(b.SITES), "site order")
        verify(set(r["site_order"]) == set(r["sites"]), "all planned sites")
        reports[seed] = r
        original_reports[seed] = prior
        for site, record in r["sites"].items():
            arrays = arrays_checked(folder, site, record)
            original_site = prior["sites"][site]
            old_arrays = arrays_checked(old_folder, site, original_site)
            replication.append(dict(seed=seed, site=site, **replicate(record, original_site, arrays, old_arrays)))
            np.testing.assert_array_equal(arrays["clock"], 35040 + 48 * np.arange(1, 2191))
            p = {arm: arrays[f"physical.{arm}.obs"] for arm in b.ARMS}
            scores = {}
            for bit, group in record["masks"].items():
                predicted = {}
                for arm, result in group.items():
                    ok = result["status"] == "ok"
                    if ok:
                        predicted[arm] = arrays[f"{bit}.{arm}.obs"]
                    attempts.append(
                        dict(
                            seed=seed,
                            site=site,
                            arm=arm,
                            mask=bit,
                            status=result["status"],
                            passed_control=result["gate"],
                            error=result.get("reason", ""),
                            failed_fields=",".join(result.get("failed_fields", [])),
                            conductance_failed=",".join(result.get("diagnostic_failures", [])),
                            cpu_s=result.get("timing", {}).get("cpu_s", ""),
                            wall_s=result.get("timing", {}).get("wall_s", ""),
                            live_C=result.get("checks", {}).get("closure", {}).get("live_gC", ""),
                            npp_C=result.get("checks", {}).get("closure", {}).get("npp_gC", ""),
                        )
                    )
                    for field, proof in (result.get("control") or {}).items():
                        controls.append(
                            dict(
                                seed=seed,
                                site=site,
                                arm=arm,
                                mask=bit,
                                field=field,
                                count=proof["count"],
                                exact=proof["exact"],
                                mismatch=proof["mismatch"],
                                max_abs=proof["max_abs"],
                                relative_l2=proof.get("relative_l2", ""),
                                first_mismatch=proof["first_mismatch"],
                            )
                        )
                        if int(bit) == 0:
                            key = "obs" if field == "obs" else field
                            ref = arrays[f"baseline.{arm}.{key}"]
                            actual = arrays[f"0.{arm}.{key}"]
                            verify(proof == b.compare(ref, actual), "zero control recomputed")
                        elif field == "obs":
                            verify(proof == b.compare(p[arm], predicted[arm]), "full control recomputed")
                if set(predicted) == set(b.ARMS):
                    scores[int(bit)] = b.error_channels(p, predicted)
            numerics_close(scores, record["scores"])
            gate = len(scores) == 8 and all(res["gate"] for group in record["masks"].values() for res in group.values())
            verify(record["gated"] == gate, "gate reproduction")
            if gate:
                result = {
                    k: b.factorial({bit: v["metrics"][k] for bit, v in scores.items()}) for k in scores[0]["metrics"]
                }
                numerics_close(result, record["attribution"])
                complete[seed, site] = result
    return reports, original_reports, complete, attempts, controls, replication


def mean_effect(group, metric):
    rows = [x[metric] for x in group]
    result = dict(n=len(rows))
    result.update({f"E{i}": float(np.mean([x["errors"][i] for x in rows])) for i in range(8)})
    for name in ("singletons", "shapley", "interactions"):
        for key in rows[0][name]:
            values = [x[name][key] for x in rows]
            result[name + "." + key] = float(np.mean(values))
    for key in b.FACTORS:
        values = [x["shapley"][key] for x in rows]
        result[f"shapley.{key}.min"] = float(np.min(values))
        result[f"shapley.{key}.max"] = float(np.max(values))
    return result


def groups(complete, sites):
    paired = [s for s in sites if all((seed, s) in complete for seed in b.SEEDS)]
    grouped = {
        "paired": [complete[seed, s] for s in paired for seed in b.SEEDS],
        "all_complete": list(complete.values()),
    }
    grouped.update({f"seed{seed}": [complete[seed, s] for s in sites if (seed, s) in complete] for seed in b.SEEDS})
    grouped.update({s: [complete[seed, s] for seed in b.SEEDS if (seed, s) in complete] for s in sites})
    grouped.update({f"{seed}/{site}": [data] for (seed, site), data in complete.items()})
    return paired, {k: v for k, v in grouped.items() if v}


def render(reports, original_reports, complete, attempts, controls, paired, grouped, replication, root, original):
    sites = reports[b.SEEDS[0]]["site_order"]
    nrun = sum(a["status"] == "ok" for a in attempts)
    nongate = [a for a in attempts if not a["passed_control"]]
    full = [r for r in controls if r["mask"] == "7"]
    zero = [r for r in controls if r["mask"] == "0"]
    relevant = [r for r in full if r["field"] not in b.CONDUCTANCE_DIAGNOSTICS]

    def peak(rows):
        return max((r["max_abs"] for r in rows), default=float("nan"))

    lines = [
        "# B4 湿度剖面、地表比湿、土温的条件替换",
        "",
        "按 [BRIDGE_PROTOCOL.md](BRIDGE_PROTOCOL.md) 在训练域执行。仅用 8 个已有长训练站的 1963–1968 年、5 组训练参数和原门控 m48 网络的 43、71 两份延长末步。",
        "",
        "W 使用原物理模型每个半小时步末的 11 层 `shumdiag` 并根据当前根系显式重算步末根权重、humrel 和生长供水。Q 使用步末 `qsurf`。T 使用步末 `stempdiag`。humrel 与 qsurf 按原光合入口时序前移半小时。三项各有预测或物理值，共 8 组，保留自主植物、神经记忆及原有年界逻辑。带物理序列的干预仅用来解释误差传播。",
        "",
        "## 完整性和控制",
        "",
        f"预定 640 条替换轨迹，成功 {nrun}/{len(attempts)}，未通过状态或相关控制 {len(nongate)} 条。两个种子共同完整站 {len(paired)}/8，完整种子—站组 {len(complete)}/16。",
        f"无替换独立有符号预报的日观测和完整终态最大绝差 {peak(zero):.3g}。全替换对教师的相关日值、半小时量、根系支持和活动检查的最大绝差 {peak(relevant):.3g}，超门限元素 {sum(r['mismatch'] for r in relevant)}。",
        "相关连续量按绝对差 1e−8 校验，离散量精确匹配。",
        "",
        "**单独的辅助导度检查。** 导度原始数值未通过绝对门限。既有 [DAILY_REPLAY.md](DAILY_REPLAY.md) 曾在相同物理入口上追溯标量与矢量 C3 的浮点差异，Yin 解中除以 `leaf_ci-ci_star` 可放大舍入差。当前 `architecture_model.signed_living` 给碳步骤的光合量只有 `x.gpp`。`gs_sum` 被写入诊断记录，根权重、气象、湿度和碳状态也不读取该记录。因此在其他入口和 GPP 相同的条件下，单独改变导度诊断不影响日更新或后续轨迹。",
        "",
        "|导度诊断|超门限数 / 总数|最大绝对差|最大单轨迹相对 L2 误差|",
        "|---|---:|---:|---:|",
    ]
    for name in b.CONDUCTANCE_DIAGNOSTICS:
        rows = [r for r in full if r["field"] == name]
        relative = max((r["relative_l2"] for r in rows if r["relative_l2"] is not None), default=float("nan"))
        lines.append(
            f"|{name}|{sum(r['mismatch'] for r in rows)} / {sum(r['count'] for r in rows)}|{peak(rows):.3g}|{relative:.3g}|"
        )
    lines += [
        "",
        "## 归一化误差",
        "",
        "A 为五组轨迹、六分量等权平均。D 为四个变化组各自减去原配置后的物理与混合增量差。使用 `shared_score` 的月均通量和年末库存、按原配置物理 RMS 及既有下限归一化。另直接将两项呼吸相加计算 Ra，其归一化下限 0.15，作为附加诊断。表中单项是只换此项后误差下降量，Shapley 为所有替换顺序的平均边际下降量，负值表示误差增加。",
    ]
    primary = grouped.get("paired", [])
    if primary:
        lines += [
            "",
            "两种子共同完整站，站及种子等权。A、D 为训练误差，不作独立空间推广判断。",
            "",
            "|指标|无替换|W|Q|W+Q|T|W+T|Q+T|全替换|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for metric in ("A", "D"):
            r = mean_effect(primary, metric)
            lines.append("|" + metric + "|" + "|".join(f"{r[f'E{i}']:.6g}" for i in range(8)) + "|")
        lines += [
            "",
            "|指标|W 单项|Q 单项|T 单项|W Shapley|Q Shapley|T Shapley|",
            "|---|---:|---:|---:|---:|---:|---:|",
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
            r = mean_effect(primary, metric)
            lines.append(
                "|"
                + metric
                + "|"
                + "|".join(f"{r[f'{kind}.{key}']:.6g}" for kind in ("singletons", "shapley") for key in b.FACTORS)
                + "|"
            )
        lines += [
            "",
            "## 站间和种子差异",
            "",
            "|组别|A 无替换|A W/Q/T Shapley|D 无替换|D W/Q/T Shapley|",
            "|---|---:|---:|---:|---:|",
        ]
        for name in [*(f"seed{seed}" for seed in b.SEEDS), *sites]:
            if name not in grouped:
                continue
            a = mean_effect(grouped[name], "A")
            d = mean_effect(grouped[name], "D")
            lines.append(
                "|"
                + name
                + f" ({a['n']})|{a['E0']:.6g}|"
                + "/".join(f"{a[f'shapley.{k}']:.5g}" for k in b.FACTORS)
                + f"|{d['E0']:.6g}|"
                + "/".join(f"{d[f'shapley.{k}']:.5g}" for k in b.FACTORS)
                + "|"
            )
        lines += ["", "|交互项|A|D|", "|---|---:|---:|"]
        a = mean_effect(primary, "A")
        d = mean_effect(primary, "D")
        for key in ("W+Q", "W+T", "Q+T", "W+Q+T"):
            lines.append(f"|{key}|{a[f'interactions.{key}']:.6g}|{d[f'interactions.{key}']:.6g}|")
        lines += [
            "",
            "## 过程判断",
            "",
            f"湿度剖面经原根系物理传播的贡献占 A 总下降的 {100 * a['shapley.W'] / a['E0']:.1f}%，占 D 总下降的 {100 * d['shapley.W'] / d['E0']:.1f}%。单独换入 W 后仍有明显响应误差。再换入地表比湿，A 和 D 分别下降至 {a['E3']:.5f} 和 {d['E3']:.5f}，约为无替换的 {100 * a['E3'] / a['E0']:.1f}% 和 {100 * d['E3'] / d['E0']:.1f}%。",
            f"W 与 Q 的二阶交互为 A {a['interactions.W+Q']:+.5f}、D {d['interactions.W+Q']:+.5f}。土壤和近地面湿度的共同误差传播对参数响应尤其重要。Q 单项效果较小的站或网络，仍可能在 W 修正后的状态中表现出较大 Q 影响。",
        ]
        for site in paired:
            sd = mean_effect(grouped[site], "D")
            largest = max(b.FACTORS, key=lambda factor: sd[f"shapley.{factor}"])
            if largest != "W":
                lines.append(
                    f"{site} 站 D 中 {largest} 的贡献最大（{sd[f'shapley.{largest}']:.5f}），其 W 和 T 分别为 {sd['shapley.W']:.5f} 和 {sd['shapley.T']:.5f}。站间差异应保留。"
                )
        lines.append(
            "湿度剖面和地表比湿同时进入光合及反馈，实际网络改进能否达到这些条件替换的改善幅度，需另外在自主轨迹及物理回代中检验。"
        )
    else:
        lines += ["", "两种子无共同完整站，无法计算配对汇总。"]
    lines += [
        "",
        "## 复算与资源",
        "",
        "使用独立的原 `training_probe.forward` 验证无替换输出。全替换验证使用冻结教师同站同参数组的标签。重新打开逐日数组、核对各数组和包的 SHA-256，从保存的日值复算无替换的控制、全替换的日观测控制、所有成功组合的标准化误差及 Shapley。",
        f"格式整理和导度补充检查后重新运行全部 640 条原有轨迹。与第一次运行逐数组比较，保存的 {sum(r['arrays'] for r in replication)} 个数组中 {sum(r['bitwise_arrays'] for r in replication)} 个数组的 SHA-256 完全相同，{sum(r['elements'] for r in replication)} 个元素中 {sum(r['numeric_unequal'] for r in replication)} 个数值不等，最大绝差 {max(r['max_abs'] for r in replication):.3g}。两次共同控制的参考和实际过程数组哈希对比共 {sum(r['control_arrays'] for r in replication)} 项，差异 {sum(r['unequal_control_hashes'] for r in replication)} 项。首次执行脚本原文逐字节保留。",
        f"本地双精度 ORCJAX，首次两份权重分别固定于 CPU10、CPU12，共 {sum(r['cpu_s'] for r in original_reports.values()) / 3600:.3f} 核时。复跑分别固定于 CPU10、CPU14，共 {sum(r['cpu_s'] for r in reports.values()) / 3600:.3f} 核时。复跑最大单进程工作集 {max(r['peak_mib'] for r in reports.values()):.1f} MiB（本地汇总未计）。",
        "",
        "- [逐种子、站和分量误差及交互](BRIDGE_SWAP_EFFECTS.tsv)",
        "- [控制逐量明细](BRIDGE_SWAP_CONTROLS.tsv)",
        "- [各次替换状态与时间](BRIDGE_SWAP_ATTEMPTS.tsv)",
        "- [两次运行的逐数组数值与指纹比较](BRIDGE_SWAP_REPLICATION.tsv)",
        f"- [复跑数组与身份、权重 43]({(root / 'seed43').as_posix()})",
        f"- [复跑数组与身份、权重 71]({(root / 'seed71').as_posix()})",
        f"- [首次运行数组、计时及执行脚本原文]({original.as_posix()})",
        "",
        "运行命令（在研究 checkout 中执行，两个种子进程各占其指定核）：",
        "",
        "```powershell",
        "$env:PJRT_NPROC='1'; $env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'",
        "$env:MKL_NUM_THREADS='1'; $env:JAX_PLATFORMS='cpu'; $env:JAX_ENABLE_X64='1'",
        f"conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_swap --root E:/ORCHIDEE-MAN-JAX --cache tmp/bridge_swap/cache43 --output {root.as_posix()}/seed43 --seed 43 --cpu 10",
        "# 另一份将目录和种子替换为 71，将 CPU 替换为 14。",
        f"conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.bridge_swap_summary --input {root.as_posix()} --original {original.as_posix()} --output research/monthly_coarse_graining",
        "```",
        "",
    ]
    return "\n".join(lines)


def main(args):
    reports, original_reports, complete, attempts, controls, replication = read(args.input, args.original)
    sites = reports[b.SEEDS[0]]["site_order"]
    paired, grouped = groups(complete, sites)
    effects = [
        dict(group=name, metric=metric, **mean_effect(group, metric))
        for name, group in grouped.items()
        for metric in group[0]
    ]
    tsv(args.output / "BRIDGE_SWAP_EFFECTS.tsv", effects)
    tsv(args.output / "BRIDGE_SWAP_CONTROLS.tsv", controls)
    tsv(args.output / "BRIDGE_SWAP_ATTEMPTS.tsv", attempts)
    tsv(args.output / "BRIDGE_SWAP_REPLICATION.tsv", replication)
    (args.output / "BRIDGE_SWAP_RESULTS.md").write_text(
        render(
            reports,
            original_reports,
            complete,
            attempts,
            controls,
            paired,
            grouped,
            replication,
            args.input,
            args.original,
        ),
        encoding="utf8",
    )
    print("complete site/seed groups", len(complete), "paired sites", paired, "attempts", len(attempts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
