# D17 独立部署与恢复

从 r11 起，D17 训练、评价和恢复不再使用其他实验的工作树、旧参考目录、第三方模块目录或 C108 启动器。设备对照和正式入口从 r12 起共同使用独立环境。D17 的旧试验仅用于核对复现性。正在运行的历史实验及重放旧版本仍可能需要原件，**本次没有删除、移动或授权清理任何旧材料**。

当前入口采用[方案 C](LOSS_SCALE.md)，[r15 免费 CPU 预检](C_PREFLIGHT.md)后正式作业共获三次单独授权。最近一次已在第 12 轮中断，[运行结果与恢复指针](FIT_C_06_15.md)已核对，无续投授权。r13 的[A 性能记录](OPTIMIZATION_RESULTS.md)留作时间估算，r14 的目标统计作尺度来源。下文 r11–r14 重放用原提交，不能在 C 版入口中运行历史诊断。C 部署时保留共享依赖，完成下述签章核对后执行 `bash "$p/fit-d17.sh" check` 和 `bash "$p/fit-d17.sh" check 5`，不执行旧设备脚本。脚本的 `check` 只接受已登记的预检目标，不使用 `check 15`。

## 路径与版本

服务器根为 `/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX`，下表路径相对该根。实验代号为 `hybrid-d17-20261231`。独立登记为 `runtime/deployment/registry.json` 的 `hybrid_d17_independent_20261231`。旧版登记原样保留。

| 材料 | 位置及用途 |
|---|---|
| 固定源码 | `runtime/deployment/repository.git` 中的 `refs/experiments/hybrid-d17-20261231/r12`，提交 `625a59a3590ccd4d56006c2176b285d164605fd6`，物理树 `6219279e75803ed1d36847771e56e18689a55001`。r11 `f8b9518d` 用于真实迁移核验，r12 仅增加计时与测试 |
| 程序 | `runtime/transfer/hybrid-d17-20261231/r12` 内为本次 d17 目录和登记。由同一提交提取其余 1,088 个 Python 文件到 `../shared-v1/src-17d43f6860d0482bf84c64aa503a25e32bd7f6747bab68c34e9cf520d69da760.zip`。ZIP 实际 SHA-256 为 `5bc41b385b9a8a43a53ce60c84f3e52c56e263c88ce706f21dea3a28c4b79990`，r11 和 r12 共用。目录名摘要对应清单，文件摘要对应字节 |
| 解释器 | 复用 `.venvs/orcjax_gpu` 的 CPython 3.11.15 和 JAX 0.4.38。免费 CPU 迁移验证强制走该环境的 CPU 后端。保留 uv 管理的实际解释器。仅部署登记用 `.venvs/orcjax_cpu/bin/python` 标准库。外部 37 项校验见 [environment.json](environment.json)，含发行包 RECORD、ptxas、nvlink 和兼容驱动。保留 `runtime/toolchains/cuda-nvlink-12.6.85`、`runtime/toolchains/cuda-runtime-compat-12.3.101-driver-545.23.08` |
| 兼容库 | `runtime/transfer/hybrid-d17-20261231/shared-v1/support-v1.zip` 的 SHA-256 为 `da03f2de3563a01ef4508aa8bad2f343259d783eace0fc15370694bef776bab5`。11 个 Linux 运行库和 138 个 Python 支持文件，共 3,676,143 压缩字节。全部为独立文件，不含历史目录的符号链接或整套 JAX 环境 |
| 科学数据 | `runtime/outputs/research/compact-d16-formal-20261230` 与 `compact-d16-vault-20261230` 下已分配的 Compact df0319fd 分片。只读 `runtime/outputs/research/hybrid-d17-20261231/routes` 的签章分组索引。入口核对摘要 `abd2339250fd1ef453068bcb79ca12c931528999a78b60e811e7377dfa480d79`，只允许训练与验证用途。气象、参数和重启源已在母本，运行不挂旧 reference，独立测试 67 站没有路由 |
| 运行状态 | `runtime/outputs/research/hybrid-d17-20261231` 下按任务独立命名，正式训练预留 `fit-01`。单独设备验证用 `cpu-01`、`gpu-17837197-16` 和当前版本的 `speed-r12-cpu` 对照。它们只在测试命令读入，不是正式拟合的前置训练 |

## 重建与检查

1. 依主树服务器规则用增量 bundle 同步。需要该 bundle 的前置 Git 对象，可从原仓库恢复。先验文件、声明 SHA 和历史，再非强制导入新引用。保留活跃版本和旧登记，禁止在在途目录原地改代码。
2. 每个新版本用独立空目录放 `source.bundle` 和从已验提交导出的 d17 目录。在已批准的测试节点操作。仅首次需要从项目归档恢复 `shared-v1/support-v1.zip`，不需要从旧实验提取任何文件。下列示例中的变量按实际新版本填写，仅用于有部署授权的重建，不重复投作业。

```bash
set -euo pipefail
umask 077
rt=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tag=hybrid-d17-20261231
p=research/monthly_coarse_graining/d17
cd "$rt/transfer/$tag/$rev"
repo=$rt/deployment/repository.git
ref=refs/experiments/$tag/$rev
printf '%s  %s\n' "$bundle_sha" source.bundle |sha256sum -c -
git --git-dir="$repo" bundle verify "$PWD/source.bundle"
test "$(git bundle list-heads source.bundle |awk '{print $1}')" = "$commit"
git -c gc.auto=0 --git-dir="$repo" fetch "$PWD/source.bundle" "refs/heads/research/efficient-differentiable-hybrid:$ref"
test "$(git --git-dir="$repo" rev-parse "$ref")" = "$commit"
git --git-dir="$repo" archive "$commit" -- "$p" |tar xmf -
before=$(sha256sum "$rt/deployment/registry.json" |cut -c1-64)
"$rt/../.venvs/orcjax_cpu/bin/python" -I -B "$p/deploy.py" "$rev" "$commit" "$bundle_sha" "$before"
sha256sum --quiet -c checks.sha256
bash "$p/fit-d17.sh" check
# C uses the continuation check. Older device probes belong to their original revisions.
bash "$p/fit-d17.sh" check 5
```

3. [deploy.py](deploy.py) 从登记的 Git 对象逐个检查源码，不依赖分支头或其他 checkout。固定依赖和每次发行清单分开。构建检查源、实际文件哈希、无旧工作树 alternate、母本签章和共享登记并发变化。遇到不一致先核登记，不强行覆盖。同一批次续跑只能在原绑定下重新挂载。恢复到新存储时保留原绝对路径和原发行回执。
4. [runtime.sh](runtime.sh) 用空环境显式传参，Python 采用 `-I -B`。[entry.py](entry.py) 在启动阶段限制项目文件访问和加载来源。实际导入、搜索路径、运行库映射与版本写至日志的 `D17_RUNTIME`。缺少合法的兼容库会触发 GLIBC 错误，不能仅复制脚本。启动前还需复核真实设备和调度配额。
5. 免费 CPU 迁移样例为 `bash research/monthly_coarse_graining/d17/check.sh r11 18 transfer transfer-01`。此例已经完成，输出目录不可复写。三训练窗真实更新与恢复、311 训练站连续 50 年评价均通过。r12 重用了源码包与原拟合脚本，另实测 217 和 311 两窗更新，核对 64 窗顺序及输入。测试权重不转入生产。
6. 正式训练只在获批单卡分配运行。恢复时检查 `normalization.json`、签章与中间统计、`binding.json`、`device-gate.json`、`head.json` 指向的数字快照、逐轮端点与评价回执。重建原排列和已完成前缀，复核有效窗、失败原因、权重、Adam 和学习率。遇 `blocked-*.json` 先处理故障，禁止跳游标。首轮完成训练但尚缺评价时，只续缺失的评价。

## 归档和复核

工作站证据位于 `E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/d17_20261231`。增量归档位于 `N:/jcwu/ORCHIDEE-MAN-JAX/hybrid-d17-20261231`，按同级 JSON 回执核包后独立恢复。只需按列出的依赖恢复历史小样才能逐项重放对照。新训练仅保留原正式科学源和实际生产状态，不使用历史试更新。可在 ORCJAX 下运行 `python -B -m research.monthly_coarse_graining.d17.optimize_audit <证据根>`，仅执行离线数值和凭据核验。
