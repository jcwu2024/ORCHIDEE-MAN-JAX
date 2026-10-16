"""Update current entries from actual terminal analysis; never invent missing timers."""
from pathlib import Path
import json,statistics
e=Path(__file__).resolve().parent; root=e.parents[3]; docs=root/'docs/research/global_throughput'
a=json.loads((e/'model-result.json').read_bytes()); t=a['terminal']; acct=a['accounting']
def number(value, digits=3):return 'not reached' if value is None else f'{value:.{digits}f}'
def gate_text(value):
    if not value['reached']:return 'not reached'
    return f"{value['passed']}/{value['count']} PASS，{value['failed']} FAIL，leaves={value['compared_leaves']}"
core=a['warm_core']; wrap=a['warm_wrapper']; complete=a['all_required_stages_complete']
warm=(f"5次warm core/wrapper中位{number(core.get('median_seconds'),6)}/{number(wrap.get('median_seconds'),6)}秒，"
      f"wrapper {number(wrap.get('point_days_per_second'),6)} point-days/s" if core['reached'] and wrap['reached'] else 'warm吞吐未取得')
warm_cost=(f"warm wrapper单位费用情景为CNY{wrap['CNY_per_point_day_at_0_05']:.12f}/{wrap['CNY_per_point_day_at_0_07']:.12f}每point-day（费率0.05/0.07未核实）；不另加到完整父费用。" if wrap['reached'] else 'warm单位费用没有已封存计时可算。')
util=(f"warm core/wrapper每次controller+worker CPU-time/wall所算busy-core中位{statistics.median(core['sampled_busy_core_equivalents']):.6f}/{statistics.median(wrap['sampled_busy_core_equivalents']):.6f}，4allocated CPU归一利用率中位{statistics.median(core['sampled_parent_utilization_fraction']):.6%}/{statistics.median(wrap['sampled_parent_utilization_fraction']):.6%}。" if core['reached'] and wrap['reached'] and core['sampled_busy_core_equivalents'] and wrap['sampled_busy_core_equivalents'] else 'warm CPU利用率未封存。')
diag='唯一无模型诊断15895364已COMPLETED0:0/6秒；同job allocation cpuset[18,64,74,81]只有3个sysfs package/core keys，cores/none准入均FAIL、selector blocked。none不能补回第四核；内部Slurm/plugin机制仍未独立证明。'
model=(f"新独立授权的n32模型pilot15897520已{t['scheduler_state']}/{t['ExitCode']}，完整父{t['ElapsedRaw']}秒、4allocated CPUs；"
       f"真实pre-JAX exact4门{'PASS' if a['admission_passed'] else '未通过'}，{sum(w['ready'] for w in a['workers'])}/4 worker ready。"
       f"CPU内部strict：{gate_text(a['CPU_internal_strict'])}；reset：{gate_text(a['frozen_reset'])}。{warm}。"
       'GPU门和scientific false单列；不把stage strict聚合与CPU strict混同。submission1/remaining0、已关闭，不retry或扩48。')
old_diag='2026-10-16新明确授权的唯一cnall无模型诊断已提交job15895364；截至2026-10-16T02:14:39Z仍PENDING/Resources，固定ibc11b02n24当前CPUAlloc53/56，仅余3个scheduler CPU，4CPU请求未获allocation。新attempt/独立registry先于唯一sbatch落盘，submission_count1/remaining0；不取消、改限制或重提。PrivateData=jobs使占用job ID/end不可见，不能给出释放ETA；scontrol的2027 StartTime不是实际启动。'
old_pilot='可独立审阅[历史成功节点4worker候选](CPU4_N32_PILOT_REVIEW.md)：只在原提交wrapper增加nodelist=ibc11b09n32，复用bae03d9e及原259936…参考准入，无生产代码diff/新pin；4CPU/4worker/90分钟，最坏6核时、未核实CNY0.30/0.42。历史单核实际准入+当前IDLE快照不是当前4物理核证明，未来pilot仍须原pre-JAX精确核门实证；不以跑完n24或解决所有集群节点为前置，尚未批准/提交模型pilot。'
for name in ['README.md','SERVER_BENCHMARK.md','SUPERVISOR_HANDOFF.md','NEW_PROJECT_PROMPT.md']:
    path=docs/name; text=path.read_text(encoding='utf-8')
    assert old_diag in text or diag in text,name
    text=text.replace(old_diag,diag)
    if old_pilot in text:text=text.replace(old_pilot,'最新[n32模型pilot终态](CPU4_N32_PILOT_REVIEW.md)：'+model)
    changes={
      '免费诊断只证机制；本次v2 cnall诊断仍pending，另备n32 placement-only待审pilot，不实施hint/TPC或模型重试。':'免费诊断只证机制；本次v2诊断已证新job allocation只有3核，n32模型pilot独立执行并在终态报告单列，不实施hint/TPC或模型重试。',
      '免费15878262验证机制；新唯一15895364仍PENDING/Resources、无cnall masks，paid submission1/remaining0。n32模型pilot仅待审。':'免费15878262验证机制；15895364已COMPLETED0:0/6s，同job allocation仅3核，none/selector不能修复；独立n32模型结果另列。',
      '新cnall诊断已唯一提交且仍pending；保留原限制，不重提或扩48。n32模型pilot未批准/提交。':'新cnall诊断及独立n32模型pilot均已终态关闭，各submission1/remaining0；不重提或扩48。',
      'CPU4/48扩展、年度/50年':'CPU48扩展、年度/50年',
      'v2 job15895364已唯一提交、尚无allocation，不能给出新的allocation/step/task根因或none生产修复。':'v2 job15895364已终态，证明其allocation本身只有3核；none不补核，selector正确阻断，不构成生产修复。',
      '及[4worker审阅对象]':'及[4worker模型终态]',
      '目标dry-run通过，submission0。原n24诊断若随后执行，再据真实JSON physical_model_admission.status/keys修正结论；batch/CLI0不等于准入PASS。':'目标dry-run既有通过；本次独立授权的模型submission1/remaining0。n24诊断实际physical_model_admission失败，batch/CLI0不等于准入PASS。',
      '新诊断pending仍未补齐这些证据；':'新诊断已补齐自身job allocation/step/task证据，但不能追认旧job masks；',
      '新cnall唯一诊断已提交且pending/remaining0；n32模型pilot仍须独立明确批准。':'新cnall诊断与独立n32模型pilot均已终态关闭、remaining0；任何新提交仍须独立明确批准。',
      'v2有whole-system只读采集但尚未获allocation，':'v2已有真实whole-system及同job allocation证据，',
      '精确未来命令bash ':'本次唯一已执行命令bash ',
      '保留唯一pending15895364和原限制；n32 proposal可独立审阅。':'15895364与n32模型15897520已终态关闭，结果分别见两份当前报告。',
      '最近paid pilot仍为job15869035':'历史v3 paid pilot为job15869035',
      '本次相对旧50864只改launcher和startup测试':'旧v3相对50864只改launcher和startup测试',
      '本次没有重跑预检、反序列化科学数组或跑模型':'该旧v3在JAX前失败；本次n32模型执行另见当前终态，未重复已有参考预检',
      '最新v3完整父':'历史v3完整父',
      '持久cache命中未经跨worker实测':'持久cache命中须由本次逐worker真实事件判定',
      '磁盘cache命中未经跨worker实测。':'本次磁盘cache真实事件见n32终态，不能因共用namespace宣称命中。',
      '不包含可直接用的pool4吞吐结论。':'未收录本次n32结果；本次pool4的达成边界、数值门和计时见独立终态报告。',
      '磁盘缓存能否跨worker命中仍待实证。':'本次四worker各有cache MISS且无hit，不承诺跨worker共享收益。',
      '严格同量CPU/GPU比较仍缺：CPU独立任务在同总任务、相同输入分布/时间窗下的实测，以及对应代码/科学身份与完整输出审查。':'严格同量CPU/GPU B1024比较仍缺：CPU相同有序2048任务、输入分布/时间窗的实测及来源/完整输出审查；本次已完成64真点/896 point-days。',
      'CPU24与80均为socket0/core24，25为core25、79为core23；':'旧launch-context的lscpu归一编号为CPU24与80均socket0/core24，25为core25、79为core23；不可与新诊断sysfs稀疏core_id逐值互换；',
      '有限差异后的单列探索计时只是待主管决定候选，须先过结构/dtype/非有限/isolation/reset硬门，本轮未实现。':'本次已沿用原GPU有限超差exploratory政策，CPU内部strict及reset硬门通过并完成计时，scientific_acceptance=false；CPU内部strict有限超差后的放行或其他未来策略变化仍须新决策。',
    }
    for old,new in changes.items():text=text.replace(old,new)
    if name=='README.md':
        anchor='| [v3单次pilot终态]'
        if '| [n32模型pilot终态]' not in text:text=text.replace(anchor,'| [n32模型pilot终态](CPU4_N32_PILOT_REVIEW.md) | '+model+' |\n'+anchor,1)
    if name=='SERVER_BENCHMARK.md':
        anchor='| 首次CPU pool4 pilot'
        if '| 本次n32 CPU pool4 |' not in text:text=text.replace(anchor,'| 本次n32 CPU pool4 | job15897520，'+str(t['scheduler_state'])+'，已完成64真点/896 point-days每次；'+warm+' | CPU strict/reset与GPU门分列见当前终态；无48worker或GPU B1024同总量结果 |\n'+anchor,1)
        text=text.replace('64真点/896 point-days目标；','已完成64真点/896 point-days每次；')
        if '本次n32实际启动/cache' not in text:text=text.replace('## 工作量与GPU比较','本次n32实际启动/cache、四worker内存、CPU strict/reset、GPU门及first/warm完整数据以[当前终态](CPU4_N32_PILOT_REVIEW.md)为准。历史前两次零worker不再代表本次运行；192GB支持48worker仍未经实测。\n\n## 工作量与GPU比较',1)
    path.write_text(text,encoding='utf-8',newline='\n')
rows=[]
for w in a['workers']:
    timing=w['timing']; observations=w['runtime_observations']; post=observations.get('post_compile',{})
    rows.append(f"| {w['cpu']} | {w['ready']} | {number(w['startup_wall_seconds'])}/{number(w['startup_CPU_user_system_seconds'])} | "
        f"{number(timing.get('pool_scalar_once_lower_seconds'))}/{number(timing.get('pool_scalar_once_compile_seconds'))} | "
        f"{number(post.get('RSS_bytes',0)/1024**3) if post else 'missing'} | {number(w['peak_RSS_bytes']/1024**3) if w['peak_RSS_bytes'] is not None else 'missing'} | "
        f"{len(w['observed_persistent_cache_hits']) if w['observed_persistent_cache_hits'] is not None else 'missing'} |")
policy=a.get('pool_resource_policy') or {}; peak=policy.get('peak_observed_summed_RSS_bytes')
report=f'''# n32四worker模型pilot终态

更新：2026-10-16。**{model}** 本对象由独立明确授权执行一次，原先“待审/未提交”状态已由本终态替代。n24诊断与本模型grant、输出和费用分开。

## 实际执行与工作边界

| 项目 | 实际值 |
| --- | --- |
| job / node | 15897520 / {t['node']} |
| 终态 / report | {t['scheduler_state']} / {t['ExitCode']}；{a['model_report_status']} |
| UTC+8 Submit / Start / End | {t['Submit']} / {t['Start']} / {t['End']} |
| pin/ref | `bae03d9ef78726f00987737cdc58eac705a922ae` / `codex/global-cpu-scalar-pool-v3` |
| cwd | `/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/global-throughput-cpu-scalar-pool-v3`；终态pin不变且clean |
| 授权与实际资源 | cnall、固定ibc11b09n32、1node/1task/4billable CPUs/4独立B1 workers/0GPU；5400秒上限；nonexclusive/no-requeue/no mem |
| 原限制 | 启动并发1、每worker1200秒、命令300秒、RSS abort64GiB、host guard64GiB、RLIMIT_AS unset；未改变 |
| wrapper SHA | `3c638d1d37960c640494a43bab46296a007fe70601b10e56f8381def01c852cc` |
| 完整父费用 | 4×{t['ElapsedRaw']}/3600={acct['allocated_core_hours']:.9f} allocated-core-hours；未核实0.05/0.07→CNY{acct['CNY_at_0_05']:.9f}/{acct['CNY_at_0_07']:.9f} |

唯一实际提交入口（不是新执行指令）：`bash /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/PROPOSED_CPU4_N32_PILOT.sh`。独立attempt/registry在唯一sbatch前落盘，submission1/remaining0；终态仅关闭自身record，没有取消、重提、延长或更改live限制。

实际pre-JAX admission证明所选4核`[0,1,2,3]`，controller绑定`[0]`并与worker0共享该核，线程变量均1。每worker保留轮转分配的16个点（现有pickle暂时加载64点后释放其余）；每任务完整Days2–8后把自身末态传入Days9–15，共896 point-days/complete run，48半小时步/天、760 native leaves/masks/dtypes和原物理顺序不变。

## 启动、cache与内存

| worker CPU | ready | startup wall/CPU-s | lower/compile秒 | postcompile RSS GiB | 进程HWM GiB | 记录cache hits |
| --- | --- | --- | --- | --- | --- | --- |
{chr(10).join(rows)}

pool全部ready为controller recorder elapsed {number(a['persistent_pool_ready_seconds'],6)}秒；本次四worker均有真实persistent cache MISS、无hit，各有不同StableHLO SHA/key。逐worker StableHLO SHA、真实cache events、pre-import/precompile/postcompile/first/warm内存与affinity见[紧凑结果](../../../outputs/research/global_throughput/cpu-scalar-pool-n32-20261016/model-result.json)。不同进程仍各自lower/compile，只有真实hit事件才成立缓存复用；不能因共用namespace宣称命中。实际采样aggregate RSS峰值{number(peak/1024**3) if peak is not None else 'missing'}GiB，包含controller及当时存活worker；各进程HWM不同时，不能把HWM相加冒充同时RSS。采样阈值不是OS硬RSS限制或Slurm内存reservation；4worker证据不承诺192GB可驻留48worker。

## 数值门与计时

- CPU内部strict（相对原scalar）：{gate_text(a['CPU_internal_strict'])}。
- 冻结初态reset repeat：{gate_text(a['frozen_reset'])}。
- GPU参考门：{gate_text(a['GPU_reference_gates'])}；既有有限差异exploratory政策保持，scientific_acceptance=false。stage的strict_numerical_passed={a['strict_numerical_passed']}是包含GPU门的聚合，不能改称CPU strict结论。
- 第一轮core：{number(a['first_core_seconds'],6)}秒。first-wrapper **missing**：当前harness先core后collect，没有独立first-wrapper timer，不能把first core或首个warm wrapper改名填入。
- {warm}。core包含dispatch/barrier和全输出完成同步，排除完整host物化/IPC；wrapper包含新传输、完整计算、host输出物化/IPC。中位数不可相减当纯开销。
- core范围{number(core.get('min_seconds'),6)}–{number(core.get('max_seconds'),6)}秒，wrapper范围{number(wrap.get('min_seconds'),6)}–{number(wrap.get('max_seconds'),6)}秒；各5个原始wall/CPU样本完整保存在结果JSON。
- {util} {warm_cost}
- 第一轮已完成{a['first_core_completed_real_points']}真点/{a['first_core_completed_point_days']}point-days；完整raw输出远端保存={a['full_first_outputs_saved_remotely']}；measurement_status={a['measurement_status']}，all_required_stages_complete={complete}。

{('失败原因：`'+str(a['model_report_message'])+'`。保留已达边界和partial recorder，不把未达门或计时补成结果。') if a['model_report_message'] else '全部阶段是否完成由真实stage manifest及上述数值门分列证明；scientific false不升级。'}

完整父费用含启动、四worker编译、科学门、IO和退出，只计一次，不再加step。n24诊断15895364父6秒/4CPU的0.006666667核时与CNY0.000333333/0.000466667另列，旧scalar费用不重复计。完整父TotalCPU={a['full_parent_CPU_accounting']['TotalCPU_seconds']:.0f} CPU-s（01:13:55），4435/3371={a['full_parent_CPU_accounting']['average_busy_core_equivalents']:.6f} busy cores，4CPU归一{a['full_parent_CPU_accounting']['allocated_CPU_utilization_fraction']:.6%}；这包含串行编译，与上面warm约93.5%分开。逐次warm的worker+controller CPU样本见结果。

## 不变的身份与证据

| 身份 | SHA/tree |
| --- | --- |
| jax_orchidee物理tree（不是commit） | `75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba` |
| 原认证science SHA | `11b6db89c467c25bee347528838844c5ca7e1c36dd1adb5bbdc082b5513fc2f5` |
| actual science source SHA | `b33450cae9cd8c9b2d5f7c6075fe270f461887edc09c77417c5e820a5c18fab8` |
| prepared FULL64 | `be83763773c2e515bc15743befa3f26beee885ccbcb14f387e15b13c387a4dc7` |
| GPU参考 | `a3a871e69d8bcb06565f463da43f864938aa5cedeb998cd61c2f1224c14555b6` |
| CPU scalar stage | `1cddeaf80c2fc36f173835a5ff1bd4d8d520b144d4c96289ef6fe86dde898dfa` |
| scalar admission | `259936bb09f5d0006895b1f5ae17fa298c0baada07edcb23b2355ed892ef796a` |

原始参考路径沿用[原review](../../../outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/pilot-review.json)。不借研究分支碳修复tree，CPU strict/reset、结构/dtype/离散/非有限/隔离门与atol1e-8/rtol1e-10不变。GPU B1024背景28672重复lane-days不是本次896真点point-days的同总量对比；无48worker实测、年度/50年、同机Fortran、10×或训练接受结论。

本轮[新source manifest](../../../outputs/research/global_throughput/cpu-scalar-pool-n32-20261016/model-source-manifest.json)、[完整sacct](../../../outputs/research/global_throughput/cpu-scalar-pool-n32-20261016/model-receipts/model-terminal-sacct.psv)、[唯一父行](../../../outputs/research/global_throughput/cpu-scalar-pool-n32-20261016/model-receipts/model-terminal-parent.psv)、[终态receipt](../../../outputs/research/global_throughput/cpu-scalar-pool-n32-20261016/model-receipts/model-terminal-receipt.json)、[registry收据](../../../outputs/research/global_throughput/cpu-scalar-pool-n32-20261016/model-receipts/model-registry-terminal-receipt.json)、[本地逐文件核验](../../../outputs/research/global_throughput/cpu-scalar-pool-n32-20261016/model-recovery-verification.json)保留。科学数组仍在远端，未为分析下载/反序列化，未重新bulk hash旧参考。诊断和模型两个自身record分别关闭，其余52个无关registry原值保持，不复制整表。

本次production源码diff0，复用既有14startup/18launcher/81interface与参考加载15866448，不重跑full preflight/compile/model。后续paid提交、改资源/限制或扩48均需新的明确授权；本终态不产生余额或自动任务。
'''
(docs/'CPU4_N32_PILOT_REVIEW.md').write_text(report,encoding='utf-8',newline='\n')
print('Current entry initial substitutions and n32 terminal report written; inspect remaining stale phrases before delivery.')
