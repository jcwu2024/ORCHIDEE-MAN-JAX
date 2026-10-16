"""Update current entry documents from the saved pending-job snapshot."""
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
DOC=ROOT/'docs/research/global_throughput'
REL='../../../outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/'

def write(name,text): (DOC/name).write_text(text,encoding='utf-8',newline='\n')

def replace_para(text,prefix,replacement):
    parts=text.split('\n\n'); matches=[i for i,p in enumerate(parts) if p.startswith(prefix)]
    assert len(matches)==1,(prefix,matches)
    parts[matches[0]]=replacement
    return '\n\n'.join(parts)

def main():
    summary=json.loads((HERE/'result-summary.json').read_bytes()); assert summary['state']=='PENDING'
    stamp=summary['snapshot_utc']
    lead=f'2026-10-16新明确授权的唯一cnall无模型诊断已提交job15895364；截至{stamp}仍PENDING/Resources，固定ibc11b02n24当前CPUAlloc53/56，仅余3个scheduler CPU，4CPU请求未获allocation。新attempt/独立registry先于唯一sbatch落盘，submission_count1/remaining0；不取消、改限制或重提。PrivateData=jobs使占用job ID/end不可见，不能给出释放ETA；scontrol的2027 StartTime不是实际启动。'
    nextline='可独立审阅[历史成功节点4worker候选](CPU4_N32_PILOT_REVIEW.md)：只在原提交wrapper增加nodelist=ibc11b09n32，复用bae03d9e及原259936…参考准入，无生产代码diff/新pin；4CPU/4worker/90分钟，最坏6核时、未核实CNY0.30/0.42。历史单核实际准入+当前IDLE快照不是当前4物理核证明，未来pilot仍须原pre-JAX精确核门实证；不以跑完n24或解决所有集群节点为前置，尚未批准/提交模型pilot。'
    report=f'''# CPU物理核绑定诊断：唯一cnall作业排队，因果证据尚缺

更新：2026-10-16。**job15895364已唯一提交，但截至{stamp}仍PENDING/Resources；没有新的cnall allocation、cpuset或物理准入结果。** 原失败的allocation/step/task根因仍未建立。原科学、生产绑定和精确package/core硬门不改。

## 本次授权与实际状态

{lead}

| 项目 | 精确对象 |
| --- | --- |
| pin/ref | `e5d4d858a7fa760b2739da47489f01222bead021` / `codex/global-cpu-physical-binding-v2` |
| cwd | `/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/global-cpu-physical-binding-v2`，只读核验clean、三源码与pin逐字节一致 |
| 已执行提交入口 | `bash /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu-physical-binding-20261015/PROPOSED_CNALL_DIAGNOSTIC.sh`；只调用一次sbatch，job15895364 |
| 提案SHA256 | `886de67a8bdf92e73425a8e1a333b95fdf35902ca8de2ffa2817d48aff19545d` |
| 请求 | cnall，nodelist ibc11b02n24，1node/1task/4billable CPUs/0GPU/300秒，nonexclusive/no-requeue/no mem |
| 最大用量/未核实情景 | 0.333333 allocated-core-hours；费率0.05/0.07 → CNY0.016667/0.023333 |
| 实际执行 | Submit2026-10-16 09:56:13（集群UTC+8）；Start/End Unknown，未取得allocation，RUN_ROOT不存在 |
| 三变体及admission | current-cores、unbound、unbound-selected均not reached；physical_model_admission全not reached，不能把PENDING的0:0当成功 |

这是2026-10-16新批单次授权；所有旧grant仍关闭。本次remaining=0表示提交次数已用完，不表示作业终态或已产生完整父费用。尚无实际完成allocation可算最终成本，也没有模型、JAX、参考数组加载、worker、编译、RSS/HWM或科学输出。固定节点是复现原OS112故障的明确要求，不能因排队自行改node或发第二job。

## 排队阻断与可见性

同次`scontrol show node`为CPUAlloc53/CPUTot56，4CPU请求无法装入剩余3CPU；实际JobState=PENDING Reason=Resources。普通与`--all`的定向squeue均只见表头，配置明确`PrivateData=jobs`，故其他占用job ID/EndTime对当前账户不可见，不能追认具体任务释放时间。2027的scheduler StartTime只是pending估算字段，不作ETA。见[最终job](%sjob-scontrol-final.txt)、[节点](%starget-node-final.txt)、[队列](%starget-queue-all-visible.txt)、[可见性配置](%soccupancy-visibility-config.txt)。保留唯一pending作业及原限制；未创建自动任务或唤醒机制。

## 已证事实、假设与缺口

原paid pilot15869035仍为ibc11b02n24/4CPU、FAILED1:0/4秒、pre-JAX拒绝和0worker。真实task mask[24,25,79,80]映射为(0,24)、(0,25)、(0,23)、(0,24)，只有3物理keys；原job/step cgroup masks未保存，不能断言父allocation仅3核。Slurm抽象CPU_IDs47–50不等同Linux CPU编号。

历史scalar15820467/ibc11b09n32当时OS56、CPU0 singleton SMT，scalar确过单核准入；父48CPU mask0–23/28–51不能升级为本次4worker通过。v5在ibc12b03n02确过48核准入，但科学strict FAIL不变。失败节点当时OS112/24与80同核；scheduler三个节点都报56/TPC1不足以区分当前OS拓扑。双PU排序虽算术拟合47–50到79/24/80/25，但没有原全机hwloc/job masks支持，仍是假设。历史选定收据见[historical-comparison.json](../../../outputs/research/global_throughput/cpu-physical-binding-20261015/historical-comparison.json)。

免费15878262/cntest/ibtest01/4CPU、COMPLETED0:0/6秒，v1 pin766423b7的job/step cpusets均0–3；cores/none/selector三变体exit0，四标准库子进程分别在已证明交集中单核绑定。OS28节点未复现OS112失败，cntest physical_model_admission明确not attempted。免费36raw保持；v1默认hwloc受cpuset过滤，其L#不能判原抽象ID。v2仅补`lstopo-no-graphics --whole-system --no-io --of console`及stderr/status、修正三核fixture；核心算法不变，15tests既有通过。v2的全机视图尚因pending未取得。

selector只在明确同job allocation恰含预算数物理keys、且current cgroup交集仍含全部核时，每核选一个logical CPU；宽mask、无job证明、缺第四核或不完整拓扑均拒绝，绝不扩大cgroup/越界绑定。未来若证明allocation/step4核但task cores丢核，才有依据提出安全重绑选项；父只有3核时软件不能创造第四核。本轮没有新证据支持none/hint/TPC生产修复，也未修改系统Slurm。

## 下一可审对象与证据

{nextline}

本次紧凑证据在[目录](%s)：[result-summary.json](%sresult-summary.json)、[唯一submission attempt](%ssubmission-attempt.json)、[结果](%ssubmission-result.json)、[原子registry提交收据](%sregistry-submission-receipt.json)、[状态收据](%sregistry-state-receipt.json)、[完整sacct](%ssacct-all.psv)、[唯一父行](%ssacct-parent.psv)、[raw-source-manifest.json](%sraw-source-manifest.json)。raw只含本次可取得的29份小收据；没有虚构run JSON或占用作业信息。旧52项registry记录原值保持，不复制整表。

本次只有wrapper placement/dry-run及元数据检查，无生产代码修改，无需重跑15/14/81/18项既有回归或参考预检。最终小文件/原始收据与不可变checkout身份见[integrity-verification.json](%sintegrity-verification.json)。v1/v2既有科学边界、CPU4/48吞吐和192GB驻留缺口均未改变。
''' % tuple([REL]*14)
    write('CPU_PHYSICAL_BINDING_DIAGNOSTIC.md',report)
    pilot=f'''# 历史成功节点上的4worker模型pilot：仅供独立审阅

更新：2026-10-16。**准备完成，未批准、未提交模型pilot。** 本对象可独立审阅；n24的诊断job15895364仍PENDING、没有新因果结论，但不要求先跑完该诊断或解决所有集群节点。

## 最小改变与真实证据边界

复用已部署`bae03d9ef78726f00987737cdc58eac705a922ae` / `codex/global-cpu-scalar-pool-v3`和原launcher/resource/admission；生产源码diff为0，无新execution pin、重绑参考或新环境。[差分](%spilot-submission-diff.patch)仅为提交wrapper注释与`--nodelist=ibc11b09n32`。

选择n32的依据是历史job15820467在该节点的真实单核准入、当时OS56/CPU0 singleton SMT，及本次2026-10-16T02:04:07Z scheduler IDLE/CPUAlloc0/load0.01快照。该快照不预约节点，56/TPC1不证明当前OS topology，单核历史也不证明未来4物理核或4worker成功。另一历史48核准入节点ibc12b03n02同次已分配56CPU。固定n32为了绕开已观测异常拓扑的n24并复用已证路径，可能排队；不请求exclusive或额外CPU。新allocation必须由原pre-JAX package/core精确4核门实证，失败仍fatal。见[当前可用性](%shistorical-candidate-nodes-current.txt)及[原pin/小准入记录核验](%spilot-asset-verification.json)。

## 精确审阅对象

| 项目 | 待审值 |
| --- | --- |
| execution pin/ref | `bae03d9ef78726f00987737cdc58eac705a922ae` / `codex/global-cpu-scalar-pool-v3` |
| cwd | `/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/global-throughput-cpu-scalar-pool-v3`，已核clean |
| 资源 | cnall、nodelist ibc11b09n32、1node/1task/4billable CPUs/4workers/0GPU |
| wall | 5400秒（90分钟）；nonexclusive/no-requeue/no mem |
| 限制 | 启动并发1、每worker启动1200秒、命令300秒、RSS abort64GiB、host guard64GiB、RLIMIT_AS unset |
| 最大成本 | 4×1.5=6 allocated-core-hours；未核实0.05/0.07费率→CNY0.30/0.42；完整父allocation只计一次 |
| 提案SHA256 | `3c638d1d37960c640494a43bab46296a007fe70601b10e56f8381def01c852cc` |
| 状态 | 目标Bash语法与真实`--dry-run`参数展开通过；submission0 |

精确未来命令（**未授权执行**）：

```bash
bash /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/PROPOSED_CPU4_N32_PILOT.sh
```

[完整wrapper](%sPROPOSED_CPU4_N32_PILOT.sh)保留全部原环境/参考/限制；[目标实际展开](%spilot-target-dry-run.txt)包含原4core launcher路径。SBATCH_*先清除，输出按新job ID独立；controller及每个spawn worker都在本allocation中，worker独立状态、线程变量1。compile/cache/内存收益未经4worker实测，不能保证192GB装48worker。

## 不变的物理与参考身份

| 身份 | SHA/tree |
| --- | --- |
| jax_orchidee物理tree OID | `75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba`（tree，非新commit） |
| 原认证science SHA | `11b6db89c467c25bee347528838844c5ca7e1c36dd1adb5bbdc082b5513fc2f5` |
| actual science source SHA | `b33450cae9cd8c9b2d5f7c6075fe270f461887edc09c77417c5e820a5c18fab8`，与原准入记录一致，不借当前研究碳修复tree |
| prepared FULL64 | `be83763773c2e515bc15743befa3f26beee885ccbcb14f387e15b13c387a4dc7` |
| GPU参考 | `a3a871e69d8bcb06565f463da43f864938aa5cedeb998cd61c2f1224c14555b6` |
| CPU scalar stage | `1cddeaf80c2fc36f173835a5ff1bd4d8d520b144d4c96289ef6fe86dde898dfa` |
| 原scalar admission | `259936bb09f5d0006895b1f5ae17fa298c0baada07edcb23b2355ed892ef796a`，cpu-internal，scientific_acceptance=false |

精确路径和身份见[pilot-review.json](%spilot-review.json)，沿用原canonical prepared、GPU及15820467/scalar路径；本次只核路径存在和小准入记录SHA，不打开科学数组或重算bulk hashes。既有参考加载15866448、startup15866807及81/18/14项回归复用。

64真点，各自连续Days2–8后把末态传入Days9–15，共896 point-days；每日48半小时步、日STOMATE顺序、两块760 native leaves/masks/dtypes、离散精确、`atol=1e-8/rtol=1e-10`保持。CPU内部strict/reset和结构/dtype/非有限/隔离硬门不放松；原GPU有限超差探索政策和scientific false保持。保留FULL64完整输出、first与5次warm、逐worker编译/cache真实事件/RSS/HWM/CPU与完整父费用；不把旧scalar速度乘4/48或GPU重复样本当独立member验收。

本对象没有模型结果、当前4核证明或吞吐结论；批准此对象需另有明确资源/时间/成本授权，不能使用已消费的诊断grant或任何旧pilot余额。
''' % tuple([REL]*6)
    write('CPU4_N32_PILOT_REVIEW.md',pilot)
    readme=(DOC/'README.md').read_text(encoding='utf-8').replace('更新：2026-10-15。','更新：2026-10-16。',1)
    readme=replace_para(readme,'最新先读',f'最新先读[物理核绑定诊断](CPU_PHYSICAL_BINDING_DIAGNOSTIC.md)：{lead}\n\n{nextline}')
    readme=readme.replace('下一对象是报告内精确v2待审cnall提案','本次v2 cnall诊断仍pending，另备n32 placement-only待审pilot')
    readme=readme.replace('免费15878262及36份raw验证受限四核选择；v2 whole-system视图仅待审，OS112根因/生产修复未证明，paid0。','免费15878262验证机制；新唯一15895364仍PENDING/Resources、无cnall masks，paid submission1/remaining0。n32模型pilot仅待审。')
    readme=readme.replace('cnall诊断提案尚未批准，不重提模型或扩48。','新cnall诊断已唯一提交且仍pending；保留原限制，不重提或扩48。n32模型pilot未批准/提交。')
    write('README.md',readme)
    server=(DOC/'SERVER_BENCHMARK.md').read_text(encoding='utf-8')
    server=replace_para(server,'更新：',f'更新：2026-10-16。先读[物理核绑定诊断](CPU_PHYSICAL_BINDING_DIAGNOSTIC.md)：{lead}\n\n{nextline}')
    write('SERVER_BENCHMARK.md',server)
    supervisor=(DOC/'SUPERVISOR_HANDOFF.md').read_text(encoding='utf-8').replace('更新：2026-10-15。','更新：2026-10-16。',1)
    supervisor=replace_para(supervisor,'先读',f'先读[物理核绑定诊断](CPU_PHYSICAL_BINDING_DIAGNOSTIC.md)及[4worker审阅对象](CPU4_N32_PILOT_REVIEW.md)：{lead} 原v3 pilot15869035/4CPU/4秒pre-JAX失败、0worker及所有旧额度关闭均保留。')
    supervisor=replace_para(supervisor,'免费执行pin','免费执行pin766423b7的15878262及36raw保持，cntest只证机制；v2 e5d4d858新增whole-system可选视图、fixture修正，15tests沿用通过，生产科学/核门不改。v2 job15895364已唯一提交、尚无allocation，不能给出新的allocation/step/task根因或none生产修复。')
    supervisor=replace_para(supervisor,'下一决策是',nextline+' 精确提案SHA3c638d1d37960c640494a43bab46296a007fe70601b10e56f8381def01c852cc；目标dry-run通过，submission0。原n24诊断若随后执行，再据真实JSON physical_model_admission.status/keys修正结论；batch/CLI0不等于准入PASS。')
    supervisor=supervisor.replace('本次执行pin为','旧v3 pilot执行pin为',1).replace('必须依当前待审对象补齐证据。','新诊断pending仍未补齐这些证据；不将完成所有集群节点作为主线前置。')
    supervisor=supervisor.replace('本轮免费诊断已完成；下一cnall无模型提案须具体审批。','免费机制诊断已完成；新cnall唯一诊断已提交且pending/remaining0；n32模型pilot仍须独立明确批准。')
    write('SUPERVISOR_HANDOFF.md',supervisor)
    prompt=(DOC/'NEW_PROJECT_PROMPT.md').read_text(encoding='utf-8').replace('{CPU_PHYSICAL_BINDING_DIAGNOSTIC,README,SERVER_BENCHMARK,SUPERVISOR_HANDOFF}','{CPU_PHYSICAL_BINDING_DIAGNOSTIC,CPU4_N32_PILOT_REVIEW,README,SERVER_BENCHMARK,SUPERVISOR_HANDOFF}')
    prompt=replace_para(prompt,'最新已完成',f'最新：{lead} 既有免费15878262/v1只证OS28节点机制，不证明OS112修复；v2有whole-system只读采集但尚未获allocation，原15tests通过、生产核门/科学不改。')
    prompt=replace_para(prompt,'当前待审对象',nextline+' 精确未来命令bash /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/PROPOSED_CPU4_N32_PILOT.sh；SHA3c638d1d37960c640494a43bab46296a007fe70601b10e56f8381def01c852cc。诊断与模型pilot授权分开，不重提已消费的诊断grant。')
    prompt=prompt.replace('当前只接班和审查具体下一对象，任何后续执行按明确授权。','保留唯一pending15895364和原限制；n32 proposal可独立审阅。任何新提交或live限制变更均不由本开场授权，不建自动任务。')
    write('NEW_PROJECT_PROMPT.md',prompt)
    print(json.dumps({'docs_updated':6,'snapshot_utc':stamp,'state':summary['state']}))

if __name__=='__main__': main()
