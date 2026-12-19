# Rooted spatial coverage and long trajectory training control

`rooted_span.py` continues the first-round frozen `roots_joint`
checkpoint at step 730 with its original normalizer. It uses the full
original training roster, including the original 29 admitted sites
and the three unadmitted roster entries as recorded by `shared_data`.
The three existing long-label sites are `021.0-111.0`, `189.0-093.0`
and `313.0-079.0`. Their 24-year labels and physical input receipts must
pass the existing `long_fit.admitted` checks. The long-label inputs
include the original failed long-physical case in their admission
manifest. No new site enters this cohort.

## Matched sample schedule

The original sites retain their roster order. Three additional slots
refer to the three fixed long training sites. The existing
`shared_data.schedule` generator uses integer slot IDs, with fixed
seed 17 and independently shuffled five-arm order for every slot in
each epoch. It visits each of 32 slots once in each of five sweeps.
The extra slots map back to their original site IDs. The result is
160 single-trajectory updates per epoch, comprising each of the 26
ordinary stations once per arm and each of the three long stations
twice per arm. There are four epochs and exactly 640 optimizer updates.
The schedule is determined only by the original training roster and
the predefined long-site list. The identical `(epoch, site, arm)`
sequence is used for all three modes and its SHA is in the training
contract.

| Mode | Ordinary 26 sites | Three repeated long sites | Gradient |
| --- | --- | --- | --- |
| `span6` | 6 years | Both repetitions 6 years | Original rooted objective |
| `cut24` | 6 years | Both repetitions 24 years | Stop at each six-year carry |
| `span24` | 6 years | Both repetitions 24 years | Continuous |

Every six-year trajectory uses its original short `shared_data.Training`
case, target sample and `rooted_fit.coupled` function, including both
long-site repetitions in `span6`. The 24-year trajectories use
`long_fit.case_input` and `long_fit.example` with the existing long
case/label receipts. Each arm starts from its own verified physical
1962 year-end state. This preserves the normal site-specific numerical
initial columns and uses the same frozen network initialization and
normalizer for the three modes. The number of optimizer steps and
trajectory ordering match, while the two long-window modes deliberately
include more source years per repeated long-site update.

## Source objective and reference gradient control

The original optimization target for the rooted model is kept:

```text
mean(daily_joint.carbon_terms(obs, target.obs))
    + emphasis * mean(rooted_boundary.losses(prediction, target.end,
                                                norm, target.moisture, target.roots))
```

The same five carbon loss terms, ten rooted auxiliary terms, and eight
original summary values are recorded. The long objective concatenates
all block predictions before evaluating these terms, preserving each
term's whole-window normalization and annual endpoint selection. It
does not separately average losses from six-year segments.

The rooted model's own `begin`, encoder and
`rooted_model.scan(trace=True, remat=True)` remain the prediction and
primary differentiation calls. An outer checkpointed `jax.lax.scan`
passes the complete state between 2190-day blocks. The `cut24` case
applies `jax.lax.stop_gradient` to the inter-block carry, leaving its
forward value, clock, roots, plant state, source annual flags, neural
memory, supply and humidity inputs identical. It retains the derivatives
of all within-block outputs and target loss terms. `span24` carries
all differentiable leaves without the stop. There is no new canopy
transition, rooting equation or change to the original checked gates.

For the external gradient controls the exposed functions are:

```python
rooted_span.start(folder, roster, config)
# -> p, norm, original frozen weight receipt

rooted_span.objective(p, norm, site, state, params, days, target,
                      emphasis=1.0, cut=False, block=2190)
# -> loss, (15 individual terms, 8 trajectory summaries)

rooted_span.trajectory(p, norm, site, state, params, days,
                       cut=False, block=2190)
# -> final rooted state, (obs, carbon balance, rooted prediction)
```

Use the same numeric input and the existing `compile_checked` with
`jax.value_and_grad(..., has_aux=True)` to compare the six-year
checkpointed objective to `rooted_fit.coupled`. With a full 24-year
case, compare `cut=False` and `cut=True` at the same starting weights
and target. `block` is exposed for a matched control; all actual long
training tasks use the fixed six-year block.

## Training and checkpoint protocol

Use the research checkout and the existing ORCJAX single-thread CPU
x64 settings. The shared training CLI is retained, for example:

```text
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.rooted_span \
  --root <project-root> --cache <cache> --panel <original-panel> \
  --physical <long-physical> --labels <long-labels> --fit <cohort/roots_joint> \
  --mode span6 --years 6 --epochs 4 --seed 17 --batch 1 --rate 0.00025 \
  --emphasis 1 --cpu <logical-core> --output <new-fit>
```

Run the other two modes with `--mode cut24` and `--mode span24`, using
the same remaining scientific settings. The `--years 6` setting
preserves the ordinary `shared_data.Training` dataset. The actual long
task lengths are set by the mode, and `experiment.site_days` and each
individual training example explicitly record their respective days.
The fit input must be the original completed frozen step 730, with the
original report SHA
`0d4f44ea1234b987fa7c81375439ca8caacbe2852e70eb32c3a51cadebff6704`
and weight SHA
`bccb2231553c8e94b8c54528edd457fe3cc09543677ba8c2cc06262683978065`.
The actual optimizer is the unchanged `shared_fit.optimizer`, with
its original clipping and Adam update structure. The same optimizer
persists across short and long examples. The complete p/norm and
optimizer state are checkpointed using the original weight and numeric
tree save/restore functions. The two trajectory shapes are compiled
and cached independently; identical future examples of either length
reuse their checked executable with dynamic input values. All original
rooted source gates and finite loss/gradient checks remain active.

The `run.json` and `complete.json` contracts are compatible with
`rooted_boundary.load_fit`, `shared_assess.provenance`, `rooted_assess`
and the training-assessment identity used by `long_shared`. The output
retains the original full roster, source hashes, long admission
receipt, selected mode, starting fit and schedule digest. It saves the
initial checkpoint and the original scheduled steps (including epoch
ends), trajectory and update diagnostics, separate compilation
builds, and all checkpoint digests. A failed step records its stage,
site/arm, exception and last successfully published checkpoint. A
successful completion requires rechecking all source hashes, the
original training roster and long-label admission, and the original
starting checkpoint before writing the completion marker.

Use `--resume <interrupted-fit>` with a fresh `--output` and the same
mode, original `--fit`, optimizer settings and source paths to continue
from the last verified checkpoint. The original shared resume contract
restores both optimizer and trained weights and verifies the fixed
normalizer against the original start. It resumes at the exact next
step of the same schedule.

## Portable validation

Four synthetic tests passed under ORCJAX CPU 12, x64, one PJRT and
BLAS thread. They cover per-epoch counts and deterministic task order;
use of the original six-year samples and only the three predefined long
sites; exact target-term preservation across a rooted synthetic checked
trajectory, including matching continuous/direct gradients and changed
cut-carry gradients; and a synthetic two-shape optimizer run with an
interrupted checkpoint, resume, and exact uninterrupted final weights.
The resumed output is restored through the actual `rooted_boundary`
loader and `rooted_assess.Rooted` constructor. The tests used 17.48 CPU
seconds with a peak working set of 459.42 MiB. Ruff passed. No real
training samples, empirical gradients, validation or test results were
read or executed in these portable tests.

## 数值控制和实际训练约定

使用 [rooted_span_check.py](rooted_span_check.py)，只取原训练站 021.0-111.0 的 base。检查点变换的六年结果与原 `rooted_fit.coupled` 对齐，损失相差 2.22e−16，统计量最大差 1.36e−12，34,512 个网络权重的一阶导数最大差 1.78e−15。连续 24 年与每六年截断一次的损失均为 0.751874588，分量和诊断逐项相同。网络梯度范数分别为 9.9044 和 4.6324，差向量长度为连续梯度长度的 53.57%，方向余弦为 0.99605。截断对这条轨迹主要影响梯度大小。这个例子不能推出经归一化和 Adam 更新后的长期效果。

四项控制使用逻辑核 0，合计 97.25 核秒，峰值 1427.90 MiB。实际记录 `shared_20261219/rooted_control/run.json` 的 SHA-256 为 `41f35b58981edae854dda9b27a8dd70ffd7fe835302274ab110de3931e7d6ca3`。该目录有四个可复核梯度文件。使用上面的相同路径参数，把模块换成 `rooted_span_check`，省略 `--mode`，另指定空输出路径即可复算。

三版均固定 4 轮、640 步、学习率 0.0001、emphasis 1、种子 17，保存间隔 40 步，case-cache 5。对比第 640 步结果，未选择中间表现最好的权重。六年对照经历 3840 个站臂年，另两版各 6000 个站臂年，训练样本顺序及更新次数相同，日数与费用不同。此对照只用原训练组评价六年原五臂、三个可用长站的前后 24 年和最后六年，分别看首次训练和续训整体成本，另列未延长窗口的 26 个站。后 24 年曾用于早先方法诊断。此轮不参与两轮已冻结的空间反演比较。
