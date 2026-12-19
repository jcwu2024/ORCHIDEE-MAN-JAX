# Active CPU training profile

## Result

For the single-core training processes, set the process-local environment
variable `PJRT_NPROC=1` **before creating the JAX CPU client**. The tested
ORCJAX environment has JAX and jaxlib 0.10.1, jaxlib release Git hash
`619764c15117fbefc4ba13ab941871cb514c23f6`, x64 CPU execution on Windows.
Its installed `jax_common.dll` contains the string `PJRT_NPROC`. The
DLL SHA256 recorded in the independent readback is
`fbd913889841d7ceaa694f158a6aa9c3ef24746da0f657b0b8ec43ae9239cb78`.
documented upstream PJRT implementation reads `PJRT_NPROC` or `NPROC` and
otherwise returns the host's MaxParallelism. The process is still pinned
before importing JAX, and its original model/training code is retained.
[OpenXLA PJRT source](https://github.com/openxla/xla/blob/bd7fba4a98563f1fd700f1ea83d196646e82b9c0/xla/pjrt/utils.cc#L870-L879)

The measured default CPU client used many runnable runtime threads despite
process affinity admitting only logical CPU 14. Toggling Eigen
multi-threading and Python asynchronous dispatch did not eliminate this.
The one-worker configuration dramatically reduces process CPU time as
well as wall time. It removes the six observed nonempty CPU backend
partition annotations in the trained 91-day HLO and reduces the number of
threads with nonzero accounted CPU time during the timed group from 26–27
to 3 (one main computational worker, two with much smaller CPU use). Thread
descriptions were empty on this Windows build. The profile verifies
aggregate thread-pool overhead. Individual thunk attribution remains
outside this thread-accounting granularity. The backend configuration defines
outer dimension partitions as parallel CPU tasks.
[OpenXLA backend_config.proto](https://github.com/openxla/xla/blob/bd7fba4a98563f1fd700f1ea83d196646e82b9c0/xla/service/cpu/backend_config.proto#L56-L58)

## Timing under load

All runs were isolated processes on affinity 14, with the same archived
109/359 source windows (84 + 7 days), group C recurrent links, feedback
architecture, original `horizon_water.optimizer` and paper ledger. Compile
time is reported separately in every raw manifest. Each timing includes a
synchronized actual optimizer update. Raw objective, trace and gradient
are evaluated separately for numerical comparisons. Per-core utilization
is Windows CPU occupancy averaged across the timed group, and includes
the concurrent workload. It does not identify every workload's CPU use.

| Probe | Median wall s | Median process CPU s | Threads with nonzero CPU | Avg host CPU occupancy % | Peak MiB |
|---|---:|---:|---:|---:|---:|
| Fresh seed17, Eigen off | 1.627 | 1.266 | 25 | 94.6 | 745.6 |
| Fresh seed17, Eigen off + inline dispatch | 1.706 | 1.313 | 26 | 96.0 | 741.0 |
| Fresh seed17, attempted legacy thunk option | 1.201 | 1.000 | 22 | 95.1 | 763.9 |
| Fresh seed17, Eigen off + concurrency scheduler off | 4.144 | 3.359 | 25 | 94.4 | 739.6 |
| Fresh seed17, Eigen off + PJRT_NPROC=1 | 0.324 | 0.242 | 3 | 96.0 | 734.7 |
| Matched checkpoint, default | 1.312 | 1.070 | 26 | 97.9 | 740.2 |
| Matched checkpoint, PJRT_NPROC=1 alone | 0.131 | 0.133 | 3 | 50.1 | 731.5 |
| Matched checkpoint, default cache repeat | 1.298 | 1.289 | 27 | 46.8 | 717.5 |
| Matched checkpoint, small-while threshold | 0.173 | 0.164 | 27 | 50.9 | 724.5 |

The affinity-admitted CPU 14 was 100% busy for every timed group.
The original current WSL workload was still active in both fresh-weight
Eigen-off trials. With similar overall occupancy of 94.6% and 96.0%,
the one-worker variant reduced median wall time by 5.02× and process CPU
time by 5.23×. The matched-checkpoint load decreased during the first
one-worker run, so the default chain was repeated at similar lower
occupancy without changing its numerical inputs. Even then the
one-worker matched chain was 9.90× faster in wall time and 9.71× faster
in process CPU. The fresh-weight pair quantifies the concurrent heavy-load
behavior. The matched chain quantifies the separate adjacent lower-load
comparison. All experiments stayed below 1 GiB peak working set. All
settings were process-local to the probe.

The legacy runtime flag is no longer supported in this jaxlib, as
confirmed by a minimal fresh-process diagnostic that emitted XLA's
deprecation warning when parsed before the positional intra-op token.
The attempt retained the same HLO and numerical result. Its timing is
within the variable default-thread-pool range. Inline dispatch and
concurrency-scheduler variants were bitwise identical to the fresh
default optimizer and objective/gradient results. Their median CPU time
was longer than the original fresh baseline.

## Numerical comparison

The fresh-weight pair repeatedly used the exact same initial network and
Adam state. Both recorded identical input-tree SHA256
`f35f3483f4183bcd4e8621b142d0fdb3ff7e52c28973125d47b7b66e5472c9b6`.
PJRT_NPROC=1 changed the optimizer leaves at the level of roundoff
(maximum absolute difference 1.249e-16) and the raw objective, trace and
gradient leaves by at most 3.123e-17.

The matched checkpoint was
`horizon_20261219/matched/feedback/feedback_17_start.npz` with
SHA256 `b644b3fad3aebc0d4b964fd4d228549147042d9ac4a4b15467d84402cdd12b23`.
It was restored with exactly matched network normalization and optimizers
initialized on the same checkpoint. The 12 actual sequential group C
updates used identical input-tree SHA256
`db8154abefd75366d9493d5dc5d51c9f5cafbd9bb2ff74317bddeea6a9803577`.
Comparing PJRT_NPROC=1 alone with the default chain:

- Initial objective and full recurrent trace were bitwise identical.
  The raw gradient absolute gap was below 3.91e-18.
- Final optimizer leaves (parameters, Adam state and checks) absolute gap
  at most 8.21e-10, or 6.85e-11 relative to the peak of those leaves.
  Separately the final parameter leaves differed by less than 1.154e-10
  and the Adam state by less than 5.803e-10. Discrete leaves all matched.
- Maximum loss difference over the 12 advances was approximately
  5.49e-12. Maximum gradient-norm difference was 2.01e-8.
  All feasibility counts were zero. Both maximum per-step water balance
  discrepancies were about 2.75e-9 mm.
- Default original and default cache repeat matched every optimizer,
  objective/gradient and trajectory-stat leaf bitwise.
  The default probe's twelve step statistics also matched the original
  archived `feedback_17_C_trace.npy` exactly. These separated checks and
  input comparisons are in `readback.json`.

## What happened over all 360 updates

The default matched C run on CPU 4 and the single-worker follow-up on
CPU 12 started with the same seed-17 daily checkpoint and used the
same 91-day samples, full gradient horizon, learning rate and Adam
initialization. The follow-up took 120.0 process CPU seconds in total.
Its median hot update cost 0.203 CPU seconds and 0.303 wall seconds.
These runs did not share a CPU or host load. The 12-step same-core pairs
above are the evidence for a scheduling speed change.

The training paths **did diverge**. Pre-update loss differences first
exceeded 10⁻¹⁰ at update 16, 10⁻⁶ at 46, and 0.001 at 60. At update 360,
the two losses were 0.025678 and 0.031036. The maximum absolute parameter
difference after that step was 0.06716. Both paths satisfied the water
budget and feasibility checks. The reason to fix the runtime configuration
for a complete experiment is scientific as well as computational.

[profile_transfer.py](profile_transfer.py) evaluates both terminal weight
sets with the **same** single-worker executable under prescribed exchange.
The 109 full trajectory is continuous, with no reset at rewetting.
Root mismatch counts days with a different end-of-day set of positive
root weights. Light mismatch counts half-hours with sunlight and the wrong
supply gate. Storage errors are reported separately in the raw evidence.

| Weights trained with | Site and period | Moisture RMSE m³/m³ | Root mismatch days | Light mismatch steps |
|---|---|---:|---:|---:|
| Default | 109, days 1–101 | 0.01439 | 14 | 1115 |
| One worker | 109, days 1–101 | 0.01520 | 101 | 957 |
| Default | 109, days 85–101 | 0.03360 | 0 | 98 |
| One worker | 109, days 85–101 | 0.03566 | 17 | 89 |
| Default | 359, days 1–7 | 0.04604 | 7 | 0 |
| One worker | 359, days 1–7 | 0.04617 | 7 | 0 |

The 109 metrics move in different directions. They do not establish
a generally superior schedule or a carbon prediction result. Keep the
original matched A/B/C trials intact. For new single-core trials, use
the one-worker setting in every arm from the start and record it.

## Scope and related upstream evidence

The persistent recurrent scans in `horizon_water.objective` call
`water_decoder.rollout` on actual training data. This is an exact
differentiated optimizer path, including the signed conservative
water ledger, all supervised terms, selected recurrent links and
Adam clipping. The optimized program includes eight while loops,
24 dots and 1,032 fusions. Upstream has reported CPU thunk runtime
slowdowns for derivatives through scans with many scalar carry leaves,
including repeated multi-thread DAG dispatch for small while-loop
bodies. Its published fixes changed the small-while byte threshold
and made small bodies execute sequentially. These mechanisms motivate
the scheduling checks. The worker-accounting results are specific to the
installed build and this program.
[JAX issue 40150](https://github.com/jax-ml/jax/issues/40150) ·
[XLA threshold fix](https://github.com/openxla/xla/commit/106395652488e65783040e49592e35f942cc82d4) ·
[XLA sequential while fix](https://github.com/openxla/xla/commit/8ba88c0c8285d0a7b9f8c0fb55365ff6802471a9)

The local build rejected a direct setting of
`xla_cpu_small_while_loop_byte_threshold` as an unknown XLA flag. The
actual CPU option is read through the backend extra-options map. With
`XLA_FLAGS=--xla_backend_extra_options=xla_cpu_small_while_loop_byte_threshold=1000000000`
and the default PJRT worker count, the matched chain completed all 12
updates. Median process CPU time fell to 0.164 s from 1.289 s in the adjacent
default run. The 27 active threads persisted, so the large reduction in
their total CPU time supports the small-while scheduling explanation.
Its initial objective/gradient and trace absolute gap was 2.39e-12, the
maximum final optimizer leaf gap was 7.60e-6 and the worst trajectory
statistic differed by 2.47e-4, all larger than for PJRT_NPROC=1 alone.
The one-worker setting gave lower execution time and closer numerical
agreement, so it is the preferred configuration for this task.
[OpenXLA CPU options source](https://github.com/openxla/xla/blob/bd7fba4a98563f1fd700f1ea83d196646e82b9c0/xla/service/cpu/cpu_options.cc#L101-L113)

## Reproduction

Evidence remains in the local main-tree artifact folder
`outputs/research/monthly_coarse_graining/active_profile_20261219/`.
Every successful arm records `run.json` (timings, CPU allocation,
thread deltas, compiled HLO structure, input/weight identity, flags,
source hashes and numerical checks) and `result.npz` (actual optimizer
output leaves and separate raw objective/gradient trace). The profiling
script does not require a new environment or package. It checks the
deployed ORCJAX process and full scientific input identity.

For a fresh checkpoint comparison (new output/cache paths):

```powershell
$base = 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining'
$out = "$base/active-profile-$(Get-Date -Format yyyyMMdd-HHmmss)"
$cache = Join-Path $env:TEMP "active-profile-$([guid]::newguid())"
$m = 'research.monthly_coarse_graining.active_profile'
conda run -n ORCJAX --no-capture-output python -B -m $m --source "$base/stages_20261218" --output "$out/default" --cache "$cache/default" --cpu 14 --repeats 12 --xla-flags=
conda run -n ORCJAX --no-capture-output python -B -m $m --source "$base/stages_20261218" --output "$out/pjrt-one" --cache "$cache/pjrt-one" --cpu 14 --repeats 12 --xla-flags= --pjrt-nproc 1 --reference "$out/default/result.npz"
```

To restore a checkpoint and advance the actual sequential optimizer state,
pass `--weights path --weights-sha sha256 --chain`.
`--memory-cap-mib 1024` checks the desired smaller resident cap. Use
the same update count in both arms. For normal single-core training,
set the environment variable in the task's isolated process/shell
before starting the existing `fit_horizon` module. The run manifest
should record the environment setting.

Three lightweight tests check the thread-delta accounting, exact
shape/dtype numerical comparison, and extraction of HLO parallel
partition annotations. The final profile comparator also checks
the reference result hash and input-tree identity before compilation.

The first profiles used earlier versions of the diagnostic wrapper.
Each local run.json records its actual source hashes. The final script
supports a user-selected logical CPU for the full-trajectory repeat.
For that repeat, use the matched seed-17 starting checkpoint above with
`--cpu 12 --repeats 360 --chain --xla-flags= --pjrt-nproc 1 --memory-cap-mib 1024`.
Then run the following in a new destination.

```powershell
$profile = "$base/active_profile_20261219"
conda run -n ORCJAX python -B -m research.monthly_coarse_graining.profile_transfer --source "$base/stages_20261218" --fit "$base/horizon_20261219/matched/feedback" --profile "$profile/matched-full-long" --output "$profile/transfer-repeat" --cpu 12
```

The source fit was still writing later seeds at the time of this check.
The starting checkpoint and final seed-17 weight and trace digests
identify the comparison. The full fit receipt itself changes as later
seeds finish. SHA-256 values for `matched-full-long/run.json` and
`transfer/run.json` are respectively
`421a238fefdb3855172de0a627643af722fc9ab7026d756b61878413293be461`
and `0a22f82c56ec0cee03312910ae21e0fabe27efa3e325d716ff98a0d149693676`.
The default terminal checkpoint SHA-256 is
`5ba4f6f248710fcf6f1d30da1121194409f3860a5e8bd62ca27b7c0846bcef42`.
The corresponding original trace SHA-256 is
`4f33416fb3287abae137f0429c28cd3be028edcb7c38beebcd8ec65673dfb853`.
