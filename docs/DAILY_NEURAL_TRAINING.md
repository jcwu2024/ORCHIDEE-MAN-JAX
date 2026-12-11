# Daily neural training decisions and runtime checks

Use this page for the historical user decisions that apply to daily neural
research and training. The restored daily worktree supplies the current named
contract, evidence and task-specific scope. [Research workflow](RESEARCH_WORKFLOW.md)

## Reproducible Final Neural Training

This section and Training Runtime Checks apply to the relevant daily neural
research and training tasks. Use the physical-model validation and deployment
rules for work on `main` and the global physical-model throughput line.

- User clarification (2026-09-11, takes precedence for the next formal route):
  the paper needs an independently specified, executable training method,
  not replay of the incidental exploratory checkpoint chain. Default to fresh
  initialization of the consolidated final neural architecture, without
  inheriting exploratory weights. Existing checkpoints remain diagnostic and
  resource-probing assets; do not make their continuation the default main task.
- Plan full-network joint optimization. The historical 15,960,211-parameter
  scope was a first-stage diagnostic choice, not a permanent training limit.
  "Pretrained" describes provenance, not demonstrated accuracy or a reason to
  freeze DOC, respiration or shared modules indefinitely. Any staged freezing
  needs a stated purpose and an explicit unfreezing/transition rule.
- Scientifically motivated stages are allowed when specified before execution
  and reproducible from the same declared initialization. Do not package the
  abandoned exploratory sequence as the formal pretraining recipe.
- Fresh-initialization admission requires valid forward values, physical
  constraints and meaningful verified gradients, followed by demonstrated
  learning. It does not require untrained weights to match an exploratory
  checkpoint's accuracy. Preserve numerical/physical gates; distinguish them
  from trained-model scientific accuracy gates.
- User decision (2026-09-09): distinguish exploratory checkpoint continuation
  from the final scientific training method. Exploration may reuse trained
  weights; checkpoint replay alone does not establish training reproducibility.
- Before claiming a final model, consolidate the effective method into an
  explicit executable protocol: architecture, data splits/sampling, seeds and
  initialization, losses/update rules, trainable/frozen modules per stage,
  stage transitions, stopping and checkpoint-selection rules.
- Multi-stage training is allowed. Document every inherited weight source and
  how its pretraining is reproduced; frozen does not mean randomly initialized
  or unnecessary. Do not omit consequential stages from the reported method.
- Execute the consolidated training protocol end to end and validate the
  resulting model before claiming final-method acceptance. This may include
  reproducible pretraining stages; it does not require restarting every
  exploratory run or replaying discarded experiments.
- Report exploration honestly. Do not retrospectively present ad hoc choices
  as a preregistered algorithm, or treat a successful exploratory checkpoint
  as sufficient evidence for the final reproducible training recipe.

## Training Runtime Checks

- User clarification (2026-09-26): do not start training at the current slow
  throughput. Continue speed optimization first. The next bounded free-node
  neural mixed-precision component diagnostic is exploratory, not automatic
  production adoption or approval for paid jobs.

- User priority (2026-09-25): target an order-of-magnitude improvement in
  effective training throughput; also reduce compilation and startup costs.
  Treat 10x as a research target, not a promised or achieved result. Measure
  complete updates with unchanged data counts, daily/recurrent loss mix,
  parameter/state gradients and physical checks; report GPU count/card-hours.
  Larger daily batches with unchanged recurrent counts change the sampling
  mix and cannot alone certify same-workload throughput improvement. Startup
  savings, isolated helper wins and extra GPUs are separate evidence. Prioritize
  structural compute/execution costs over another sequence of marginal probes.
  Architecture/capacity or training-method changes still require discussion;
  this speed goal does not authorize removing scientifically active outputs,
  shortening recurrent gradients, relaxing correctness or new paid jobs.
  User clarification (2026-09-25): steady-state training throughput is the
  primary outcome, but startup/compilation can be the immediate bottleneck
  to testing improvements. Prioritize startup/compile work when it materially
  shortens repeated experiment turnaround. Reuse prepared inputs, completed
  references and unchanged executables; screen representative components
  before full integration. Track time-to-valid-measurement separately from
  full-update throughput. Once bounded comparisons run reliably, return to
  training execution rather than polishing one-time startup indefinitely.

- User clarification (2026-09-21): an `auxiliary_supervision` label does not
  demonstrate low long-term scientific importance or justify lower-capacity
  output heads. Separate current direct consumers, shared-training effects,
  and demonstrated long-horizon sensitivity. Do not revert those outputs to
  lightweight heads merely to fit GPU memory. First evaluate function-preserving
  execution changes: reuse identical projections, omit only coordinates proven
  permanently masked by the declared static layout (restore full output shape),
  and use native JAX checkpoint/recompute. Preserve all potentially active
  coordinates, physical/source masks and parameter/state gradients. Any later
  capacity reduction needs explicit scientific evidence and an architecture
  decision; memory admission alone is not that evidence.

- User decision (2026-09-13): native JAX checkpointed AD has bounded trained
  T7/T30 directional evidence and is the preferred next multi-day training
  route. Gradient infrastructure is no longer the primary research workstream;
  prioritize GPP recurrent-state feedback and canopy-carbon prediction and
  supervision. Do not make closure of every historical custom streamed-reverse
  discrepancy a prerequisite for this scientific progress.
- When an actual revised training loss is ready, verify its native AD and a
  bounded number of complete optimizer updates, checking science outcomes,
  memory and runtime before scale-up. Existing diagnostic-scalar passes do not
  automatically certify a changed loss. Reuse completed evidence; rerun relevant
  gradient checks for consequential state/loss/AD-boundary changes, not ordinary
  logging edits or every new data sample. Do not pursue bitwise equality as an
  independent goal or loosen tolerances merely to get a pass.
- User authorizes assistance from explicitly selected Sol, Terra or Luna models
  with task-appropriate reasoning effort. Delegate bounded independent tasks
  when useful; the main agent integrates and verifies their evidence.

- Local ORCJAX tests do not substitute for the deployed JAX/CUDA runtime.
  Before an expensive new gradient graph or changed state/cotangent/JIT
  boundary, run `scripts/hpc/check_daily_training_runtime.py` once on the
  actual execution environment. This small check reads no Teacher data and
  does not imply real-model or scientific acceptance.
- Keep the public rollout loss/adjoint and science extractors as shared
  components. Do not rebuild observation cotangents independently in runners.
- Preserve completed expensive reference gradients before another compilation;
  separate runtime exceptions, resource limits, numerical discrepancies and
  scientific accuracy failures in reports. Diagnose a discrepancy with
  independent evidence before changing the algorithm or tolerance.
- Reuse unchanged graph/preflight evidence for documentation or logging-only
  edits. Do not add bulk hashes or repeated long checks for such edits.
- Resolve the launcher entry itself from the declared code checkout. For new
  argument branches, exercise actual argument expansion with `--dry-run` on
  the target shell; `bash -n` alone does not check runtime expansion behavior.
- These checks do not add an approval requirement for already authorized free
  work. Keep running paid checkouts immutable and retain existing paid approval
  rules.
