# Server runtime deployment entry

This directory registers the server-local runtime and independent Git branch mirror.
`registry.json` binds exact checkout SHAs, source overlay recovery, existing archives,
scientific inputs/results, environments, process evidence and shared Git dependencies.
The workstation repository and its reviewed branches are the development authority.

## Branches and immutable execution

- `main`: local project root and shared maintenance policy.
- `research/daily-coarse-graining`: local daily worktree; existing server execution
  uses `runtime/checkouts/shared-split-width-v1` at
  `c599236bcf57b745e9bafed678298010f4c3b58f` with registered transfer overlays.
- `research/global-throughput`: local global worktree; retained B1024 execution
  checkout `runtime/worktrees/global-throughput-gpu-fixed1024-v1` is at
  `bd9e4c04af68d77e79b984bfc8aa064977f893d3`.

`repository.git` is a self-contained bare branch mirror, with no new working tree
or alternate-object dependency. `registry.json` records expected/observed imported
branch SHAs after bundle verification. The existing root at `688e14c` and all
historical execution trees are preserved; a mirrored ref does not update them.
Use a declared commit and immutable checkout for future approved execution.
The approved CPU48/FULL64/B64 execution checkout is registered as
`runtime/worktrees/global-throughput-cpu48-b64-v1` at
`4f6b2fc906c453b9030acff489637a8f83605dca`; it shares the bare mirror object
store, which must remain available while this checkout is retained.
Never overwrite an in-use or dirty checkout to make it match a branch tip.

For future bundle updates (from this directory, Git 1.8.3.1 compatible):

```bash
git --git-dir=repository.git bundle verify /absolute/runtime/transfer/BUNDLE
git --git-dir=repository.git fetch /absolute/runtime/transfer/BUNDLE refs/heads/BRANCH:refs/heads/BRANCH
git --git-dir=repository.git rev-parse refs/heads/BRANCH
```

First declare expected SHAs, compare the advertised bundle refs, import without
force or implicit merges, compare observed refs and update the registry. Preserve
the transferred bundle and its checksum receipt. Reuse unchanged executable trees;
do not create one working tree per incoming bundle. Git object maintenance is not
part of ordinary deployment. No jobs or automations are created by mirroring.

## Assets and evidence

All paths below are relative to the canonical project root:

| Asset | Canonical location |
| --- | --- |
| Forcing and static scientific inputs | `runtime/data/` |
| 669-point reference assets | `runtime/assets/teacher_669_a403cd3/landpoints/` |
| Global prepared input | `runtime/outputs/research/global_throughput/round4-inputs-remote-canonical/prepared_inputs_remote_64.pkl` |
| Daily prepared data and Teacher | `runtime/outputs/training/target-oriented-prepared-1000-a243029/`, `runtime/outputs/training/pft14-daily-teacher-v6/` |
| Daily arrays, full gradients, HLO and compiled binaries | `runtime/outputs/diagnostics/shared-latent-reader-20261004/` |
| Global completed evidence | `runtime/outputs/research/global_throughput/` |
| Accepted CPU/GPU environments | `.venvs/orcjax_cpu/`, `.venvs/orcjax_gpu/` |
| Transfer overlays | `runtime/transfer/shared-latent-reader-20261004/`, `runtime/transfer/T7-raw-neural-jvp-20261010/`, `runtime/transfer/shared-combined-recurrent-20260926/` |
| CUDA tools/wrappers | `runtime/toolchains/`, registered transfer `nvlink-bin/` |

Scientific failures are retained evidence. B1024 is the best valid global screen;
B2048 OOM and daily state-gradient/raw-neural failures do not establish production
acceptance. Closed budgets and historical commands do not authorize further runs.
Do not run scientific computation on login nodes. Paid submissions require the
project's explicit resource/time/command/directory/cost approval.

## Recovery

The existing 2026-09-22 archive reports remain the completion authority for
45 checkout and 10 historical worktree working-file archives. Restore only a
named member from its recorded archive while preserving its original `.git`:

```bash
RT=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
tar -tzf "$RT/archives/inactive-checkouts-20260922.tar.gz" checkouts/NAME
tar -xzf "$RT/archives/inactive-checkouts-20260922.tar.gz" -C "$RT" checkouts/NAME
```

For historical worktrees use `inactive-worktrees-20260922.tar.gz` and
`worktrees/NAME`. Inspect target usage/contents first; after verified restoration,
remove only that tree's `ARCHIVED_WORKING_FILES.md` marker. Never delete `.git` or
its alternate ancestors. This registry lists every direct/transitive retained dependency.

`maintenance-20261010/daily-source-overlays.tar.gz` is a verified 132-member
snapshot of current transfer source overlays, excluding Python caches. Its JSON
receipt binds every file SHA-256, file mode and symlink target. Originals remain
in place. For non-overwriting recovery, verify the archive SHA-256 from the receipt
and extract into a fresh staging directory before reviewing/replacing missing source:

```bash
RT=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime
sha256sum "$RT/deployment/maintenance-20261010/daily-source-overlays.tar.gz"
mkdir "$RT/deployment/recovery-YYYYMMDD"
tar -xzf "$RT/deployment/maintenance-20261010/daily-source-overlays.tar.gz" -C "$RT/deployment/recovery-YYYYMMDD"
```

Preserve scientific data, unique results, prepared-data module/class identities,
environments, compiled-cache identities and ongoing process paths. Runtime file
quota is scarce: prefer compact receipts, consolidated assets and verified archives,
without creating duplicate working trees or deleting evidence to reach a cleanup target.
The quota snapshot is for the shared liwei account, not this project's usage.

## Verified mirror import, 2026-10-10

| Branch | Expected = observed mirror SHA | Local checkout |
| --- | --- | --- |
| `main` | `7cae3e02adad23674767a590fdf4d27f239ce065` | `E:/ORCHIDEE-MAN-JAX` |
| `research/daily-coarse-graining` | `7461227ad38bf8a4fb399c47cc588ce0e1b771c6` | `E:/ORCHIDEE-MAN-JAX/runtime/worktrees/daily-coarse-graining` |
| `research/global-throughput` | `c537f59f33568b6e5960254fe55fb307f82ca503` | `E:/ORCHIDEE-MAN-JAX/runtime/worktrees/global-throughput` |

The bare mirror is synchronized. Existing scientific execution checkout SHAs and
overlay identities remain those recorded above. This is not a full server source
update or acceptance of a new science/model version. Local multi-line development
rules are in `docs/WORKSPACE_MANAGEMENT.md`; `scripts/dev/workspace_status.py`
is a read-only status entry.

The final v2 bundle only adds the root management entries
`docs/deployment-explore1000.md`, `docs/RESEARCH_WORKFLOW.md` and `runtime/README.md`.
The mirror main ref was updated by non-forced fast-forward fetch; daily/global refs
are unchanged. Both transferred bundles and versioned import receipts are retained.
Original execution and scientific-asset checks are reused for this documentation update.

## CPU48 v4 approved immutable deployment, 2026-10-14

The separately approved one-attempt batch-only CPU48 v4 checkout is
`runtime/worktrees/global-throughput-cpu48-b64-v4` at
`60dccbddde10be4295aab7e7fe55fa7864d3c3f3`, science tree
`75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba` unchanged from v3.
The prerequisite bundle was imported without force into the bare store;
the new clone is detached/clean with no Git alternates. Existing checkouts,
scientific assets, main/daily/research refs and old execution records remain.
Real production-path identity/reference and exact launcher dry-run passed in
one-CPU free job 15853600, with no JAX/model execution. This is not CPU48
physical admission; the sole cnall 48CPU/0GPU/3600s job must pass its real gates.
The exact original proposal and persistent scalar admission are registered;
failure/timeout closes this attempt without retry. Runtime evidence is under
`runtime/outputs/research/global_throughput/cpu48-b64-execution-v4-20261014`.

CPU48 v4 terminal update: the one authorized paid submission was job 15853683,
cnall/48CPU/0GPU, FAILED exit 1:0 after50s on ibc11b09n36. Actual child CPU48
resource admission passed; the real runner then stopped on scalar-admission
candidate provenance/current-identity mismatch before any model measurement.
Pinned failure collector ran on free one-CPU job15853855, preserved failure,
and validated whole-parent cost scenarios CNY0.033333333/0.046666667 separately
from old scalar job15820467 (2197s). Billing remains unverified. No resubmit,
repair or throughput claim. See runtime evidence CURRENT_RESULT.md and manifest.


## CPU48 v5 prepared candidate, 2026-10-14

Retain `runtime/worktrees/global-throughput-cpu48-b64-v5` at
`0100c8b09be5137b822173e0a0be66cb64939727`, detached/clean with no alternates.
The six-path accepted identity repair leaves all 104 physical source blobs unchanged.
Retain ref `codex/global-cpu48-b64-v5`, its prerequisite v4 commit, transferred
bundle and `runtime/outputs/research/global_throughput/cpu48-b64-preparation-v5-20261014`.
Free job 15857559: cntest/ibtest02/1CPU/300s limit, COMPLETED 0:0 in65s;
real shared preparation loaded GPU760/scalar760 leaves, JAX/jaxlib0.4.38/x64,
matching candidate/stage identities. No physical runner/lower/compile/run occurred.
The target-shell proposal/launcher/coordinator/runner dry expansion passed.
Paid execution is not approved or submitted; next dispatch is supervisor approval.
Scalar61/64 GPU matches and existing scientific failures remain; no throughput claim.
Preserve all historical v1-v4 checkouts/refs, old scalar15820467, GPU/prepared data,
and closed-paid v4 evidence. No ref replacement, archive, cleanup or deletion here.


CPU48 v5 terminal: sole approved paid job15857765 FAILED1:0/819s on
ibc12b03n02,48CPU/0GPU; exact0100c8 checkout remains clean. Actual48-core
admission, B64 compilation256.663s and first-call131.938s completed. Strict
CPU internal scalar gate failed three finite leaf comparisons at two points;
this is separate from the GPU3point/4comparison failures. Permutation/replacement
recorded gates passed, but reset/warm/validation seal were not reached. No valid
warm throughput. New whole-parent cost scenarios CNY0.546/0.7644 (unverified),
oldscalar15820467/2197s separate and not regenerated. Free singleCPU collector
15864638 completed0:0/6s and preserved failure accounting, without model rerun.
Retain raw candidate arrays and failed manifest under the existing v4 namespace
15857765; compact result/authorization/manifests are under v5 execution evidence.
This attempt and approval are closed; no repair, retry, extension or cancellation.
All old checkouts/refs/science assets and preparation bytes remain preserved.


## Independent scalar CPU pool pilot, 2026-10-14

The approved exact candidate `50864f065363f6cd0de685c18d9c257723bf2838` is retained
detached/clean without alternates in `runtime/worktrees/global-throughput-cpu-scalar-pool-v1`.
One-CPU cntest reference preflight job15866448 passed the real saved GPU760/scalar760
preparation and target-shell/parser dry-runs without physical runner execution.
The sole paid cnall job15866488 allocated4 CPUs/billing4 and0 GPUs on ibc11b04n04,
FAILED1:0 after1s: optional nvidia-smi failed in the launch-context pipeline before
Python/PoolRunner dispatch. No worker compilation, memory/cache, numeric/reset gates
or throughput measurements exist. This does not determine CPU48/192GB feasibility.
Whole-parent scenarios are CNY0.000055556/0.000077778 at unverified0.05/0.07 rates;
old scalar15820467 remains separate, unrecomputed and unrecharged. Attempt closed:
no repair, paid retry,48-worker expansion or GPU job. Preserve all previous assets.
Evidence: `runtime/outputs/research/global_throughput/cpu-scalar-pool-pilot-20261014`.

STDERR:
