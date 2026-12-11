# Fixed workspaces and versioned research

Local layout reviewed on 2026-12-11. This guide covers code, scientific assets
and handoff. Experiment and compute scope follow the applicable task.

## Local entry points

| Purpose | Windows working directory | Branch and checkout state |
| --- | --- | --- |
| Physical Teacher and project maintenance | `E:/ORCHIDEE-MAN-JAX` | `main`, active |
| Daily neural operator research | `E:/ORCHIDEE-MAN-JAX/runtime/worktrees/daily-coarse-graining` | `research/daily-coarse-graining`, restore on demand |
| Global physical-model throughput research | `E:/ORCHIDEE-MAN-JAX/runtime/worktrees/global-throughput` | `research/global-throughput`, restore on demand |

The two named research checkouts were put away on 2026-12-10. The branches
and their recovery assets are retained. For either older chat, restore its
checkout and asset links at the original path using the recovery guide at
`N:/jcwu/ORCHIDEE-MAN-JAX/worktree-layout-20261210/README.md`.
It records the commits, branch bundle, `restore_assets.py` and verification
commands. To inspect a tracked historical file without restoring a working
tree, use `git show <branch>:<path>`.

Assign each Codex chat and terminal one fixed working directory. Confirm it
with `git rev-parse --show-toplevel` and `git branch --show-current` before edits.
Opening a file in another workspace does not change a chat's working directory.
Do not switch branches in another chat's checkout. Parallel tasks sharing a
branch need explicit file ownership; use a separate worktree for a separate line.

After restoration, daily onboarding is `docs/START_HERE.md`, `docs/NEXT_STEPS.md`, `docs/CODE_MAP.md`
in the daily checkout, followed by `DOCUMENT_STATUS.md` and the named contract.
Global onboarding is `docs/research/global_throughput/README.md` in the global
checkout. Their scientific status and closed grants remain independent.
Research results are not automatically accepted onto `main`: review the exact
change, scientific gates and deployment impact before any later merge.

## Shared physical core and research integration

The intended product has one source-backed physical model. CPU single-point,
CPU parallel and GPU batched execution are runtime modes of that model. Their
implementation may need common function, cache and compilation interfaces in
addition to launch scripts. The daily neural route adds networks, training and
input/output adapters, replacing selected subdaily computations when that route
is selected; the full physical Teacher remains available.

Research branches may carry provisional changes to shared files. Classify each
change before integration: a general defect fix, a common runtime interface, or
research-specific behavior. Promote a reviewed general fix with its relevant
regression evidence as a small independent commit on `main`. Do not import a
large research checkpoint merely to obtain one fix. The current inventory and
admission recommendations are in
[the shared-core review](source_audits/shared_core_branch_review.md).

After a common fix is accepted, each research line incorporates that exact
commit at a coherent stage, reviewing its own diff and dependent tests. Choose
a normal merge or a focused cherry-pick according to the actual history; resolve
shared-interface overlap explicitly. Copying a whole shared file can discard
the other line's still-needed changes. A clean textual merge is not numerical
or interface validation. This policy does not automatically update another
chat's working tree or running deployment.

Record the producing version of Teacher/prepared data separately from the
consumer code version. Review compatibility when a fix changes model values,
gradients or capture schema; do not relabel existing data as newly generated.
Use the already declared scientific gates for each supported use. Forward-only
throughput evidence does not establish derivative accuracy, and a neural
gradient discrepancy does not by itself reject an independently checked core
fix. Existing job code, saved executables and historical evidence retain their
original identities.

## Commit and synchronize

Commit at a coherent stage: an implemented and checked change, a completed
diagnostic/report, or a handoff. Review `git status`, `git diff` and explicit
untracked paths; stage only the files belonging to that line. Keep source,
tests, compact reports and portable configuration in Git. Do not add local
credentials, environments, Teacher shards, checkpoints, HLO/binaries or bulk
generated outputs. Check pending file sizes and obvious credentials before push.

Push the branch after each reviewed checkpoint and before a handoff; record the
full commit SHA and remaining dirty paths. An upstream is configured for each
research branch. Use ordinary `git push`, never automated force push/reset/clean.
Fetch and inspect divergence before fast-forward updates. A failed push leaves
the local commit valid; preserve a verified Git bundle and disclose the failure.

Run the read-only inventory from any checkout:

```powershell
conda run -n ORCJAX python scripts/dev/workspace_status.py --workspace-root E:/ORCHIDEE-MAN-JAX
git -C E:/ORCHIDEE-MAN-JAX worktree list
```

The inventory performs no fetch, push, branch switch, cleanup or submission.
Its ahead/behind counts use locally known refs; verify remote heads separately
with `git ls-remote --heads origin` when synchronization matters.

## Where files belong

| Material | Location and retention |
| --- | --- |
| Model, CLI, tested tools and portable configuration | Track `jax_orchidee/`, `scripts/`, `tests/`, `configs/` and `manifests/` in Git. Keep reusable methods and compact conclusions in `docs/`. [Project manifest](../PROJECT_MANIFEST.md) |
| Source and numerical reference | Keep original Fortran in `fortran_source/ORCHIDEE/`, paper run scripts in `fortran_run_scripts/paper_250919/`, forcing and static inputs in `data/`, and original history, restarts and calibration in `reference/OUT/` and `reference/script/`. `traces/` holds named process observations. These inputs have consumers outside Git. [Reference layout](../reference/README.md) |
| Validation results | Write new audit evidence under `outputs/reviews/<campaign>/` and storage receipts under `outputs/maintenance/<task>/`. Record the producing commit, configuration, inputs, run or comparison command and result location. Keep the frozen forward baseline, compared values, provenance and restart state needed to reproduce findings, including open differences. [Main review](source_audits/main_physics_review.md) |
| Teacher, gradient and historical research materials | Keep uniquely sourced results, prepared inputs, gradient comparisons and the reader/code version together in the index. Identify each dataset or experiment by its archived members and checksums. An old date or a directory named `diagnostics` is insufficient evidence of a redundant copy. |
| Temporary and compiled files | Use a task-specific directory under system `TEMP` or the root ignored `tmp/` for disposable files. Keep JAX/XLA caches separate from scientific output. Idle unreferenced caches can be rebuilt, with a compilation cost on next use. Preserve caches pinned as evidence for a published measurement. |

For physical process changes, record the Fortran subroutine and line span or
the audited trace, check the affected public entry point and compare the same
inputs at the same source clock under the original thresholds. Include a
zero-change control when instrumentation or an intervention could change a
trajectory. [PFT14 validation contract](source_audits/pft14_equivalence_delivery_contract.md)

For a completed batch, retain a compact index with the path, producing version,
archive, checksum and a restore example. Before retiring loose files, match
their identities to the archive, restore a representative required result
(for restart data, the state and its journal) and check active callers, shared
inputs and linked worktrees. Count file entries as well as bytes. Keep
unmatched files and the archived originals available while deciding ownership.
Local `AGENTS.md` and `AGENTS_CN.md` are paired workstation instructions.
This versioned guide carries the shared storage conventions to other checkouts.
Keep the existing top-level paths for model code, tests, scripts, inputs,
reference data and run evidence. Commands, tests and restored worktrees
read these paths. Group new runs for the same investigation inside a named
campaign under `outputs/reviews/` or `outputs/diagnostics/`. Put throwaway
test exports in the task's temporary directory. A completed campaign can
move to the backup drive once its readers and recovery have been checked.

On this workstation the backup catalog is
`N:/jcwu/ORCHIDEE-MAN-JAX/README.md`. It links the research archives, the
573-site forward-run archive, the shelved worktrees and the 2026-12-11
local cleanup package. The latter preserves four historical CI exports, old
Python bytecode without a corresponding local source file, and both versions
of the project instructions. The daily worktree recovery index points to the
active E-drive `outputs/diagnostics/` directory. Check this shared dependency
before retiring an experiment from it.
[Workstation backup catalog](/N:/jcwu/ORCHIDEE-MAN-JAX/README.md) ·
[Directory inventory, cleanup and recovery receipts](../outputs/maintenance/20261211-local-workspace/README.md)

## Shared assets and execution paths

Large local assets stay at their existing paths under the root workspace:
`data`, `reference`, `traces`, `fortran_source`, `outputs` and `runtime`.
The daily worktree's recovery layout uses junctions to existing ignored child directories without
copying data; where checkout-owned tracked directories already exist, missing
ignored files use hardlinks and missing child directories use junctions.
Existing tracked files are not replaced. Preserve these historical shared files;
use new uniquely named result directories for new work rather than editing an
old shared artifact. Cache and temporary directories are not shared.
Tracked README/manifests remain checkout-owned. `runtime` is not
junctioned into its descendant worktree (that would create a cycle); use the
declared absolute root runtime path. Global's existing output tree stays local
to its checkout. New reports must name the actual input/output paths.
Use `conda run -n ORCJAX` with the intended cwd; confirm imports resolve into that
checkout, rather than trusting an old editable environment install.

Do not remove a junction or an asset target as ordinary Git housekeeping.
Git worktrees share the main repository's `.git` objects: never delete the root
repository, its worktree registration, or a server Git store while dependants
remain. The three detached historical checkouts registered under
`runtime/worktrees/` on 2026-12-11 were `main-teacher-sync`,
`global-throughput-cpu48-b64-v3-local-verification` and
`global-throughput-cpu48-independent-20261016`. Use `git worktree list` for
the current registrations and inspect extra directories separately. A detached
checkout can hold ignored assets and an environment of its own.

## Explore1000 deployment

Follow the line's accepted deployment document and the Explore1000 skill.
Deploy code by exact commit into a declared checkout under
`/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime`. If GitHub is inaccessible,
create and verify a Git bundle, transfer it through the working login endpoint,
fetch it into the server repository and update only an idle compatible checkout
with `git merge --ff-only`. A bundle does not carry ignored data or dirty edits.

Record full code SHA, clean/dirty state, any explicitly approved source overlay
and its identities, environment, command, data identities and output directory.
Do not silently replace historical overlays with today's branch HEAD.
Running or queued jobs use immutable code: deploy a new version elsewhere and
retain old code/shared objects until its tasks finish. Login nodes are transfer
and scheduler surfaces, not compute nodes. This policy grants no paid jobs.
Data and scientific outputs remain outside code snapshots and are preserved;
runtime archival requires a verified archive and dependency/active-task audit.

## Recovery

The local migration evidence is under
`E:/ORCHIDEE-MAN-JAX/outputs/maintenance/20261010/local`:
`initial-inventory.json`, verified `pending-and-local-controls.tar.gz`,
`repository-before-migration.bundle` and the final migration/sync record.
The controls archive can contain private local access settings; keep it local.
It does not duplicate Teacher data or ignored output collections, which remain
in place. Restore into a new inspection directory before replacing any live file.

For Git recovery, verify the bundle and clone/fetch it into a new repository;
inspect its saved refs before selecting a commit. To recover pending content,
extract the tar into a new directory and compare its hashes with the inventory.
Retained history tags identify earlier research context; see the daily branch's
`docs/RESEARCH_WORKFLOW.md` and `HISTORY_INDEX.md`. No history was rewritten.
