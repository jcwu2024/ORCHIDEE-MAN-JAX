# ORCHIDEE-MAN JAX

English | [简体中文](README.zh-CN.md)

The root checkout uses `main`. The daily neural and global throughput branches
each have a fixed checkout path for use when restored. File placement, shared
assets and recovery are documented in [workspace management](docs/WORKSPACE_MANAGEMENT.md).

**CPU research baseline · 2026-12-13** — [Start here / 新对话交接](docs/RESEARCH_WORKFLOW.md)
· [Gradient methods](docs/source_audits/pft14_gradient_validation.md)
· [Evidence and reproduction](docs/source_audits/pft14_gradient_validation_evidence.md)

Source-backed JAX implementation of the ORCHIDEE-MAN paper-era model for the
PFT14 mangrove configuration. Scientific process logic is ported from the
Fortran source and carries file, procedure, and line-span provenance.

## Current Scope

- PFT14 single-landpoint driver, SECHIBA, HYDROL, DIFFUCO, ENERBIL,
  THERMOSOIL, CONDVEG, STOMATE, restart handoff, and annual modelout.
- Complete later-day transitions run in compiled seven-day blocks while
  preserving the Fortran half-hour and daily state order.
- Cold-start 14-day, restart 14-day, 365-day, and cross-landpoint executable
  reuse gates pass on the current production path.
- The `6a006d79` forward run covered all 669 sites for 1961–2010. Under the
  original criteria, 598 sites passed directly. Of the 71 exceedances, two
  were traced to floating-point differences at branch thresholds and 69 remain open.
- The `29a2b316` CPU x64 baseline adds gradient checks for four parameters.
  Evidence covers a full year of forward derivatives at site 359, short reverse
  windows, and one shared update against synthetic targets at three sites.
  The 669-site run predates these changes.

To recompute the derivative and loss tables from the two tracked JSON files,
run `python -B docs/source_audits/pft14_gradient_cpu_readback.py` with Python
3.10 or later. Full simulations require the external data listed below.

This scope statement is deliberately narrower than claiming equivalence for
other PFTs or unsupported ORCHIDEE configurations.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `jax_orchidee/` | Production JAX model, driver, process modules, and CLI runners |
| `configs/` | Portable PFT14 paper-case configuration |
| `manifests/` | External data contract and 669-landpoint metadata |
| `scripts/hpc/` | Generic isolated-landpoint scheduler templates |
| `scripts/dev/` | Oracle, audit, diagnosis, and performance tooling; not a runtime dependency |
| `tests/` | Unit, parity, Oracle-evidence, and integration tests |
| `docs/` | User documentation and source-driven equivalence evidence |
| `fortran_run_scripts/` | Immutable historical paper protocol provenance |
| `fortran_source/` | Local mount point for licensed Fortran source; source tree is Git-ignored |
| `data/`, `reference/` | Local/external scientific inputs and Fortran truth; contents are Git-ignored |
| `outputs/`, `traces/` | Generated results, caches, and raw diagnostics; contents are Git-ignored |

Root-level `AGENTS.md`, `SERVER_ACCESS.md`, `.agents/`, `.venv/`, and tool
caches are local workspace controls and are not part of the public Git
candidate.

## Installation

Python 3.11 and [uv](https://docs.astral.sh/uv/) are recommended.

```bash
git clone <repository-url> orchidee-man-jax
cd orchidee-man-jax
uv sync --frozen
uv run orchidee-jax --help
```

For development tools:

```bash
uv sync --frozen --extra dev
```

CUDA is optional and must match the server driver:

```bash
uv sync --frozen --extra cuda12
```

## External Data

Large forcing, static, restart, and reference files are not stored in Git.
Set these roots before running:

```bash
export ORCHIDEE_DATA_ROOT=/shared/orchidee-data
export ORCHIDEE_REFERENCE_ROOT=/shared/orchidee-reference
export ORCHIDEE_OUTPUT_ROOT=/scratch/$USER/orchidee-jax
```

The required layout is documented in
`manifests/paper_pft14_data.yaml`. Verify it with:

```bash
uv run orchidee-jax inventory --config configs/orchidee_man_250919.yaml
```

When the environment variables are absent, a development checkout falls back
to `data/`, `reference/`, and `outputs/` under the repository root.

## Run One Landpoint

```bash
uv run orchidee-jax run \
  --landpoint-id 001.0-071.0 \
  --start-year 1961 \
  --years 50 \
  --initial-state cold-start \
  --year-checkpoint-dir "$ORCHIDEE_OUTPUT_ROOT/checkpoints/001.0-071.0" \
  --resume-checkpoints on \
  --output "$ORCHIDEE_OUTPUT_ROOT/001.0-071.0.json"
```

The user-facing runner enables the accepted seven-day complete-day block by
default. Production runners live in `jax_orchidee/runners`; development
strict/A-B diagnostics remain available in `scripts/dev`.

## Validate Landpoints

This example records compiled results. Set `--strict-on-failure on` to request
an additional strict run for sites that fail the scientific criteria.

```bash
uv run orchidee-jax validate-landpoints \
  --selection manifests/landpoints_669.json \
  --start-year 1961 \
  --years 50 \
  --initial-state cold-start \
  --strict-on-failure off \
  --output-dir "$ORCHIDEE_OUTPUT_ROOT/acceptance"
```

Run the same request again to reuse its matching result or resume from its
latest complete annual checkpoint. Add `--force` to rerun from the declared
initial state. Keep shared input files fixed during a batch.

On Explore1000 CPU nodes, add `--release-jit-caches on` to release idle
in-process JIT executables before the first seven-day block and at year end.
This option is off by default. Use the same setting across all compiled shards
and when resuming a batch. The on-disk JAX compilation cache is available to
subsequent years.

For a multi-year CPU x64 run pinned to one Linux CPU, set
`ORCHJAX_RETAIN_LOADED_LATER_BLOCK=1` alongside `--release-jit-caches on`
to keep one compatible seven-day executable loaded across years. Each year
supplies its own weather, CO₂, clock and initial state. If the process has too
little mapping headroom or cannot read its mapping count, the runner releases
the retained program and loads it annually for the rest of the run. The option
defaults to off and forms part of the recorded run identity.

For a formal aggregate, supply the same site manifest used for validation.
The command reports missing and unexpected site IDs and verifies the shard
assignments before reporting a pass.

```bash
uv run python scripts/dev/aggregate_paper_landpoint_acceptance.py \
  --input-dir "$ORCHIDEE_OUTPUT_ROOT/acceptance" \
  --expected-selection manifests/landpoints_669.json
```

For independent jobs that each write `SITE/summary.json`, add
`--pattern '*/summary.json'`. A count-only aggregate can display historical
results. Formal acceptance requires the expected site IDs.

For production clusters, run one landpoint per process or scheduler array
task. This isolates JAX/XLA memory, makes restart checkpoints independent, and
avoids the native Windows failure observed when one process compiled several
landpoints consecutively.

## Scientific Policy

- Fortran source is the process truth.
- Runtime references validate numerical and state behavior; they do not
  replace source-driven branch coverage.
- Missing processes are not approximated or hidden by calibration.
- Discrete states compare exactly. Floating-point gates use explicit,
  field-aware tolerances recorded under `docs/source_audits`.

## Source and Licensing

The JAX repository license and citation metadata must be selected by the
project owner before public release. The bundled Fortran source tree has no
verified top-level redistribution license in this checkout; exclude it from a
public release unless redistribution permission is confirmed.

See `docs/installation.md`, `docs/data-layout.md`, and `docs/running.md` for
deployment details. `docs/release-checklist.md` records the remaining license,
citation, cluster-review, and 669-point acceptance gates.
