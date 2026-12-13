# Running PFT14

Use `orchidee-jax run --help` for the multiyear runner. The production defaults
enable compiled SECHIBA and a seven-day complete-day block. A complete day
contains 48 half-hour SECHIBA transitions with water and dissolved carbon exchange, then STOMATE daily
carbon, modelout, and full day-end state writeback.

Long runs should always specify a checkpoint directory and enable resume.
Each scheduler task should own one landpoint and an isolated output directory.
Aggregate annual acceptance only after every task has produced its final JSON
and all requested year checkpoints.

The runner normally resolves the selected paper landpoint's archived
`used_run.def` from `ORCHIDEE_REFERENCE_ROOT`. A model-only deployment without
the Fortran reference tree must provide a materialized configuration through
`--run-def`; annual Fortran deltas are then omitted.

Set the [data and output roots](data-layout.md) before running these examples
from the repository root. The validation example requests all 669 sites.
For parallel runs, use a separate process per site and isolate output paths.

## Run One Landpoint

```bash
uv run --frozen orchidee-jax run \
  --landpoint-id 001.0-071.0 \
  --start-year 1961 \
  --years 50 \
  --initial-state cold-start \
  --year-checkpoint-dir "$ORCHIDEE_OUTPUT_ROOT/checkpoints/001.0-071.0" \
  --resume-checkpoints on \
  --output "$ORCHIDEE_OUTPUT_ROOT/001.0-071.0.json"
```

Start with a single year (`--years 1`) to verify the case inputs and output
location before running the full period.

## Validate Landpoints

This example records compiled results. Set `--strict-on-failure on` to request
an additional strict run for sites that fail the scientific criteria. This option controls
reruns. The stricter numerical diagnostics are reported separately.

```bash
uv run --frozen orchidee-jax validate-landpoints \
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

On Linux CPU nodes with limited memory mappings, add `--release-jit-caches on` to release idle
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
uv run --frozen python scripts/dev/aggregate_paper_landpoint_acceptance.py \
  --input-dir "$ORCHIDEE_OUTPUT_ROOT/acceptance" \
  --expected-selection manifests/landpoints_669.json
```

For independent jobs that each write `SITE/summary.json`, add
`--pattern '*/summary.json'`. A count-only aggregate can display historical
results. Formal acceptance requires the expected site IDs.
