# PFT14 validation sequence

This record preserves the July 2026 validation protocol for the PFT14 port.
The work plan below describes the original implementation order. See
[validation results](../validation.md) for measured coverage and the
[equivalence criteria](pft14_equivalence_delivery_contract.md) for the
evidence required to generalize beyond those cases.

## Original scope

- Fortran source is the process truth.
- Reference outputs and traces validate source-backed implementations; they do
  not replace source provenance.
- Do not bridge gaps with approximations, tuning, or "make it run first" logic.
- Every supported process or branch must have a Fortran file, subroutine, and
  line-span reference or an audited trace contract.
- Single-point paper-case closure proves only that active path. It is not
  coverage of PFT14-relevant conditional branches.
- The paper-scale spatial product is a mosaic of independent single-landpoint
  cases, not one `nbp_glo>1` multi-landpoint routing run. Current paper
  reproduction should therefore prioritize one-cell driver parity, restart
  handoff, and 669-case orchestration before true multi-landpoint routing.
- Passing all 669 paper mosaic cases is still only the paper-workflow target.
  It must not be used to defer source-driven audit and equivalence of PFT14
  branches that could activate after changing forcing data, landpoint state,
  hydrological/salinity/tide conditions, or continuous model parameters.
- The one-week execution focus is PFT14 semantic closure, not expanding the
  paper mosaic execution layer. The 669 cases validate and assemble the paper
  product after the source-backed PFT14 branch ledger is closed; they do not
  multiply the amount of model process logic to port.
- Do not spend near-term implementation effort on branches that require
  non-mangrove PFT roles or unrelated management switches and cannot activate
  merely by changing PFT14 forcing, grid, or continuous parameters.

## Execution Order

1. Close one active paper-case PFT14 single-landpoint path from forcing through
   annual modelout and restart/year handoff, using short, checkpointed
   validation gates and the existing 1961-2010 reference/modelout targets.
2. Generalize that closed single-landpoint path into the paper mosaic runner:
   enumerate the 669 landpoint case definitions, keep each case as `nbp_glo=1`,
   preserve the Fortran run.def/forcing/static selection for each case, and
   aggregate outputs only after each one-cell run has passed its local gates.
3. Run a small representative landpoint subset before the full 669-case
   mosaic. Use failures to return to source-backed process/branch ledgers, not
   to invent landpoint-specific fixes.
4. Complete source-backed SECHIBA/STOMATE structural branches that can affect
   PFT14 under changed land point, forcing data source, hydrological/salinity
   regime, or continuous parameters:
   HYDROL runoff/tide/peat routing, DIFFUCO salinity/tide controls, ENERBIL
   active snow/energy boundaries, THERMOSOIL recurrence state, OK_LEAK/TF-DOC,
   OK_PC/dynamic peat, LD_DOC, DGVM/PFT in-out, and PFT14 LCC/agripeat.
5. Complete source-backed STOMATE structural branches that can affect PFT14:
   LCC, harvest, age-class movement, product pools, DGVM/PFT in-out, and
   annual-memory state.
6. Audit restart/SAVE/annual-memory fields as a ledger before chasing later
   years or new grid/forcing cases.
7. Build source-driven branch coverage from Fortran `IF`, `WHERE`,
   configuration switches, PFT masks, time branches, and state masks, then
   classify each branch as `PFT14 active`, `PFT14 conditional`, or
   `Non-PFT14 natural trigger`.
8. Design minimal micro-cases for uncovered PFT14-relevant branches; do not rely
   on long single-point runs to discover them.
9. Optimize performance before scaling from the representative subset to all
   669 cases if runtime would otherwise make validation impractical. Keep every
   optimization behind profile evidence, A/B timing, and semantic checks.
10. Use long annual or multiyear runs, including the 2010 paper CSV target, as
   validation gates for the active paper path and final 669-case mosaic after
   the relevant source-backed branch work and performance work are complete.
11. After the 669-case paper mosaic closes, continue the PFT14-relevant
    branch ledger before treating the model as generally equivalent for new
    forcing products or retuned parameters. Long runs may confirm the ledger,
    but must not replace it.

## Case selection and branch coverage

The following excerpts document 669 independent single-landpoint case orchestration
and the relationship between the case runner and process-level tests.

1. Paper mosaic orchestration is now represented explicitly:
   `configs/orchidee_man_250919.yaml` records the 669 independent
   single-landpoint execution unit, `jax_orchidee.driver.paper_mosaic`
   discovers `arg2_*/*/I*/S*/run.def` case directories, builds manifest rows
   with run-definition zoom metadata and reference-history availability, and
   emits deterministic case-year tasks for validation runners. The
   `scripts/dev/inspect_paper_mosaic_cases.py` CLI audits case counts, missing
   history years, one-cell history dimensions, and optional case-year task
   readiness. The manifest summary explicitly keeps changed forcing,
   landpoint-state, and continuous-parameter PFT14 branch audit outside the
   paper mosaic closure claim.
   Driver bundle preparation now threads the selected case `run.def` through
   both domain zoom metadata and run-scalar/PFT parameter reads, so 669-case
   runs and future parameter experiments do not silently mix case-specific
   limits with default run-scalar values.
   Archived case `run.def` files are not assumed to contain materialized
   Fortran defaults: `jax_orchidee.driver.run_def_materialization` merges the
   audited base `used_run.def` defaults with static case overrides while
   excluding year-dynamic forcing, CO2, and restart keys. The
   `scripts/dev/materialize_paper_mosaic_run_defs.py` CLI now writes
   per-case complete `used_run.def` files under `outputs/`, and the local
   reference case prepares a driver context from that generated file.
   Runtime task readiness now also requires case-local `driver_start.nc`,
   `sechiba_start.nc`, and `stomate_start.nc`. The driver restart aggregator,
   first-step STOMATE boundary, and prepared driver context accept an explicit
   case run directory, so mosaic execution can use the selected landpoint's
   restart files rather than silently falling back to the default local
   reference case.
2. Near-term work must return to source-driven PFT14 branch closure whenever
    paper mosaic orchestration is sufficient for validation. Adding more
    669-case plumbing is lower priority than clearing PFT14-relevant source
    guards and micro-cases.

The [SECHIBA branch matrix](sechiba_pft14_branch_microcase_matrix.md)
records active and conditional cases.

- The follow-up closure sweep is recorded in
  `docs/source_audits/pft14_closure_sweep_20260709.md`. It classifies stale
  bridge-trace wording separately from current source-backed production
  closure, keeps routing as a production asset gate for `nbp_glo>1`, and
  leaves non-PFT14 natural-trigger branches guarded rather than counted as
  near-term PFT14 semantic work.

Remaining work must continue to respect the same boundary: source-driven
PFT14 branch closure first, performance before routine long mosaics, and full
669-case paper validation only when those case assets are available.
