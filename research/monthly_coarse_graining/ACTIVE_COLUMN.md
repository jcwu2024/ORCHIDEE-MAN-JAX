# Exact active-column physical comparison

`active_column.installed()` is a research-only, process-local tracing
scope for the single active mineral soil column used by the paper's
PFT14 experiment. It is a physical comparison using the original
normal HYDROL and virtual bare-evaporation equations for soil tile 4.

## Scope and exact assembly

The original `hydrol_module_explicit_step` and
`hydrol_soil_all_tiles_explicit_step` remain the owners of live
interception, soil surface exchange, tile loop, all-tile moisture
integration, freeze refresh, routing and downstream diagnostics.
The optimization intercepts the two expensive column-solver calls inside
this scope.

- For tile 4 the original
  `hydrol_soil_tile_explicit_step` executes with its original boundary,
  coefficient table, actual fluxes, grid, drainage and source flags.
  It runs the original surface setup, normal infiltration, diffusion,
  over/under MCR corrections and water-table diagnostics.
- For inactive columns the code checks an explicit domain: six tiles,
  one grid point, eleven nodes over two metres, USDA texture 2,
  area/mask/resolv exactly one at tile 4 and zero elsewhere, no active
  peat, ponding, tides, irrigation, reinfiltration, forced water table,
  ice or nonzero inactive moisture, liquid fraction, storage, root
  uptake, surface flux or bare fraction. At the complete module boundary
  the active PFT is required to be PFT14 with vegetated area one and no
  snowmelt. The effective mineral thresholds, drainage coefficient and
  half-hour clock are checked. The inactive conductivity floor and
  coefficients are checked using the actual native table evaluation,
  including positive conductivity when the cold branch uses it alone.
  The delivered `CHECK_CWRR=False` mode is the admitted runtime.
- The inactive surface setup still runs the native source helper, including
  the source's attribution of snow subsink into surface evaporation. With
  zero input and positive conductivity denominator, the inactive
  infiltration equation evaluates to zero at every node and consumes
  its unused infiltration duration at its first middle node. The inactive
  tridiagonal solve has resolv false and preserves the initial zero
  profile. Its bottom drainage mask is zero, and with no forced-water
  input, negative runoff or excess saturation the corrected runoff and
  drainage are zero. The normal under-residual mask and water-table
  diagnostic give absent moisture, false under-MCR and undefined water
  table. The native under-residual correction is evaluated once on the
  common empty profile, preserving signed zeros in the actual restart.
  The original all-tile loop still performs its normal liquid
  reconstruction, integrated water content and post-loop routing for
  the six-tile result.
- The native freezing refresh runs in source order using the final normal
  moisture. The resulting profile is checked to remain ice-free. The
  original dummy solver runs on the active result and the corresponding
  real potential, bare fraction, masks, coefficients, grid and free
  drainage. Re-indexing the single active input is valid because the
  source's tile-dependent coefficient/threshold selection in this
  helper is the disabled peat branch. Inactive dummy top flux is zero
  due to its native bare-fraction floor, so the empty profile and
  false solve mask leave both dummy solves inactive. Native liquid-to-total
  reconstruction and water integration on the common empty profile
  preserve the exact expanded inactive moisture and TMC. The bottom
  drainage mask yields zero dummy bottom flux. The active dummy result
  is preserved in full as `ActiveDummy.active`, and the consumed
  `tmc`, `flux_bottom`, reconstructed `mc_after` and retry mask
  `resolv_alt` retain all six source tile positions.

The inactive tile records expose the native `surface`,
`HydrolSoilInfiltResult`, final water/low-water/water-table,
runoff, drainage and reinfiltration fields needed by the original
all-tile assembly. The unexecuted inactive tridiagonal RHS, hydraulic
coefficient-stage and sweep intermediates have no value in this reduced
interface. The active tile retains its original complete
`HydrolSoilTileExplicitStepResult`. This preserves the live downstream
consumers in the paper driver, including the optional daily
water-transfer label package's `tile.infilt.infilt_tot` and physical
HYDROL diagnostics' `tile.surface.ae_ns`, dummy `tmc` and
`flux_bottom`. The latter are the inputs to the original beta
diagnostic. All prognostic outputs and whole-module outputs
continue to use the original six-tile shape. The native qflux array is
reset in the admitted CHECK_CWRR=False branch, and remains that original
array.

## Source evidence

Fortran `src_sechiba/hydrol.f90`, hydrol_soil 5800–5847 defines
the source surface cancellation. hydrol_soil_infilt 7485–7566
computes the zero-supply result, preserving the ordered front and
positive denominator. hydrol_soil_tridiag 8147–8198 guards each sweep
with resolv. hydrol_soil 5995–6075 supplies the drainage mask and
water conservation, 6116–6182 defines the forced-water branch and water
table, 7663–7752 supplies the residual correction and final tile mask,
and 6300–6313 defines the native total water integral. The dummy path
refreshes ice from normal moisture and runs the first and optional
residual solve in 6884–7108. It uses the bare-fraction floor in
6932–6944 and computes the diagnostic virtual evaporation from
mask × (stored normal TMC − dummy TMC − bottom flux) in 7108–7116.
The source subsequently clips the bare limit in 7110–7163 and
restores the actual normal moisture in 7165–7174.

JAX `sechiba/hydrol.py` 10732–10980 and 11175–11394 are the retained
normal tile and all-tile owners. 10556–10729 and 7184–7287 cover
infiltration and the false-resolv tridiagonal preserve branch.
13248–13337 defines the shared inactive residual correction.
12251–12323 and 7364–7372 own liquid reconstruction and TMC.
The dummy integration is 12377–12483 and 12516–12735.
The original diagnostic consumer is `hydrol_module_diagnostics`
8517 and 8536–8566. The optional daily label consumer is
`driver/orchestration.py` 7084–7129. `hydrol_module_outputs`
11627–11656 and `hydrol.py` 9399–9439 retain water table, qflux, soil
TMC and fluxes. The original runoff2peat reset and routing state
remain in hydrol_after_under_mcr_runoff_peat_tide_routing 13076–13192
and the post-loop assembly 13195–13243.

## Tracing and validation

Use this independent scope when constructing the exact optimized
physical trace, for example inside the physical branch of the research
evaluator's day body. It wraps the original module, all-tile function,
per-tile function and dummy function, with a fresh checked HYDROL core
JIT so that previous native traces cannot supply the wrong executable.
It preserves the contents of the ordinary driver scan/block caches and
restores each original function on exit, even on an exception.
The admitted entry is the ordinary complete module/later-day evaluator.
A tracing scope must be entered before the JAX compilation of the
function that consumes it. It is an independent process-local scope
with no concurrent physical/learned tracing in the same process.

A synthetic-weather, source-built mineral-table fixture with the
eleven-node paper dimension compared actual native and optimized
all-tile results. Its eager comparison matched all exported soil
moisture and liquid fields, freezing profile, integrated TMC, water
table, runoff, drainage, routing, qflux and flags exactly, including
floating sign bits. The complete active normal result and active
dummy solve were identical; the inactive surface, infiltration,
under-residual and water-table objects and six-axis dummy diagnostics
were also identical. The unsupported-inactive-state and scope
restoration test passed. Two tests ran in 41.55 seconds with
ORCJAX CPU x64, affinity 14 and PJRT_NPROC=1. Peak working set in
this component-only test process was 772.04 MiB, above the anticipated
600 MiB estimate. The extended fixture also checks the JVP and the
actual trace counters.

## Six-day paired driver run

The three arms use the same 359 forcing on days 2–7 of 1963. Each starts
from its own fixed day-one packet. The active-column control shares the
native day-one packet. Its trace verified one active solver, five inactive
tiles and one virtual solver. The loss is half the mean square of the six
scaled daily residuals relative to the native labels plus 0.1 scale unit.
All derivatives are with respect to multiplicative factors on VCMAX25,
MAINT_RESP_SLOPE_C, ALLOC_MIN and RESIDENCE_TIME at unity.

Single Windows CPU8, PJRT_NPROC=1, x64, mean CPU milliseconds per warm
evaluation in nine alternating rounds. Each last-column evaluation
executes four separate directional JVPs and returns the loss and gradient.

| Arm | Complete packet and loss | Daily observations and loss | Observations, loss and four JVPs |
|---|---:|---:|---:|
| Original driver | 750.00 | 321.18 | 3730.90 |
| Active physical column | 565.97 | 168.40 | 2026.04 |
| feedback_17_A | 493.06 | 144.10 | 1866.32 |

The two physical gradients match exactly. At central step 1e−5 the vector
relative discrepancy was 4.58e−10 for both physical variants and 5.34e−10
for the decoder against its own difference. The maintenance derivative was
4.543e−5 in the physical runs and 9.115e−5 with the decoder. ALLOC_MIN was
especially weak at 4.77e−11 and 1.34e−10. The vector norm masks these
component differences. The comparison isolates six days with fixed history.
It does not measure reverse mode, a full annual initialization or an inversion.

The derivative builds took 149.54 + 521.12 s, 40.17 + 134.78 s and
42.92 + 128.93 s for lowering plus compilation in table order. Peak RSS was
10643 MiB. Windows XLA emitted slow compilation and algebraic simplifier
warnings. Raw durations, inputs, script hashes, outputs, differences and
the full command lines are in two receipts under
`outputs/research/monthly_coarse_graining/hybrid_block_20261219`.

| Receipt | SHA256 |
|---|---|
| packet-none-also-one/run.json | 150d5f1c583e0f772390f9a5d6fcc0b2e1f14a191858ec3f66d6d856c4d23c7b |
| observations-jvp-also-one/run.json | 2c17f407e7d4bb85640577c65f22612f4dcc94ee0b639efe836fd5786841acae |
