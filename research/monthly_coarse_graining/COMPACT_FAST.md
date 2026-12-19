# Independent scanned physical compact column

`compact_fast.integrate(site, initial, params, days, *, remat=False,
water_scan=True)` accepts the same numeric physical-case inputs and returns
the same `compact_prepare.Column` and `compact_model.Daily` pytrees as
`compact_model.integrate`. The existing compact learned-driver API is separate.
Both keyword arguments select a static JAX path. For a compiled call, use
`jax.jit(checkify.checkify(...))` and check the returned error before
publishing the resulting state. The four input parameters are the physical
`run.def` values in the original order, and the forcing clock and year flags
come from the numeric package. Setting `water_scan=False` selects the original
physical water step; both paths use the scanned warm heat solver.

```python
from jax import jit
from jax.experimental import checkify
from research.monthly_coarse_graining import compact_fast

run = jit(checkify.checkify(compact_fast.integrate))
error, (final, daily) = run(site, initial, params, days)
error.throw()
```

For heat-only comparison, bind `water_scan=False` before JAX tracing, for
example with `functools.partial(compact_fast.integrate, water_scan=False)`.

## Source order and scope

The existing source modules are dependencies. The fast module makes no
changes to their functions or frozen package identities. It reuses
`compact_model.exchange_step` (lines 48–126), `compact_prepare.reset`
(208–255), `compact_surface.compact_surface_step`,
`compact_carbon.carbon_step`, and the existing packet and ledger types.
The half-hour order is DIFFUCO, ENERBIL, HYDROL, CONDVEG, THERMOSOIL,
followed by the daily carbon step. Annual initialization is the existing
conditional reset with live state, native ventilation, roots and thermal
initialization. Induced soil and heat changes remain inputs to the subsequent
coupled source processes.

The old call sites have no injectable physical kernel argument. The new
module therefore includes three static physical-arm excerpts, preserving
their source order and identities:

| Excerpt | Existing source | Fast source |
| --- | --- | --- |
| Canopy, water boundaries and diagnostics | `compact_water.step`, 264–333 | `_water_step`, 20–62, with only the prognostic/virtual CWRR provider changed |
| Half-hour orchestration | `compact_model.half_hour`, 140–189 | `_half_hour`, 65–115, with selected water and scanned heat providers |
| Day reset, carbon, ledgers and output | `compact_model.advance`, 192–235 | `_advance`, 118–153, with selected physical half-hour and original checks |

`compact_water_scan.physical` supplies both the actual CWRR redistribution
and virtual bare-soil evaporation solve, while the original interception,
root uptake, moisture, litter, strict beta calculation and water ledgers are
reused. The water-scan implementation and audited source provenance are
described in `COMPACT_WATER_SCAN.md`. The heat factor packet depends only on
the site's fixed thermal geometry and soil mineral/organic properties, and
is computed once before the coupled scan. `COMPACT_HEAT_SCAN.md` records the
source recurrence, retained 32 levels and material properties and the
inactive bare thermal-shadow convention.

The source domain is warm, zero ice, no snow or ponding, one active mineral
soil tile, full-cover PFT14, 1800 s source interval and the existing
free-drainage and no-crop branches. Numerical guards and source physical
checks are unchanged in the coupled excerpts, including the consecutive
clock, positive feasible water and unfrozen energy transition, daily carbon
validity, carbon balance and water/energy conservation checks. The scanned
heat solver checks the old temperature packet and new active thermal profile.
An independently different inactive warm bare thermal column is represented
by the active column output, as described in `COMPACT_HEAT_SCAN.md`.

## Verification method

`compact_fast_compare.py` loads both numeric packages in physical control
mode. It checks the source identities, case origin, weather and restart
hashes against each site's frozen `span/<site>/run.json` and verifies the
frozen daily and final NPZ hashes. Three-year comparisons also use a newly
executed original-control trajectory at the same clock, input configuration
and CPU. The original and accelerated modes compile and execute independently.
Both warm calls and interleaved synchronized timing samples exclude compile
time. Their results carry every `Daily` field and the full final `Column`.

Field discrepancies are reported against the fixed absolute tolerance
`1e-8` and the separate mixed tolerance `1e-8 + 1e-10 * abs(source)`. All
integer and boolean diagnostics require exact agreement. Daily gate
comparisons explicitly check GPP exact-zero, count of water-available
half-hours, active-root count and root support, water versus nitrogen
allocation, carbon validity, maintenance cutoff and negative GPP interval
count. For each mismatch, the first day and source clock are recorded.
The source clock is the end of the relevant day. The archive compares the
six carbon observations, annual flux totals and stocks, and the independently
recomputed original carbon and water/energy ledgers.

Forward-mode gradients use the four physical parameter multipliers at one.
The per-year output averages the four daily fluxes and retains the end-year
AGB/BGB stores on the continuous trajectory. The scalar projection uses the
whole-interval mean fluxes and final stocks with the existing
`compact_sensitivity.SCALE = [1, 0.2, 0.1, 0.05, 0.1, 0.1]`. The reverse
comparison rematerializes the original daily body and compares its scalar
gradient with the four forward directions. All runs preserve cross-year
state and the source reset branch. These tests compare the actual live
physical dependence of the optimized solver.

## Continuous three-year forward comparison

The first three source years (1095 consecutive days, 52,560 half-hours) of
each numeric case were tested on Windows CPU 22, JAX 0.10.1 CPU x64 in
ORCJAX Python 3.11. The three synchronized warm repeats alternated mode order.
The new independent original-control calls reproduce every frozen daily
field exactly for both sites. Both optimized modes pass the fixed daily
absolute tolerance, all eight observed daily gates, all `checkify` checks,
and the independent live-carbon and water/energy budget audit. Their final
packets pass the mixed tolerance, with larger-magnitude final volumetric
capacity (`pcapa_en`) differences slightly exceeding the generic absolute
tolerance as follows from that field's scale. For heat+water the maximum
absolute final `pcapa_en` differences were 4.49e-8 and 1.60e-7, respectively,
corresponding to 2.44e-14 and 9.98e-14 relative to the field scales. This was
the only final field that exceeded the absolute tolerance.

| Site | Original wall s | Heat-only wall s | Heat+water wall s | Heat+water speedup |
| --- | ---: | ---: | ---: | ---: |
| 109 (2002–2004) | 12.455 | 8.976 | 4.568 | 2.73x |
| 359 (1963–1965) | 13.850 | 9.747 | 4.538 | 3.05x |

| Heat+water absolute differences | 109 | 359 |
| --- | ---: | ---: |
| Daily six observations, max | 7.12e-11 | 2.20e-12 |
| Daily thermal profile, max K | 7.59e-10 | 1.31e-11 |
| Daily soil moisture, max | 3.14e-11 | 1.05e-13 |
| Daily root quantities, max | 2.06e-9 | 2.04e-13 |
| Daily carbon balance, max | 5.95e-13 | 1.13e-12 |
| Final maximum absolute field difference divided by field scale | 2.00e-12 | 5.95e-13 |

Peak process working set was 967 MiB. The full numeric reports and
trajectory snapshots are in `fast/forward-1095/` below the archived
`compact_20261219` evidence directory.

## Complete forcing spans

Both optimized modes completed the full archived forcing without feeding
frozen trajectory states into the simulation. The 109 run covers 2002–2010
(3285 days, 157,680 half-hours). The 359 run covers 1963–2010 (17,520 days,
840,960 half-hours). Both modes passed every frozen daily field under the
fixed absolute `1e-8` tolerance, all eight observed daily gate comparisons,
all final fields under the mixed tolerance and all original checkify and
independent-budget audits. For the fast combined path:

| Maximum difference | 109 | 359 |
| --- | ---: | ---: |
| Daily six observations | 1.43e-10 | 2.80e-12 |
| Annual four flux totals / two stock endpoints | 4.52e-10 | 2.73e-11 |
| Daily thermal profile K | 7.59e-10 | 1.55e-10 |
| Daily soil moisture | 3.14e-11 | 3.07e-13 |
| Daily roots | 2.06e-9 | 1.32e-12 |
| Daily carbon balance | 1.38e-12 | 7.29e-12 |
| Final field difference divided by field scale | 1.91e-12 | 7.15e-13 |

The paired single warmed execution of the two complete optimized paths
took 23.245 s versus 12.279 s for site 109 and 127.162 s versus 61.673 s
for site 359, heat-only first and heat+water second. The original frozen
span was measured on CPU 10, so comparison with the original elapsed time
uses the independently paired CPU-22 three-year table above. All compiled
outputs in these full runs were deterministically reproduced in their timed
second execution. Peak process working set was 816 MiB, and evidence is in
`fast/forward-full/`, including exact input receipts and full daily/final
numeric trajectory files. This establishes the continuous forward daily
and final-field agreement at the archived physical parameter readbacks.
The only final absolute-tolerance exceptions in either optimized complete
run are heat+water `pcapa_en`, 4.31e-8 (109) and 2.11e-7 (359), for source
capacities of order 1e6 J m^-3 K^-1. Their errors divided by field scale are
2.22e-14 and 1.28e-13; the heat-only full final packets pass both tolerances.

## Four-parameter directional derivatives

The first-year paired JVP tests vectorized all four parameter directions in
one checked executable per mode, reusing those executables at both sites.
Two synchronized warm timing pairs alternated order. Each independent
four-by-six annual gradient matrix and each four-component scalar projection
gradient passed the absolute and mixed tolerances, and every value was finite.

| First-year JVP | 109 | 359 |
| --- | ---: | ---: |
| Original wall s | 20.007 | 25.655 |
| Heat+water wall s | 5.766 | 6.225 |
| Original CPU s | 19.09375 | 24.3125 |
| Heat+water CPU s | 5.6875 | 5.7578125 |
| Wall speedup | 3.47x | 4.12x |
| Maximum absolute annual Jacobian difference | 4.02e-10 | 6.25e-13 |
| Maximum absolute scalar-gradient difference | 2.18e-10 | 3.98e-13 |

Peak first-year JVP process working set was 1621 MiB, and the raw matrices,
values, timings and exact input receipts are in `fast/jvp-365/run.json`.

The independent three-year integration also propagated all four directions
continuously through both annual seams. Each direction returns six metrics
for each source year and the single three-year scalar projection. For both
sites all 72 annual Jacobian entries and four projection derivatives passed
the absolute and mixed tolerances, and all states and directions were finite
with no checkify error.

| Continuous three-year JVP | 109 | 359 |
| --- | ---: | ---: |
| Original wall s | 59.862 | 75.171 |
| Heat+water wall s | 17.136 | 22.210 |
| Original CPU s | 57.023 | 57.969 |
| Heat+water CPU s | 16.586 | 17.719 |
| Wall speedup | 3.49x | 3.38x |
| Maximum absolute annual Jacobian difference | 4.78e-10 | 6.52e-13 |
| Maximum absolute scalar-gradient difference | 1.46e-10 | 1.44e-13 |

Peak three-year JVP process working set was 1603 MiB. The two paired samples,
all annual metrics and directions, and exact input receipts are preserved
in `fast/jvp-1095/run.json`. Validation paused after this complete node.

For byte-level reproduction of this three-year comparison, the executed
`compact_fast_compare.py` is in commit `2ebfacb4` with SHA-256
`6c060e3e84041722b60b33bb8263e5f9af6ee9a34e4dbd1d09d0182e19ab40d7`.
Subsequent Ruff formatting of the comparison script and its test left
both Python syntax trees unchanged. No physical solver was reformatted
in that change. Use the per-run source receipts for earlier comparisons.

## Remaining validation

The half-hour source gate audit and checked scalar reverse-mode consistency
measurements are prepared in `compact_fast_compare.py` as `--method gates`
and `--method reverse`. The gate audit projects the original and optimized
half-hour diagnostics, including active roots, uptake, GPP, moisture and
evaporation gates, the strict litter thresholds and selected beta branch,
and checks projected-trace outputs against the ordinary stored trajectory.
It records the first changed gate's exact source interval. The real-site
execution of that audit and the reverse-mode measurements are pending the
next validation stage. The eight completed daily gate checks cover only
the predicates visible in the shared daily packet. Global half-hour gate
equivalence and scalar reverse-mode consistency have yet to be established
for the combined fast path.
