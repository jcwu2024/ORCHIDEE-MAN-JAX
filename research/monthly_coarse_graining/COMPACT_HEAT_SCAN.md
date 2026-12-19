# Scanned warm single-column heat process

`compact_heat_scan.compact_heat_step` implements the source warm implicit
thermal recurrence for the compact PFT14 physical model. It uses the same
input and output packet types as `compact_heat`. The compact research domain
has full-cover PFT14, 1800 s source steps, 32 heat levels, 11 hydrology nodes,
normal `refSOC`, no crop-specific soil temperature and zero explicit snow
depth. All old temperatures and the newly advanced active profile must exceed
the source freezing transition. Call compiled functions through
`jax.jit(checkify.checkify(...))` and check the returned error before publishing
state.

## Source construction

All Fortran references below are to
`fortran_source/ORCHIDEE/src_sechiba/thermosoil.f90`.

| Process | Fortran source | JAX construction |
| --- | --- | --- |
| Water on heat levels | `thermosoil_humlev`, 2294–2395 | Apply ten source interpolation weight pairs, retain the first hydrology value and extend the final one by 21 heat levels. |
| Wet memory | `thermosoil_wlupdate`, 3648–3672 | Apply the same 30-day relaxation to the two slots independently. |
| Temperature | `thermosoil_profile`, 1807–1835 | The zero-depth snow connector gives the top temperature. A forward `lax.scan` applies all 31 old affine diffusion coefficients. |
| Organic fraction and capacity | `thermosoil_getdiff`, 2678–2714, 2734–2740 | Fixed organic/mineral porosity and dry volumetric capacity, plus live liquid water capacity. |
| Conductivity | `thermosoil_cond_nopft`, 2155–2225; `thermosoil_getdiff`, 2810–2840 | Fixed dry and saturated conductivity and a live water-saturation-dependent Kersten factor, including the source 0.05 and 0.1 thresholds. |
| Soil diffusion | `thermosoil_coef`, 1518–1628 | Build all 31 interfaces. Use the geothermal bottom boundary and a reverse `lax.scan` for all 30 intervening elimination steps. |
| Explicit snow and surface flux | `thermosoil_coef`, 1633–1725; `thermosoil_getdiff`, 2855–2861 | Evaluate the source three-layer connector at minimum numerical layer depth, current pressure, snow density and temperature. Preserve surface apparent capacity and flux. |
| Energy increment | `thermosoil_energy`, 2420–2462 | Multiply the surface temperature difference by the previous apparent capacity and use the previous upper soil material capacity to partition `surfheat_incr` and `coldcont_incr`. |

`prepare_factors(static)` precomputes fixed geometry, porosity, dry capacity,
and dry/saturated conductivity. Call it once before a long coupled scan and
pass the factors with `factors=...` on every source step. Live water remains
an input to both heat material quantities. If factors are omitted, the step
computes them itself. Recompute factors when changing the thermal grid, soil
class or `refSOC`. For differentiation through those static inputs, compute
the factors inside the differentiated function.

For warm soil, volumetric capacity is `C_dry + C_water * mc`. Conductivity is
`k_dry + K_e(mc / porosity) * (k_sat - k_dry)` with the source piecewise
Kersten factor and its positive-water saturation arm. The 32 water values
are a deterministic interpolation of 11 independent hydrology nodes, but
the 32 temperatures and 31 diffusion coefficient pairs retain distinct
depth-dependent histories. The module also accepts `HeatMaterialProposal`
for a complete positive active-column material pair and preserves the
source snow connector in that mode.

Only the full-cover PFT14 area participates in the heat solve. The original
two-slot boundary packet is maintained by broadcasting the active
temperature, material, affine coefficients, apparent capacity and flux into
the zero-area bare shadow. The two long-term humidity states are updated
separately. An asymmetric bare shadow can therefore have different
inactive thermal diagnostics from `compact_heat`, and an inactive shadow
that would independently cross the warm-profile guard is outside this
comparison. The physical active state, area-weighted diagnostics and
wetness memories are the equivalence targets. Frozen soil, nonzero snow
depth, multiple active PFTs and changing land cover require the corresponding
source branches and are outside this implementation.

## Coupled cost ablation

One year of consecutive 359.0-071.0 steps (1963, 365 days, 17,520 source
steps) was timed with JAX 0.10.1 x64 on local Windows CPU 22, one CPU thread.
Each variant used the original coupled water, exchange, energy and carbon
path and the same initial checkpoint. Compiles and warmups were excluded.
There were five interleaved forward repeats in each block.

| First block | Median wall s | Median process CPU s | Baseline speedup |
| --- | ---: | ---: | ---: |
| Original heat | 4.088 | 4.0625 | 1.000x |
| Cached exact trajectory material, live diffusion | 3.499 | 3.469 | 1.168x |
| Cached entire exact trajectory thermal result | 2.719 | 2.6875 | 1.504x |
| Analytic warm material, live original diffusion | 3.686 | 3.641 | 1.109x |

| Second block | Median wall s | Median process CPU s | Baseline speedup |
| --- | ---: | ---: | ---: |
| Original heat | 4.364 | 4.234 | 1.000x |
| Active-only original array kernels | 4.581 | 4.500 | 0.953x |
| Structured unrolled scalar-pair elimination | 4.017 | 3.969 | 1.086x |
| Structured scanned scalar-pair elimination | 3.144 | 3.0625 | 1.388x |

The material cache and full thermal cache replay results from the unchanged
original trajectory. They are cost bounds conditional on those inputs and
include cache-read overhead. They omit any proposed surrogate inference and
cannot support changed-parameter or changed-forcing trajectories. The
structured scan, which uses live water and live temperature, saves 28.0%
of original coupled wall time in its paired block; `daily.obs` differed
by at most 1.44e-12, daily temperature by 8.19e-12 K, final soil temperature
by 3.81e-12 K, final apparent capacity by 7.28e-11 and final apparent flux by
9.58e-12. The full frozen-result oracle saves 33.5% of its paired original
time; baseline differences between timing blocks reflect system load.

Three interleaved forward-mode JVP repeats used the same coupled year and
the joint unit direction in the four multiplicative physical parameters.
The scalar objective combines mean daily observations and final stores.

| Directional JVP | Median wall s | Median process CPU s | Baseline speedup |
| --- | ---: | ---: | ---: |
| Original heat | 22.516 | 22.016 | 1.000x |
| Cached exact trajectory material, live diffusion | 17.024 | 16.859 | 1.323x |
| Cached entire exact trajectory thermal result | 12.128 | 11.938 | 1.857x |
| Analytic warm material, live original diffusion | 23.230 | 22.813 | 0.969x |
| Structured scanned scalar-pair elimination | 12.995 | 12.828 | 1.733x |

The exact scan reduced wall time by 42.3% and CPU time by 41.7%. The
original objective tangent was 2.888616656644383 and the exact scan differed
by 3.44e-13; the six-observation tangent maximum difference was 2.28e-13.
The cached material and entire thermal-result tangents are conditional on
fixed thermal quantities and lack the corresponding physical derivative.
The full cache maximum observation tangent discrepancy was 1.31e-3.
Peak memory in this five-variant JVP process was 1935 MiB.

## Formal module verification

The synthetic unit tests cover two successive warm source steps, the
material proposal contract, independent long wetness memories when the
inactive shadow differs, a directional JVP and the zero-snow guard. The
three tests passed using ORCJAX Python 3.11 and JAX 0.10.1 x64
(`pytest -q -s -p no:cacheprovider tests/test_monthly_compact_heat_scan.py`,
38.45 s on final rerun). The module and test also passed Ruff.

Both real numeric packages were loaded with `compact_package.load` in
control mode, preserving the parameter readback, initial fast and slow
state, clock, annual native reset and forcing. The first 365 consecutive
days were used for each site. Site 359 began in 1963 at source clock 35040;
site 109 began in 2002 at source clock 718320. The paired coupled calls had
identical arguments and source order, with the only change being the heat
provider and its precomputed static factors. A single compiled executable
per mode was reused for both sites. Three warm paired timings used local
CPU 22 with `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`,
`MKL_NUM_THREADS=1`, `PJRT_NPROC=1` and `JAX_ENABLE_X64=true`.

| Forward result | 359 | 109 |
| --- | ---: | ---: |
| Original wall s | 4.1980 | 3.8808 |
| Scanned wall s | 2.8050 | 2.6330 |
| Original process CPU s | 4.09375 | 3.765625 |
| Scanned process CPU s | 2.7500 | 2.578125 |
| Wall speedup | 1.497x | 1.474x |
| Maximum absolute daily observation difference | 1.44e-12 | 2.12e-11 |
| Maximum absolute daily temperature difference (K) | 8.19e-12 | 5.74e-10 |
| Maximum absolute daily moisture difference | 2.48e-14 | 3.02e-11 |
| Maximum absolute daily energy residual difference | 1.05e-12 | 1.17e-12 |
| Maximum absolute daily carbon balance difference | 9.14e-13 | 5.97e-13 |
| Maximum absolute final temperature difference (K) | 3.81e-12 | 5.07e-11 |

All numeric leaves were finite. The root diagnostic at 109 had the largest
scaled discrepancy across every leaf, 2.06e-9, where fields are scaled by
`max(1, max(abs(control)))`. The final 109 volumetric capacity discrepancy
was 1.21e-5 against a maximum capacity of 1.19e6, reflecting the magnitude
of this field. Peak forward process working set was 945 MiB.

For the same two one-year coupled calls, differentiate in the four
multiplicative physical parameter scales evaluated at one. The objective
uses the year-mean daily observations indexed 0, 1, 4 and 5 and 0.1 times the
final observations indexed 2 and 3, with the six weights
`[1, 0.2, 0.1, 0.1, 1, 0.5]` in that order. The paired timed direction
is `[1, 1, 1, 1]`. The four individual coordinate directions were evaluated
with the same compiled executable on both sites.

| Directional JVP result | 359 | 109 |
| --- | ---: | ---: |
| Original wall s | 12.6651 | 11.8688 |
| Scanned wall s | 6.5369 | 6.4811 |
| Original process CPU s | 12.265625 | 11.3750 |
| Scanned process CPU s | 6.421875 | 6.265625 |
| Wall speedup | 1.937x | 1.831x |
| Joint source objective tangent | 2.888616656644383 | 0.17699362094404225 |
| Absolute joint objective tangent difference | 3.44e-13 | 1.29e-10 |
| Maximum absolute joint observation tangent difference | 2.27e-13 | 8.25e-11 |
| Maximum absolute individual objective tangent difference | 3.44e-13 | 1.45e-10 |
| Maximum absolute individual observation tangent difference | 2.27e-13 | 9.28e-11 |

The underlying source and scanned JVP evaluations were finite at all
tested directions. Peak formal JVP working set was 1481 MiB. These
directional derivatives validate the four physical parameter scales for
the tested source years. Multi-year reverse-mode gradients and future
branches are separate validation tasks.

The detailed evidence is under
`outputs/research/monthly_coarse_graining/compact_20261219/heatcost/`.
`capture_359_365.json` records the exact frozen-cache inputs and SHA256.
The ablation JSON files include commands, environment, code hashes,
timing order, field parity and time samples. `formal_forward_365.json`
records the actual case, initial state, weather, forcing, fixed physics
SHA, module and harness identities and every leaf of the forward comparison.
`formal_jvp_365.json` records each derivative, including the complete four
basis directions on both sites. Exact copies of the benchmark harnesses
are retained in the evidence `harness/` directory. Restore them to
`tmp/horizon_20261219/heatcost/` in the research checkout for reproduction
using their recorded commands. The ablation's disposable frozen-cache
pickle was removed after measurement; the capture script regenerates it
from the original checkpoint and forcing identity.

The exact warm source material can be evaluated directly using the 11
live water values and fixed factors. The source scanned diffusion keeps
distinct thermal memory at every depth while already attaining most of the
observed thermal cost-reduction potential. A learned correction to
physically meaningful thermal parameters would be a separate scientific
calibration task. Reducing the 32-level heat state would require separate
multi-year tests of deep-memory sensitivity.
