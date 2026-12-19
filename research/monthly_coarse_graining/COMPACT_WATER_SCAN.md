# Structured warm active-mineral water solve

`compact_water_scan.physical` is a drop-in implementation of the warm,
active mineral HYDROL boundary used by the compact PFT14 physical model.
It consumes the live water state, canopy exchange and the root extraction
vector and returns the original seven-element physical water packet. The
parent `compact_water` step supplies soil-moisture and bare evaporation
limit diagnostics, the admitted input domain and the coupled half-hour
clock. The accepted warm paper branch has one active mineral tile, zero
ice, unit free drainage, 1800 s source steps and 11 hydrology nodes in a 2 m
column. Other soil, ice, ponding, crop or drainage branches require their
corresponding source algorithms.

## Source construction

All hydrology references below refer to
`fortran_source/ORCHIDEE/src_sechiba/hydrol.f90`. The scheme uses the
original `w_time=1` setting in
`fortran_source/ORCHIDEE/src_parameters/constantes_soil_var.f90:350`.

| Process | Fortran source | JAX construction |
| --- | --- | --- |
| Surface partition | `hydrol_soil`, 5800–5847 | Native surface water setup gives the live infiltration and top extraction fluxes. |
| Infiltration | `hydrol_soil_infilt`, 7432–7590 | Fill the top storage first. If it strictly exceeds incoming flux, deeper moisture stays unchanged. Otherwise calculate deeper node rates and advance remaining time and accepted water in source order. |
| Mineral hydraulic coefficients | `hydrol_soil_coef`, 8248–8280 | Preserve the original frozen-coordinate calculation and integer-bin selection, choose table coefficients by depth and apply the existing root conductivity factors. |
| Implicit equation assembly | `hydrol_soil_setup`, 8480–8568 | Assemble the scalar vertical system using pairwise interface diffusivities and the original top and bottom boundaries. |
| Tridiagonal solve | `hydrol_soil_tridiag`, 8147–8198 | Advance beta, gamma and provisional moisture from top to bottom, followed by backward substitution. Both recurrences use `lax.scan`. |
| Drainage and saturation routing | `hydrol_soil`, 5953–6114 | Preserve source water integral, drainage correction and excess saturation routing. |
| Residual smoothing | `hydrol_soil_smooth_under_mcr`, 7623–7770 | Reuse native smoothing whenever any node touches or crosses residual moisture. |
| Virtual evaporation solve | `hydrol_soil`, 6863–7174 | Recompute liquid and hydraulic coefficients from the settled column, solve with potential extraction and zero root sink, and retry with the residual-moisture top boundary when required. |

The strict infiltration shortcut preserves the source branch at equality,
including its derivative. The residual-smoothing shortcut applies only
when every node is strictly above residual moisture. The original
`_frozen_cwrr_coordinates` staged calculation is retained, including the
floating-point assignment boundaries used before integer conversion.
`mcr`, `mcs` and the saturated conductivity are read from the existing
configuration table endpoints. Liquid-water reconstruction, total-column
water integral, drainage adjustment and residual-moisture smoothing remain
native JAX helpers. Both prognostic and virtual solves use the current
state, with no archive lookup or learned correction.

## Evidence

The screen exercised 2,048 consecutive source water packets from the 109
warm site in a sequential compiled scan. Each recurrence was warmed up
before five alternating-order paired repeats. The recorded inlet states
and fluxes were held fixed for this local timing. The top-only gate was
selected on 17,191 of the 17,520 recorded water steps in the full year
(98.12%). Across the representative archived input frames, the structured
implementation differed by at most 9.65e-14 in nodal moisture and
2.47e-12 in the aggregate virtual and drainage outputs. The under-residual
flag agreed exactly.

| Local column variant | Median wall s | Median process CPU s |
| --- | ---: | ---: |
| Native | 0.17844 | 0.171875 |
| Scan, unroll 1 | 0.04767 | 0.046875 |
| Scan, unroll 4 | 0.05755 | 0.062500 |
| Fully unrolled recurrence | 0.06626 | 0.062500 |

The single-iteration scan was selected for the full live coupled runs.
The same physical checkpoint, forcing, parameter readback and original
coupled scan were loaded using `compact_package.load(..., learned=False)`.
Each candidate compiled call substitutes only the physical water
operator during tracing. These are independent compiled executions using
identical initial state and forcing, with all live feedback preserved.
Site 109 uses 365 consecutive days from 2002 (start clock 718320), and
359 uses 365 days from 1963 (start clock 35040).

| Coupled forward (365 days) | 109 | 359 |
| --- | ---: | ---: |
| Original median wall s | 3.7283 | 3.4811 |
| Structured median wall s | 2.4072 | 2.1684 |
| Original median CPU s | 3.593750 | 3.359375 |
| Structured median CPU s | 2.328125 | 2.109375 |
| Wall reduction | 35.4% | 37.7% |
| CPU reduction | 35.2% | 37.2% |
| Maximum absolute daily observation difference | 1.52e-10 | 8.80e-13 |
| GPP-zero branch mismatches | 0 | 0 |

All compared daily and final numeric leaves are finite and satisfy
`atol=1e-8, rtol=1e-10`; discrete leaves agree exactly. The timings use
five paired, alternating-order forward repeats after compilation and
warmup, with the original unoptimized coupled heat implementation in both
arms. All measurements use local Windows CPU 20 pinned to a single logical
core, ORCJAX Python 3.11, JAX x64 on CPU, `PJRT_NPROC=1` and one thread
for OMP, OpenBLAS and MKL. Peak forward process working set was 895 MiB.

The directional JVP checks differentiate all six daily observations with
respect to each of the four physical parameter multipliers evaluated at
one, using an independent compiled executable shared across the four
basis directions. Each row below reports the median of four direction
calls (one measured call for each direction). The annual mean derivatives
are derived from the complete daily derivative arrays.

| Coupled directional JVP (365 days) | 109 | 359 |
| --- | ---: | ---: |
| Original median wall s | 10.4048 | 9.5282 |
| Structured median wall s | 6.5260 | 5.6203 |
| Original median CPU s | 10.023438 | 9.234375 |
| Structured median CPU s | 6.367188 | 5.453125 |
| Maximum absolute primal observation difference | 7.37e-11 | 1.97e-12 |
| Maximum absolute daily derivative difference | 2.38e-8 | 5.42e-11 |
| Maximum absolute annual mean derivative difference | 6.66e-11 | 2.81e-13 |

Both sites passed every daily derivative comparison with
`atol=1e-8, rtol=1e-7` and all mean derivative comparisons with
`atol=1e-9, rtol=1e-8`; all derivatives were finite. The peak annual JVP
process working set was 1497 MiB.

An isolated scalar reverse-mode local objective involving runoff,
drainage, storage, virtual water and nodal moisture exhibited a maximum
inlet-moisture gradient discrepancy of 4.31e-4 at the largest rainfall
step of the 109 source archive (index 13609, source clock 731930). At
that step two entering nodes were exactly at residual moisture. The
same input tested against the full continuous water-output Jacobian gave
maximum discrepancy 3.84e-12. Intermediate parameterization, infiltration,
implicit equation and normal-solve values and Jacobians agreed to
approximately 1.50e-13 or better. This exposes sensitivity to floating
arithmetic and compilation context at a physical constraint and limits
claims of exact gradient equivalence for arbitrary objectives and
boundary states. The full coupled annual JVPs above preserve propagated
physical-parameter sensitivities at the tested initial states and forcing.

The four formal tests cover the scalar tridiagonal value and directional
JVP, dry/wet/saturated/residual synthetic equilibria, every CWRR table
boundary and both adjacent representable values, and the source derivative
at the top infiltration capacity tie. All four passed in 45.85 s on the
formatted implementation (peak 552 MiB). Ruff lint and format checks
passed.

The coupled ablation records are under
`outputs/research/monthly_coarse_graining/compact_20261219/waterscan/`.
The per-site JSON files include source and environment identities,
initial/forcing hashes and clock, field parity, and all original timing
samples. The accompanying NPZ files retain the six daily observations,
selected water-state diagnostics and the full four-direction daily
sensitivities. `screen.json` holds the initial local timing. The exact
screening scripts and pre-format candidate are archived in `harness/`.
The candidate used for these forward and annual JVP results had SHA256
`bdeef665e0f8824263d2cddca8db4a710822660ac16cc1d13a818660c34a21c5`.
Ruff formatting produced the final SHA256
`a0bbc3f02f7f484c2dc1aff9a26f75aa1adfceb6ebf1b35806f3bf2835c64871`
and identical attribute-free Python AST SHA256
`9b964d3e08f4a2e8fcd9ace91d0362212390eacb92cdebbf50a5c4eee3ddbd3c`.
`source_format.json` records this comparison, and `unit_test.json`
records the tests against the formatted module. The coupled worktree
was on `research/efficient-differentiable-hybrid`, starting Git SHA
`612b87553fd0c37c7882127bc81e94cf8d04b5c9`. The harness computes module
hashes before and after the run and verifies that the original case and
fixed physics identities still match. Copy the archived harness files to
`tmp/horizon_20261219/waterscan/` in that checkout to reproduce the
recorded commands in ORCJAX.

An additional seven-day rematerialized reverse-mode comparison on site
109 used the final formatted implementation. Its scalar objective is the
sum of daily observations with weights `[1, 1, 0.5, 0.5, -0.25, -0.25]`.
The objective gap was 2.56e-13, maximum daily observation gap 2.19e-13,
and maximum gradient difference across all four physical parameter
multipliers was 2.69e-12. All gradients were finite and passed
`atol=1e-9, rtol=1e-8`. The one-time lowering and compilation durations
were 56.2 s and 135.3 s for the native solve versus 43.3 s and 88.8 s
for the structured solve. Peak memory was 2098 MiB. The detailed
result and exact objective gradients are stored in `109-7-vjp.json`.
This confirms local coupled reverse gradients for the tested seven days.
Full-year reverse-mode gradients were not evaluated in this water-only
ablation.
