# Warm mineral USDA textures in the compact column

`compact_texture.check_domain(ctx, packet)` and
`initialize(ctx, packet, start, salinity, tide)` use the genuine native
checkpoint and driver context. `initialize` returns the existing
`compact_prepare.Site`, `Column`, and four physical parameter values.
`integrate(site, initial, params, days, remat=False, trace=False)` accepts
those packets and the existing `compact_driver.Days` forcing. With
`trace=False` the result is `(final, daily)`; with `trace=True` it is
`(final, (daily, half_hour_diagnostics))`, using the original result types
and trace field order. Use `jax.jit(checkify.checkify(...))` and throw the
returned error before publishing results.

The fixed admitted one-based USDA codes are 1 sand, 2 loamy sand,
3 sandy loam and 4 silt loam. The restart's `njsc` is checked against the
static source context when available. The same code is retained in
`site.heat.njsc` and selects the static water tables from the original JAX
physics. Numeric case format and `compact_package.load` stay compatible.

## Physical implementation and domain

The source table values are in
`fortran_source/ORCHIDEE/src_parameters/constantes_soil_var.f90`,
250–273 (Van Genuchten coefficients, residual and saturated contents,
conductivity and stress fraction), 285–294 (field capacity and wilting),
and 330–344 (thermal porosity, quartz and dry heat capacity).

| USDA code | Texture | MCR | MCS | MCW | MCF | KS, mm/day |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Sand | 0.045 | 0.43 | 0.0450 | 0.0493 | 7128.0 |
| 2 | Loamy sand | 0.057 | 0.41 | 0.0570 | 0.0710 | 3501.6 |
| 3 | Sandy loam | 0.065 | 0.41 | 0.0657 | 0.1218 | 1060.8 |
| 4 | Silt loam | 0.067 | 0.45 | 0.1039 | 0.2402 | 108.0 |

| Process | Source file and subroutine | Construction |
| --- | --- | --- |
| Root conductivity | `hydrol.f90`, `hydrol_main`, 1209–1227 | Original depth factor and source mineral KS for the actual `njsc`; PFT14 full-cover root and vegetation parameters. |
| Mineral CWRR tables | `hydrol.f90`, `hydrol_var_init`, 4150–4159 and 4172–4244 | `build_mineral_cwrr_tables` uses the selected MCR, MCS, nvan, avan and KS. |
| Active root firstcall | `hydrol.f90`, `hydrol_var_init`, 4097–4143 | Recompute roots from source PFT and active-depth inputs at initialization/annual firstcall. Texture-dependent stress and conductivity are separate source processes. |
| Liquid water, prognostic and virtual solves | `hydrol.f90`, `hydrol_soil`, 5899–5908, 5953–6114, 6316–6328, 6863–7174 | The existing validated `compact_water_scan.physical` uses live CWRR table endpoints and conductivity for the new texture. |
| Litter thresholds and wetness | `hydrol.f90`, `hydrol_var_init`, 4418–4508; `hydrol_soil`, 6414–6470 and 6793–6795 | Reuse the native JAX top-partial stencil with actual MCR, MCW and MCF and the original bare evaporation gate. |
| Moisture available for physiology | `hydrol.f90`, `hydrol_soil`, 6474–6562, 6565–6725 | Native layer, dynamic-root and water-stress diagnostics with actual `njsc`. |
| Thermal and carbon moisture | `hydrol.f90`, `hydrol_diag_soil`, 9199–9284; `sechiba.f90`, `sechiba_main`, 1093–1118 | Native soil-water aggregation and `shumdiag` with the same texture. |
| Heat material and recurrence | `thermosoil.f90`, `thermosoil_getdiff`, 2678–2740, 2810–2840; `thermosoil_cond_nopft`, 2155–2225; `thermosoil_coef`, 1518–1725 | Original scanned warm solver uses actual `njsc` for porosity, quartz and dry capacity. |
| Annual firstcall | `diffuco.f90`, `diffuco_main`, 470–622; HYDROL root and thermal source routines above | Ventilation from current biomass, texture-aware soil diagnostics and original restart thermal properties with unchanged affine coefficients. |

Source references to HYDROL, DIFFUCO, SECHIBA and THERMOSOIL are under
`fortran_source/ORCHIDEE/src_sechiba/`. The physical half-hour uses the
existing `compact_fast._half_hour` and its scanned heat and water providers,
with the same reverse-safe C3, energy, surface and daily carbon equations.
The new water boundary uses the original interception, evaporation split,
root extraction, bare-limit and balance helpers. Only the texture-bearing
calls and annual reset require the independent entry point. In particular,
the full-cover MODIS albedo branch does not consume the standalone
`litter_drysoil_frac` diagnostic. The thermal material parameters depend
on the original soil class, and the moisture diagnostics carry its
selected thresholds back into C3 and daily carbon.

The positive admission checks from `compact_prepare` remain in force,
including a full-cover mangrove PFT14 active mineral tile, 1800 s/86400 s
clock, dynamic-root and unit-free-drainage switches, a fully active root
column, no ponding/text tides/active peat/saturation/bedrock, no snow or
ice at restart, no imposed water table and the source interception and
canopy constants. The retained old thermosol profile must be strictly
above the source upper freezing transition; the scanned thermal solver
checks all new profiles and energy temperatures. Forcings must pass
`compact_driver` warm no-snow admission and every live step must pass the
original balances and plant validity guards. Texture 5–12, maps with more
than one active mineral tile, frozen branches, changing land cover and
other hydrology switches remain outside this admitted implementation.
No historical input was altered to make it resemble USDA2.

## Fixed spatial admission and reproducibility

The exact predetermined e8 sites are 185.0-097.0 (USDA1), 281.0-097.0
(USDA3), and 299.0-095.0 (USDA4). `compact_texture_cases.py` uses the
existing e8 source inspection, verifies the original selected-site and
checkpoint/deck hashes, and creates independent control bundles starting
with the 1962-12-31 native checkpoint at source clock 35040. The old
`spatial/admission-verified.json` retains its recorded exclusions for the
original class-2-only model. The new texture stage rechecks the source
context and passes the expanded physical gates. The 1961–1962 checkpoint
prehistory carries the recorded C108-era package source and is not a
training target. All future forcing comes from the original
`cruncep_twodeg_1963.nc`, 1964 and 1965 data and the ordinary compact
atmosphere preparation with source-clock, salinity and tide checks.

`compact_texture_cases` runs `bundle`, `weather`, and `export` separately
for each site. The staged context, weather and numeric reload are limited
to CPU20 in ORCJAX x64 with `PJRT_NPROC=1`, one OMP/BLAS thread and a
3.4 GiB peak working-set gate. The three bundle records contain the full
checkpoint, original and materialized deck, source context, texture and
parameter identities. Results are stored under
`outputs/research/monthly_coarse_graining/compact_20261219/texture/`.
The three process phases never rewrite the old cases or source captures.
Weather and numerical cases retain their ordinary format and exact
checksums, and each independent case export reloads and compares every
stored numeric field.

All three stages completed for the fixed stations, and the independent
numeric reload passed all 135 fields exactly for each 1095-day case. The
aggregate `manifest.json` rechecks every bundle, native checkpoint, deck,
numeric initial state, weather index and both copies of the atmosphere
hashes. The source clock moves from 35040 to 87600 over 1963–1965.

| Site | USDA | Bundle peak MiB | Weather peak MiB | Export peak MiB |
| --- | ---: | ---: | ---: | ---: |
| 185 | 1 | 3221.2 | 3225.2 | 3231.4 |
| 281 | 3 | 3221.4 | 3224.5 | 3232.3 |
| 299 | 4 | 3221.4 | 3227.0 | 3232.6 |

The synthetic tests checked valid and invalid texture codes, source CWRR
table endpoints, saturated KS and distinct root-conductivity factors,
exact original USDA2 configuration equality, the four source litter
threshold packets and the original generic HYDROL tile and virtual solve
against the scanned water solve for all four classes. Three tests passed
in 53.26 s (peak 655 MiB). After strengthening the litter comparison to
call `hydrol_litter_top_diagnostics` directly, that test passed again in
38.42 s (peak 443 MiB). The final warm restart gate also passed during
all three numeric case exports. Ruff lint and formatting checks passed.
Commands and identities are recorded in `unit-tests.json` and `harness/`.

The compact texture module, cases script and comparison script are
independent additions to the research checkout. The main-tree graph was
stale relative to the research checkout and lacked these research paths.
Source verification used actual checkout `hydrol.py` 6238–6405,
7375–7628, 7696–7779, 7782–7909, 9267–9356 and 12244–12266 together with
the compact modules and cited Fortran routines. The numeric package
records include their exact source hashes and the fixed underlying JAX
physics tree `6219279e75803ed1d36847771e56e18689a55001`.

### Current validation boundary

The current stopping point is the successful fixed three-station numeric
case export and the synthetic source checks. The API and numeric packages
are available for subsequent live coupled work. The additional comparison
harness is in `compact_texture_compare.py`. It supports the following
commands from the research checkout (use the same ORCJAX CPU20 x64 setup):

```powershell
conda run -n ORCJAX python -m research.monthly_coarse_graining.compact_texture_compare forward --base E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/compact_20261219 --days 367
conda run -n ORCJAX python -m research.monthly_coarse_graining.compact_texture_compare jvp --base E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/compact_20261219 --days 367
conda run -n ORCJAX python -m research.monthly_coarse_graining.compact_texture_compare frames --base E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/compact_20261219
```

These pending calculations cover the USDA2 daily comparison against the
original compact physical driver across an annual switch and four
physical-parameter JVP directions at 109 and 359. They also cover original
C3 exchange, native generic HYDROL water, and native THERMOSOIL
comparisons on live first-day half-hour frames at 185, 281 and 299. No
live coupled integration, AD, original driver trajectories, or real-frame
reference comparisons were launched during this case-preparation stage.
Their validation remains open. The numerical cases alone establish the
restart, configuration and forcing admission, not trajectory equivalence
or training suitability.
