# Compact PFT14 half-hour water boundary

`compact_water.py` implements the research column on the warm single-active-tile branch of the physical delivery. `build_config(dz_mm, zz_mm, dh_mm)` constructs the site grid and native mineral tables outside the scan. `step(config, state, exchange, proposal=None)` works on scalar half-hour exchanges and the column's own carry, with profile leaves of length 11. A 13-element physical proposal selects `water_ledger.settle` with `exact_floor=True` and `ok_freeze_cwrr=True`.

| Carry | Units and meaning |
|---|---|
| `soil.mc`, `soil.roots`, `soil.us` | Nodal volumetric water fraction, normalized dynamic roots, and uptake factors |
| `store` | Canopy intercepted water, mm |
| `limit` | Previous grid/tile bare-soil evaporation beta |
| `ae` | Previous actual signed tile evaporation, mm per half-hour |

The exchange leaves are `rain`, `wet`, `bare`, `transpir`, `potential` and corrected Penman `penman` in mm per half-hour, plus current fractional `veget` and `lai`. The water outputs include live canopy ground supply, intercepted rainfall, actual tile bare evaporation and root sinks, actual transpiration, runoff, drainage, new `humrel` and `growth`, litter water in mm, relative wet litter, thermal `mc_layh`, `mcl_layh`, integrated `soilmoist` in mm, `shumdiag`, `shumdiag_perma`, the normal solve's low-water flag, feasibility, virtual evaporation budget, and both soil and canopy balance residuals. The grid `soilmoist` is the `tmc_layh` input to THERMOSOIL. The native PFT moisture bridge broadcasts this integrated quantity to all PFTs and uses total MC for both PFT nodal versions; the active PFT is the entire cell here.

The implementation assumes land fraction and tile/PFT area 1, single active PFT14 tile 4, mineral texture 2, 2 m and 11 nodes, warm unfrozen soil, no ponding, snow, flooding, tides, irrigation, active water-table forcing, or runoff reinfiltration, and free drainage. Both captured decks use `SECHIBA_QSINT=0.1`, PFT14 throughfall 30%, `HYDROL_HUMCSTE__00014=0.8`, dynamic roots, old water stress, `DO_RSOIL=FALSE`, and `OK_FREEZE_CWRR=TRUE`. The configuration switch remains true because it changes saturation routing independently of actual ice. The native infiltration's temperature gate tests for temperatures below 273.15 K. The recorded warm-domain temperature profiles have minima 293.96 and 295.67 K and no ice, so the neutral warm temperature sentinel yields the exercised gate.

## Physical provenance

All hydrology subroutines below are in `fortran_source/ORCHIDEE/src_sechiba/hydrol.f90`. The JAX kernels are in `jax_orchidee/sechiba/hydrol.py`.

| Process | Fortran procedure and lines | Compact computation |
|---|---|---|
| Interception and ground supply | `hydrol_canop` 4992–5117 | Single-tree source arithmetic, including signed wet evaporation and capacity overflow |
| Tile split and roots | `hydrol_split_soil` 8603–8925 | Active-tile reduction with prior `ae`, beta and bare-fraction gates; current transpiration allocated using live `us` |
| Root hydraulic conductivity | `hydrol_vegupd` 1219–1223 | Native `_hydrol_vegupd_kfact_root_jit` with paper parameters |
| Surface, infiltration and tridiagonal solve | `hydrol_soil` 5800–6114; `hydrol_soil_infilt` 7432–7590; `hydrol_soil_coef` 8248–8312; `hydrol_soil_setup` 8480–8568 | Native `hydrol_soil_tile_explicit_step` with the one actual tile and source freeze-routing switch |
| Post-solve residual and liquid | `hydrol_soil` 6300–6328; `hydrol_soil_smooth_under_mcr` 7663–7746 | Native residual smoothing and liquid reconstruction; proposal branch uses ledger exact-floor arithmetic |
| Litter, integrated layers, stress and roots | `hydrol_soil` 6414–6741 | Native litter stencil and diagnostic kernels with a single active tree; retain old root support when no candidate is positive |
| Virtual evaporation and next beta | `hydrol_soil` 6863–7174 | Native alternate residual solve or physical proposal's current virtual budget; native beta gates and sequential litter stencil |
| Thermal and vegetation outputs | `hydrol_diag_soil` 9089–9284; `sechiba.f90` `sechiba_main` 1093–1118 | Native grid moisture, stress and permafrost diagnostic kernels |

Both settlement branches use the current live canopy and soil carry. The physical branch invokes the original normal and virtual solve kernels on the active tile. In the proposal branch the physical 13 channels retain the original ledger representation and the virtual budget is reconstructed from the last channel times positive potential, followed by the exact diagnostic stencil and beta gate. The virtual budget affects the next evaporation limit only. Ground water less actual tile evaporation and transpiration, runoff, and drainage closes the soil balance. Canopy storage has its own residual.

## Conditional replay

The frozen source archives are `outputs/research/monthly_coarse_graining/annual_horizon_20261219/109-boundary` (2002, 17,520 half-hours) and `outputs/research/monthly_coarse_graining/stages_20261218/359-boundary` (1963, 336 half-hours). The evidence directory is `outputs/research/monthly_coarse_graining/compact_20261219/water/` under the main workspace. `replay.py` verifies file hashes, source-tree identity, the 42-field exact readout, complete clock transitions, source water balance and branch assumptions. The script compares independent one-step inlet resets and a scan carrying its own soil, roots, uptake, canopy store, limit and previous AE continuously across all archived days. Only the six observed exchanges and two current vegetation inputs condition both runs. The physical proposal replay additionally supplies the encoded labels from each source solve. The initial AE is zero in these replays because both source first beta and bare fraction are greater than `1e-8`, making the first actual split independent of prior AE. All later AE is either derived from source predecessor for one-step validation or carried by the scan for the chronological test.

Maximum absolute discrepancies against source for the chronological conditional runs are as follows. The proposal virtual budget is compared on its encoded positive-potential domain.

| Quantity | 109 native | 109 proposals | 359 native | 359 proposals |
|---|---:|---:|---:|---:|
| MC fraction | 8.95e-14 | 2.95e-12 | 3.64e-14 | 1.05e-15 |
| Root weights | 2.06e-9 | 1.69e-8 | 0 | 0 |
| Humrel | 7.05e-13 | 1.58e-12 | 0 | 0 |
| Growth stress | 6.92e-13 | 1.26e-12 | 0 | 0 |
| Actual root sink, mm | 2.16e-11 | 9.29e-11 | 0 | 0 |
| Bare limit | 2.94e-8 | 1.11e-16 | 3.59e-13 | 6.94e-18 |
| Runoff, mm | 4.75e-15 | 1.11e-16 | 4.33e-15 | 1.11e-16 |
| Drainage, mm | 1.45e-12 | 0 | 8.53e-13 | 0 |
| Integrated thermal soilmoist, mm | 1.05e-11 | 6.99e-11 | 3.13e-12 | 3.98e-13 |
| Virtual budget, mm | 1.42e-13 | 5.55e-17 | 2.27e-13 | 5.55e-17 |
| Per-step soil balance residual, mm | 1.01e-13 | 1.01e-14 | 1.57e-13 | 1.39e-14 |
| Sum of signed soil balance residuals, mm | 1.43e-10 | 3.63e-11 | -7.62e-15 | 2.35e-13 |

All four runs have zero discrepancies in low-water, feasible/infeasible, zero-beta and root-support gates. Native 109 one-step MC discrepancy is at most 7.77e-14 and proposal 109 one-step MC at most 1.60e-14. Native beta differs by at most 9.57e-10 in 109 one-step evaluation. The native annual virtual budget discrepancy is at roundoff scale and division by very small positive potential amplifies the beta error. Dynamic-root weights in the dry source episodes amplify small moisture differences during normalization, with much smaller differences in the resulting uptake factors, no root support changes, and continuous soil closure. The encoded original proposal closes the control trajectory to the reported tolerances. These are conditional hydrology controls using the observed current exchanges, and the proposal replay uses labels from the original physical solve. A fully coupled meteorological run with a live energy/canopy state and predicted proposals is a separate validation.

The exact source digests, code and replay-script hashes, command, runtime identity, maxima and locations, cumulative error, branch counts, and timings are retained in `native_109_full.json`, `native_359_full.json`, `proposals_109_full.json`, and `proposals_359_full.json`. The CPU runs used ORCJAX, JAX 0.10.1 x64, CPU16 affinity, `PJRT_NPROC=1`, and single-thread BLAS/OpenMP. The highest process peak RSS was 911 MiB. The one-step and chronological scans shared a single 48-step compiled executable per case, with only the comparison mode varying and state carried across day calls.

`tests/test_monthly_compact_water.py` passes all three tests covering previous-AE split gates, canopy and soil conservation through the JIT-compiled scan, and finite proposal gradients through the next beta and thermal moisture outputs. Ruff checks and formatting pass.
