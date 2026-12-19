# Daily vectorized native PFT14 canopy

`daily_canopy.evaluate(site, plant, air, inundation, humrel, qsurf)` takes a
compact static `Site`, a single daily `CompactCarbonState`, an `Atmosphere`
containing 48 consecutive half-hours, the current scalar inundation control,
and 48 step-entry soil water availability and surface specific humidity
values. It returns three `(48,)` arrays in a `DailyCanopy` packet:

- `gpp` in g C m⁻² of mesh area per 1800 s source interval.
- `gsmean`, the native `gstot` assignment to `gsmean` for CO₂ conductance
  before the resistance calculation and subsequent conversion to m s⁻¹.
- `assimilate`, the exact native activity mask.

The day-level state supplies LAI, vegetated fraction, growth temperature and
Vcmax. The static site provides the maximum PFT14 fraction, salinity,
photosynthetic parameters including Arjv, optical lookup table and source
step length. The four atmospheric arrays used here are downward shortwave
radiation (`swdown`), near-surface air temperature (`temp_air`), air pressure
(`pb`, hPa) and canopy CO₂ (`ccanopy`). The two dynamic arrays are the
dimensionless root-zone water availability `humrel` and the entry surface
specific humidity `qsurf` (kg kg⁻¹). A caller must supply both at each
half-hour's entry. The canopy has no cross-day or within-day recurrent state.
It can be evaluated on predicted entries or, for conditional source
validation, archived entries.

## Physical source

All Fortran ranges refer to `diffuco_trans_co2` in
`fortran_source/ORCHIDEE/src_sechiba/diffuco.f90`. JAX ranges refer to
`jax_orchidee/sechiba/diffuco.py` at the physical tree listed below.

| Process | Fortran lines | JAX implementation |
| --- | --- | --- |
| Canopy activity and water limitation | 2338–2406 | `diffuco_trans_co2_activity`, 2319–2395 |
| Air-temperature saturation humidity and vapour pressure deficit | 2266–2276, 2427–2497 | `diffuco_trans_co2_qsatt_explicit`, 4297 onward; `diffuco_vpd_boundary_conductance`, 2470–2532 |
| Photosynthetic temperature responses | 2427–2497 | `diffuco_photo_temperature_response`, 2562–2670 |
| Canopy radiative and biochemical integration | 2503–2832 | `diffuco_c3_canopy_layer_integrals`, 2809–2975, all 20 source layers |
| PFT14 salinity and inundation controls and GPP conversion | 2834–2844, 2896–2897 | `pft14_gpp_from_assimilation`, 1638–1662 |
| Canopy stomatal conductance output | 2884–2885 | `diffuco_trans_co2_outputs_from_fvcb`, 2978–3126, native `gstot` assignment |
| Resistance and transpiration | 2915–2969 | Downstream of the two requested outputs, `diffuco_trans_co2_outputs_from_fvcb`, 2978–3126, and resistance helpers, 3129–3375 |

The same native layer arithmetic, temperature and water response functions
are evaluated at every source interval. Salinity and inundation multiply
`assimtot` in the GPP output. The source `gsmean` records `gstot` before the
resistance and conversion calculations. Neither output depends on the
canopy wet-store ratio, aerodynamic drag or bare evaporation limit in this
source branch. These quantities enter other exchange outputs. The wet-store
arguments to the reused activity function are zero because its requested
activity and water-limitation outputs are independent of those arguments.

The compact domain is a single active non-crop PFT14 within the established
warm C3 configuration. `ok_laidev=False` selects its native LAI gate. The
code operates on the exact source activity gates, including light, water
supply, LAI, vegetation fractions and growth-temperature limits. Outputs
are zero when the gate is closed. The vectorized calculation substitutes
finite working operands for dormant layer arithmetic only on these masked
rows. This prevents undefined reverse derivatives through the square root
at zero electron transport in dry darkness. The selected native layer mask
and output gate remain in force. Supplying input state outside the compact
PFT14 domain would require the corresponding source branches.

## Conditional source validation

The validation CLI compares native outputs on two verified boundary days
each from sites 109 and 359, and on three days (7, 83 and 257) from the
first annual horizon of site 109. The three annual days include water
availability equal to zero under both daylight and darkness. Day 83 is
inactive throughout, with exactly zero outputs and derivatives. Captured
entry plant fields are checked constant within each day. The packaged
forcing fields and fixed site controls are checked against the capture.
The annual stage archive provides recorded GPP and full exchange inputs.
Its conductance reference is the original `compact_safe_c3.exchange`
evaluated at those archived entries. The verified two-day boundaries
provide both recorded GPP and recorded `gsmean` and activity masks.

All 336 half-hour evaluations passed the conditional output checks. The
four boundary activity masks agree exactly. Across the seven days, the
directional derivatives of both outputs are compared with the native
scalar exchange for perturbations to Vcmax, Arjv, salinity, inundation, LAI,
vegetated fraction, growth temperature, `humrel` and `qsurf`. The reverse
derivative of the summed two-output diagnostic contracts to the same
directional derivative. That scalar sum is solely an AD check.

| Quantity | Maximum absolute discrepancy |
| --- | ---: |
| Recorded GPP (336 intervals) | 3.36e-15 |
| Recorded `gsmean` (192 intervals) | 5.75e-15 |
| GPP vs full safe exchange (336 intervals) | 1.85e-15 |
| `gsmean` vs full safe exchange (336 intervals) | 3.12e-15 |
| Output directional JVP vs full safe exchange | 2.04e-17 |
| Reverse directional contraction vs forward JVP | 1.06e-15 |

The recorded and full-exchange forward tolerances are `rtol=1e-11`,
`atol=1e-12`. The directional and contraction checks use `rtol=1e-9`,
`atol=1e-10`. The seven days have finite gradients, including the inactive
day. `tests/test_monthly_daily_canopy.py` additionally checks a mixture of
wet, dry, dark and light intervals with independent wet store, drag and
bare evaporation-limit values, and differentiates a vmapped batch with
an entirely dry day. These are conditional one-day outputs and local AD
checks. Coupled state trajectory prediction, accumulated annual errors
and whole-model parameter gradients require separate validation.

## Reproduction and evidence

The validation used research checkout HEAD
`612b87553fd0c37c7882127bc81e94cf8d04b5c9`, physical `jax_orchidee` tree
`6219279e75803ed1d36847771e56e18689a55001`, local Windows ORCJAX Python,
JAX 0.10.1 x64, `PJRT_NPROC=1` and CPU affinity `[12]`.
Measured peak working set was 692.55 MiB. Package provenance, capture
hashes, exact source clocks, module path and per-day errors are in
`outputs/research/monthly_coarse_graining/compact_20261219/day-canopy/run.json`
under the canonical project root. Its SHA-256 is
`4498648ffd8e9afb91b29b6081423c21c65b72cc790c6ec1be69e001c0e516e6`.
The `daily_canopy.py` revision used in this validation has SHA-256
`ee8120e0d2ce4700f21161e8cc39f5239a137b80ed85720071173b26a46e1185`.

Run from the research checkout with a fresh output directory:

```powershell
$env:PJRT_NPROC='1'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.daily_canopy --root 'E:/ORCHIDEE-MAN-JAX' --output 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/compact_20261219/day-canopy-replay' --cpu 12
```
