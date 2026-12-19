# Warm PFT14 canopy to transpiration bridge

This module connects the native 20-layer C3 calculation to the original
transpiration beta and energy exchange using explicit physical boundaries.
The domain matches the compact physical PFT14 column, with one full-cover
natural active PFT, `OK_LAIdev=False`, 1800-second steps, no snow or floodplain
evaporation before DIFFUCO_COMB, and the existing site parameterization.
The local combination retains the native warm-dew and frost reset even when
frost is outside the admitted training trajectories.

## Physical interface

`evaluate(site, plant, air, inundation, humrel, qsurf)` accepts the same
arguments as `daily_canopy.evaluate`. The day has 48 inlet values of
`humrel`, `qsurf`, and atmospheric forcing, with one entering daily plant
state. Outputs are 48-element vectors of native signed `gpp` (g C m^-2 per
half-hour), `gsmean`, Boolean `assimilate`, and `resistance`, `rveget`,
`rstruct` (s m^-1). The old `humrel` and `qsurf` precede HYDROL and ENERBIL,
respectively, in the current half-hour. Neither is the later diagnostic of
the same interval.

The original `diffuco_trans_co2_activity` is evaluated with the actual
inputs. A single call to `diffuco_trans_co2_c3_pft_explicit` calculates all
20 source layers and the original conductance conversion. Its working
operands are protected solely on inactive rows so the dormant layers and
reciprocals remain finite in differentiation. The true activity gate and
source initialization values are then applied. The C3 calculation does
not require interception, drag or energy balance for these output fields.
The internal source beta outputs from the dummy unconsumed boundary fields
are not used. The source functions and line spans are
`diffuco.f90::diffuco_trans_co2` 2338–2407 (activity), 2427–2497 (temperature
and vapor-pressure), 2503–2872 (20 optical layers), 2834–2844 (salinity and
inundation), 2884–2897 (GPP and gsmean), 2915–2931 (resistance). Their JAX
implementation is `jax_orchidee/sechiba/diffuco.py` 2319–2400, 2809–2976,
2978–3126 and 3129–3370.

The original resistance includes the leaf-top conductance and structural
floor. In the active branch

\[
k=0.0244\,(T/273.15)(1013/p_b)\,1.6,\quad
g_{\mathrm{top}}=k\,g_{\mathrm{leaf,top}}\,\mathrm{laitab}[\mathrm{ilai}],
\quad g_{\mathrm{tot}}=k\,\mathrm{gstot},
\]
\[
r_v=1/g_{\mathrm{top}},\quad r_s=\max(1/g_{\mathrm{tot}}-r_v,10^{-8}),
\quad R=r_v+r_s.
\]

The LAI upper-bound index is the original source canopy layer count. The
inactive branch returns `rveget=UNDEF_SECHIBA=1e20`, `rstruct=rstruct_const`,
and zero GPP/gsmean. Use the activity bit for transpiration even if the
resistance sentinel is large but finite.

`boundary_from_state(site, plant, air, humrel, temp_sol_old, store_in,
previous_rstruct, speed_drag, evap_bare_lim, energy_exchange)` returns the
seven-field `TranspirationBoundary`. Dynamic values are 48-element vectors.
`temp_sol_old` is Kelvin, `store_in` mm, `previous_rstruct` s m^-1,
`speed_drag` m s^-1, `evap_bare_lim` dimensionless, and
`energy_exchange` mm per source interval before the frost factor. The
function uses the original air density (forcing pressure and temperature),
`qsintmax = interception_capacity * veget * lai`, and original old-surface
saturation humidity. Its source equations are
`diffuco.f90::diffuco_inter` 1477–1535 and `diffuco.py::diffuco_inter_explicit`
3799–3825, expressed once for the natural column with the common product
\(D=\max(\mathrm{min\_wind},\mathrm{wind})\,q_{\mathrm{cdrag}}\).
The wet fraction is `max(0, store_in/qsintmax)` when the capacity is above
the source `MIN_SECHIBA`. The source does not upper-clip that ratio. The
wet evaporation estimate uses the passing **old** `rstruct`, and the
source storage-limited wet beta and `vbeta23` transfer preserve the exact
positive-estimate, storage-ratio and `humrel >= MIN_SECHIBA` predicates.

`transpiration(site, plant, air, humrel, canopy, boundary)` computes the
original `diffuco_trans_co2` 2935–2969 natural-PFT equations

\[
C=1/(1+D\,rveg\_pft\,R),\qquad
\beta_{3,\mathrm{pre}}=v_{\max}(1-z)C+\min(\beta_{23},v_{\max}zC)
\]

only when assimilating and `humrel >= MIN_SECHIBA`. Potential beta is
`max(0, vmax*C)` in the assimilating branch. The source
`diffuco_bare_cwrr_beta` (Fortran `diffuco_bare` 1670–1685) computes
`vbeta4=min(evap_bare_lim, 1-(vbeta2+vbeta3))` for this one active slot.
The original `diffuco_comb_explicit` (Fortran `diffuco_comb` 3126–3267)
then clears transpiration in supersaturated air (`qsatt_old < qair`),
sets warm-dew interception or frost betas, and resets all evaporation
betas when their total is below `1e-8`. Potential transpiration retains
its source pre-combination beta. The final ENERBIL `enerbil_evapveg`
1807–1833 source calculation is

\[
X=1800(1-\beta_1)(q_{\mathrm{sat,new}}-q_{\mathrm{air,new}})\rho D,
\qquad E_T=X\beta_3 .
\]

The supplied `energy_exchange` is the quantity in this expression before
multiplication by `1-vbeta1`. Output `xxtemp` is \(X\). The returned
`transpir`, `transpot`, `wet`, `bare` are signed mm per half-hour, and the
remaining output fields expose the actual betas, canopy resistance factor
and warm-dew/frost masks. The source bare and wet betas are necessary for
the total-beta reset. A resistance and energy factor alone do not determine
transpiration in wet or dew states.

## Recovering boundary labels from an existing trajectory

The helper `recover_aero_energy(site, plant, air, qsurf, initial_surface,
initial_temp_sol, temp_sol)` consumes the entrance surface state and
temperature and the recorded 48 exit temperatures (`temp_sol`), entrance
surface humidity and atmosphere. It scans only source AERO and CONDVEG,
returning the next surface state and vectors `speed_drag`, `qsatt`,
`qsol_sat_new`, `qair_new`, `energy_exchange`. It requires `checkify` under
JIT because the original `compact_surface_step` is checked. Its fixed
height comes from the initial plant, and `compact_carbon.carbon_step`
215 explicitly carries `state.height` unchanged. Original AERO uses
`dim2_driver.f90` 1011–1020, 1144–1180 and `diffuco.f90::diffuco_aero`
940–1144; the source roughness update is
`condveg.f90::condveg_z0cdrag_dyn` 1519–1720. AERO uses the actual current
wind correction, previous roughness, old surface temperature and humidity.
This recovers the observed drag without needing a teacher water/heat solve.

At the energy boundary `enerbil_begin` 780–832 computes saturation and its
derivative at the old surface state. `enerbil_surftemp` 1197 applies the
linear increment `qsol_sat_new = qsol_sat + pdqsold*dtheta/CP_AIR`, where
stored exit temperatures provide `dtheta = CP_AIR*T_new - CP_AIR*T_old`
to floating-point rounding. Evaluating the nonlinear saturation table
directly at the exit temperature would change that source equation.
The non-relax DIM2 coefficients PEQ_A=0, PEQ_B=qair forcing imply
analytically `qair_new=qair` (driver lines 995–1003 and ENERBIL 1225–1240),
including the zero latent flux branch. This identity retains the possible
floating-point roundoff of the original solver. Air density is the source
`sechiba_var_init` 3069–3092 formula. Therefore the recorded exit
temperature, inlet temperature/humidity, plant and meteorology are enough
to recover the observed energy exchange in this particular driver path.

`recover_store(site, plant, air, initial_store, wet)` advances the original
`compact_water.interception` (Fortran `hydrol_canop` 4992–5117) using observed
wet flux and rain. It returns the day's end store and the 48 causal inlet
stores. Source `rstruct_in` is `entering(initial_rstruct, canopy.rstruct)`,
and both memories continue across days. The archived wet flux at interval
\(i\) enters the reservoir for interval \(i+1\), so the current wet flux is
not used by the current physical bridge step. These recoveries provide
the observed `zqsvegrap`, pre-COMB `vbeta2` and `vbeta23` as additional
conditional supervision. Neither is directly stored by the panel labels.

The panel labels also lack `evap_bare_lim`. `recover_effective_betas`
divides stored wet, bare and transpiration fluxes by the recovered
`xxtemp` where it is exactly nonzero, marking those rows identifiable for
the *effective* post-COMB betas. When `xxtemp==0` the fluxes cannot
identify these betas. The effective bare beta does not identify the
underlying HYDROL limit when clipped by available area, reset during dew
or total-beta tiny handling, or hidden by zero exchange. That physical
state remains an explicit input to the production bridge. The training
audit uses the observed effective bare beta only as a conditional input
to the gate. It does not reconstruct an unobserved unique soil limit.

The recovery helpers are supervised-label construction, conditional on
recorded teacher states. In an autonomous model the current causal states,
temperature/energy factor and canopy reservoir must be supplied from its
own evolution. No teacher exit is an implicit operand of `evaluate` or
`transpiration`.

## Verification and exact full-store case

`development-forward` uses both sites' two-day verified `frames-v2`
development boundaries and the three audited 109 drought days (days 7,
83 and 257). It compares 336 half-hours with `compact_safe_c3.exchange`
and native recorded fluxes. The maximum errors against the complete
original exchange were 4.51e-16 GPP, 1.67e-16 gsmean, 5.68e-13 s m^-1
leaf resistance, 6.94e-17 transpiration beta and 1.11e-16 mm transpiration.
The maximum against recorded source transpiration was 1.07e-14 mm. Every
activity bit and all compared values passed the stated tolerances. The
four contiguous development days also independently recovered the source
boundary fields from the case initial state and observed exit temperatures
and wet fluxes:

| Recovered field | Maximum absolute difference |
| --- | ---: |
| speed_drag | 1.39e-17 m s^-1 |
| old saturation humidity | 0 |
| qsol_sat_new | 1.35e-16 |
| qair_new | 6.94e-18 |
| energy_exchange | 1.22e-14 mm |
| entering store | 5.55e-17 mm |
| entering rstruct | 1.96e-11 s m^-1 |

The full-year training audit uses the first train-group site
021.0-111.0, base arm, 1963, and the first 365 days of its original numeric
package and labels. It does not read validation, test or mixed-arm
scientific values. The main source `root_replay.day` recovers the entrant
`humrel` from all 48 true `shumdiag` profiles with the source annual reset.
It uses the stored incoming `qsurf` and validates the next humidity from
the reconstructed beta bundle and new energy surface saturation.

The initial vectorized audit found 75 exact-zero recorded transpiration
rows that replayed at nonzero magnitudes no greater than 1.57e-17 mm.
All 75 had exactly equal stored inlet water and capacity, while the
vectorized division gave `zqsvegrap = 0.9999999999999999` in floating
point. The scalar source ratio at self-division equals one. The physical
bridge now uses the algebraically identical expression
`1 + (store - capacity)/safe_capacity` only at exact positive store/capacity
equality. This preserves the quotient derivative in both inputs at equality
and restores the source zero-transpiration result. The wet evaporation
can remain positive there. No tolerance, upper clip
or shifted threshold is imposed. The complete training-year repeat kept
the numerical errors and removed all 75 exact-zero transpiration changes.

| Training year, 17,520 half-hours | Maximum absolute error |
| --- | ---: |
| C3 GPP | 8.74e-15 |
| C3 gsmean (scaled error) | 5.86e-15 |
| Incoming humrel | 6.66e-16 |
| Growth stress | 6.66e-16 |
| End-day roots | 2.22e-16 |
| Transpiration (conditional on observed effective bare beta) | 1.04e-14 mm |
| Wet flux | 2.75e-13 mm |
| End-day store | 1.18e-16 mm |
| Exit qsurf | 2.48e-16 |

All 17,520 source half-hour activity, exact-zero GPP, growth, transpiration
and `humrel>1e-8` gates agreed in the corrected repeat. Recorded daily
humrel and qsurf also joined exactly at every consecutive day boundary.
The conditional year runs the causal surface and reservoir recurrence
from its only initial state, and uses archived wet and bare observations
as explicitly disclosed boundary conditions. The bare flux check is
conditional on the same bare flux used to identify its effective beta.

The seven development days also passed a joint JVP in VCMAX, inlet water
stress and humidity, entering canopy store/structure resistance, drag,
bare limit, energy exchange and old temperature. The complete original
source and bridge comparison used the continuous vector of GPP, gsmean,
leaf and structure resistances divided by 1000, two transpiration betas,
wet, bare, actual and potential transpiration. The maximum source JVP
error was 2.55e-13. The maximum bridge VJP projection versus its forward
direction was 1.19e-11, and all tested values and gradients were finite,
including the fully dry development day. Peak derivative process working
set was 808 MiB. This verifies the local selected derivatives for the
supplied physical boundary, including inactive photo and zero-water gates.

## CPU cost and retained evidence

Local Windows ORCJAX Python 3.11, JAX 0.10.1 CPU x64, logical CPU 0.
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `PJRT_NPROC`
were all one, `JAX_ENABLE_X64=true`.
Five paired 100-call synchronized forward timing blocks, compilation and
warmup excluded, yielded 0.912 ms/day for the original `daily_canopy`,
1.055 ms/day for GPP/gsmean plus native resistance, 1.216 ms/day for the
complete bridge with supplied boundary states, and 1.231 ms/day for the
full original exchange reference (including Python-call overhead).
Development-forward process peak was 658 MiB. The corrected full-year
conditional recovery is a separate compiled scan with one complete pass
over the input trajectory, not 365 host calls. Its synchronized wall time
was 0.198 s and process CPU 0.109 s for 365 days, with 9.76 s compile and
429 MiB peak working set. All 17,520 recovered energy exchanges were
nonzero, enabling the retrospective effective-beta extraction for this
site and year.

All evidence is under
`outputs/research/monthly_coarse_graining/shared_20261219/canopy_bridge/`.
`development-forward/run.json` contains direct source and recorded
comparisons and timings, and `development-grad/run.json` contains the
source-JVP and bridge-VJP projection comparisons. `training-year/run.json` preserves the initial
75-gate discrepancy (its exact source snapshot is `canopy_bridge_initial.py`).
`training-year-exact/run.json` and `boundary.npz` contain the corrected
complete source-receipted training-year conditional reconstruction and
usable boundary labels with validity masks.

All four portable tests passed (79.95 s), covering source C3 and resistance,
source betas and dew suppression, finite active/inactive JVP-VJP, causal
canopy-store replay, the zero-exchange observation mask and exact full-store
quotient equality with its derivative. Ruff passed. The final
`canopy_bridge.py` SHA-256 is
`515fb34fd6ab4c393bdc97ef5039904b9678ef4acb75c76d660441c70419f43d`.
