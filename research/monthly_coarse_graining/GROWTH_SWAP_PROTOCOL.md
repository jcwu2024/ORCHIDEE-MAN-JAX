# D4 process substitution protocol

Frozen before running the interventions. Use the D3 P3-M96 joint checkpoint
at update 702 and original-parameter D3 Teacher at 293.0-085.0, 301.0-081.0
and 305.0-087.0. These are training-side diagnostic stations. Use the original
cold 1961 input package, 18,250 consecutive no-leap days, original parameters
and no intermediate state correction. The experiment consumes Teacher labels
and cannot be used to estimate autonomous forecast accuracy or deployable speed.

| Arm | Substituted input |
| --- | --- |
| zero | Network outputs and normal root recurrence |
| moisture | Teacher half-hour soil humidity profile only at STOMATE's input |
| moisture_roots | Same moisture profile, also passed through the physical root recurrence to recompute root weights, supply and growth stress |
| supply | Teacher photosynthesis supply and STOMATE growth stress, with the live hybrid's root weights retained |
| qsurf | Teacher specific humidity at the surface |
| temperature | Teacher half-hour soil temperature profile |
| all | Teacher soil humidity, supply, growth stress, specific humidity and soil temperature. Update root weights with the substituted soil humidity and the source root recurrence |

Use entry half-hours for C3 supply and specific humidity, and final half-hours
for the next day. HYDROL growth stress, humidity and THERMOSOIL temperature use
current half-hour results. Check the first archived entry against the initial
input and each later first entry against the previous day's last emitted
value. Keep the original network feedback of prior supply and roots, annual
root reset, time-dependent inundation, and the first-day empty column and
midnight prescribed cohort. Never replace the atmospheric forcing, leaf or
carbon stocks, or other states. Recompute C3, respiration, carbon and resource
feedback each day. The moisture pair separates the additional effect of routing
the same moisture through physical roots within this hybrid. Supply replaces both
water-stress outputs and their downstream feedback. It does not distinguish
their individual effects.

Accept the zero-mask setup if the strict and signed daily observations each
match the corresponding frozen D3 forecast within absolute 1e-8, with all live
carbon, net carbon, finite boundary and clock checks passed. Require both day-one
inlets to match the archived clock-zero boundary. Keep failure records and the
first failing clock. Report no rejected trajectory as a successful result.
Run strict and signed modes separately. Audit delivered daily arrays through
50 years and compare the joint arm to the original-parameter Teacher, including
first-day and first material daily differences. The carbon ledger includes
prescribed first-day stock, turnover and death. The hybrid has no full water,
heat or ecosystem carbon ledger.

Compare yearly end-stock errors over 1961–2010 and separately 1996–2010,
the signed 1995 stock error and 1996–2010 net growth error, and the 2010 stock
error. Report mean annual GPP, NPP and both types of respiration, daily supply,
C3 activity, and STOMATE resource limits to track pathways. Interpret joint and
separate replacements with their feedback and possible interactions. The three
selected stations cannot establish representativeness or field causality.

Physical entry and current-step ordering is in
`sechiba.f90::sechiba_main` 997–1124. The C3 water gate and humidity use is
in `diffuco.f90::diffuco_trans_co2` 2259–2276, 2336–2493. The root path is from
`hydrol.f90::hydrol_soil` 6584–6673 and `hydrol_diag_soil` 9043–9107.
Soil inputs reach STOMATE through `stomate.f90::stomate_main` 3203–3208 and
`stomate_season.f90::season` 590–598, 747–769. Root temperature affects
maintenance through `stomate_resp.f90::maint_respiration` 203–247.
