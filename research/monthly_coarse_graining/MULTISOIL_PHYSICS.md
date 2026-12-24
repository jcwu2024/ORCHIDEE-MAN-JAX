# Mineral texture selection from the paper cold start

The 1961 compact physical column takes the same one-based USDA index as the
full JAX driver. To select all six classes explicitly, use
`bridge_cold_column.initialize(ctx, proof, admitted_textures=compact_water.TEXTURES)`.
The default admission remains `(2,)` for existing experiments. The original
four-class warm restart prototype retains its own admission and reuses the
same water configuration builder and moisture diagnostics.

| USDA | MCR | MCS | MCW | MCF | KS (mm/day) | Quartz fraction | Dry heat capacity (J m⁻³ K⁻¹) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | .045 | .43 | .0450 | .0493 | 7128 | .92 | 1470000 |
| 2 | .057 | .41 | .0570 | .0710 | 3501.6 | .82 | 1410000 |
| 3 | .065 | .41 | .0657 | .1218 | 1060.8 | .60 | 1340000 |
| 4 | .067 | .45 | .1039 | .2402 | 108 | .25 | 1270000 |
| 5 | .034 | .46 | .0901 | .2582 | 60 | .10 | 1210000 |
| 7 | .100 | .39 | .1112 | .1695 | 314.4 | .60 | 1180000 |

## Entry and checks

1. Prepare the effective 1961 deck using `multisoil_common.paper`. Pass the
   serialized bytes to `multisoil_physics.audit_deck` and retain its result.
   The seven active conductivity controls must match the source table builder.
   The ledger has no carry for slope-dependent reinfiltration. Its supported
   slope is zero and its 11-node mineral column is 2 m deep.
2. Check `multisoil_input.materials` on the prepared context for the ten USDA
   vectors and disabled hydraulic SOC adjustment. Thermal reference SOC is
   still read. Thermal initialization calculates the effective moisture and
   material properties from this same texture. Peat, tides, ponds, snow and
   the ice branch remain outside the existing warm single-tile admission.
3. Call `bridge_cold_model.physical_first` or `bridge_origin_labels.first`
   for the first day, then `compact_model.integrate` or
   `daily_labels.simulate` on the following days. Use `checkify` and throw
   its returned error before accepting output. The first call of each new
   year reconstructs moisture for thermal diagnostics using the current
   profile, active roots and the same texture. Each half-hour checks that
   the hydraulic bounds and the thermal texture agree.
4. The stand-alone `compact_water.step` accepts `njsc=site.heat.njsc`.
   The historical default is USDA 2. The legacy learned water decoder and
   `compact_fast` are restricted to their original USDA 2 domain. A class
   admitted by the host still has to pass all physical guards in motion.

## Source evidence

The Fortran anchors follow [the restart study](COMPACT_TEXTURE.md) and
[the cold-start audit](BRIDGE_COLD1961_METHOD.md). The ignored Fortran
directory is absent from this research checkout. Paths below are relative
to `fortran_source/ORCHIDEE`. The corresponding source-backed JAX routines
are in `sechiba/hydrol.py` and `sechiba/thermosoil.py`.

- `src_parameters/constantes_soil_var.f90`, 250–273, 285–294, 330–344
  supplies water and heat constants. `src_sechiba/hydrol.f90`,
  `hydrol_init` 2045–2249 and `hydrol_var_init` 4071–4088 cover deck
  overrides and SOC-dependent thresholds.
- `hydrol_init` 2802–2832 and 2843–2879, `hydrol_var_init` 4097–4143,
  `hydrol_soil` 6584–6629 and 6641–6673 cover initial moisture, roots and
  uptake. `hydrol_main` 1209–1227 supplies the root conductivity factor.
  `hydrol_var_init` 3898–4059 and 4150–4244 sets the depth controls and
  mineral tables. The root depth threshold at 4107–4111 is inactive.
- `src_sechiba/slowproc.f90` 2021–2022 and `hydrol_soil` 5871–5880
  select the reinfiltration fraction. `hydrol_soil` 5899–5908, 5953–6114,
  6316–6328 and 6863–7174 cover liquid water solves and routing. The cold
  column uses the generic JAX tile and virtual solve with the validated
  mineral tables. `hydrol_var_init` 4418–4508 and `hydrol_soil` 6414–6470,
  6474–6725, 6793–6795 supply the litter and plant stress diagnostics.
- `hydrol_diag_soil` 9199–9284 and `sechiba_main` in
  `src_sechiba/sechiba.f90` 1093–1118 provide layer moisture.
  `src_sechiba/thermosoil.f90`, `thermosoil_initialize` 533–566,
  `thermosoil_getdiff` 2678–2740 and 2810–2840,
  `thermosoil_cond_nopft` 2155–2225 and `thermosoil_coef` 1518–1725
  cover the material-dependent warm solve. Annual ventilation follows
  `src_sechiba/diffuco.f90`, `diffuco_main` 470–622.

## Synthetic validation

Run `tests/test_monthly_compact_texture.py` and
`tests/test_monthly_multisoil_physics.py` in ORCJAX with JAX x64.
Six texture packets are compared with the generic tile and virtual solves,
the scanned prototype, native litter thresholds and source table endpoints.
The USDA 2 bitwise check binds its index as a compile-time constant.
Dynamic indices can alter floating-point fusion. A separate x64 synthetic
one-step comparison to the pre-change compact water source gave zero
difference for the 18 configuration leaves and all 27 static-code result
leaves. Dynamic code 2 changed six result leaves by at most 4.44 × 10⁻¹⁶.
The single-step tests cannot resolve long-horizon branch sensitivity.
