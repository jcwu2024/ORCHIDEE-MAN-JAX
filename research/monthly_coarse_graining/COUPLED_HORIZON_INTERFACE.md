# Live coupled horizon interface

The 13-channel direct and per-step feedback networks can be passed into the
ordinary paper driver through a research-only adapter. Its forward comparison
starts from one trusted year-end packet. The daily decoder reads its own
current hydrology packet, the bare-soil limit, and native atmospheric forcing.
Only the initial checkpoint, effective parameter deck, fixed network weights
and training normalization enter the prediction. Later-day reference outputs,
teacher proposals and observed exchanges are absent from the runtime inputs.

## Interface and source order

- The normal executable-year rebase is performed by
  `paper_1961_driver_restart_year_start_day_result` before daily planning. It
  resets US according to source initialization, and the adapter reconstructs
  nroot using the original HYDROL profile initializer when the new native
  run omits that field. The forecast uses the same plant state, incoming
  water and beta as the live solver. Source entry and rebase are
  `driver/orchestration.py` 13228–13440.
- The weather conversion uses the prepared half-hour forcing payload
  (`driver/orchestration.py` 11713–11725 and 11345–11495). Pressure is
  converted from hPa to Pa, precipitation from mm per half hour to mass
  flux, and the original raw wind components are ordered east then north.
  Source step defines intraday midpoint and noleap annual phase. The
  native driver still adjusts wind from live roughness, and keeps its
  original light, energy and temperature calculations.
- Direct and feedback candidates run their existing `water_decoder.plan`
  once at dawn and reuse the planned row at each half hour. The online
  adjustment consumes current MC, the same actual transpiration demand used
  by HYDROL, net surface supply and potential bare evaporation. Forcing and
  network parameters, including the 13 outputs' scales, are dynamic JAX
  operands. The first half hour and following 47-step scan reuse the source
  driver component calls and maintain the live entry and export clocks
  (`driver/orchestration.py` 11910–12048, 12089–12277).
- The research replacement covers the soil-column all-tiles solve
  (`sechiba/hydrol.py` 10983–11395), after native canopy, flooding and
  soil-flux split (`hydrol_module_explicit_step` 11515–11618).
  `water_ledger.settle` allocates infiltration, ten adjacent internal
  node exchanges, bottom drainage and storage.
  Its residual, actual root uptake and feasible flag are checked at every
  invocation. The extra virtual budget changes the next bare limit via
  the original HYDROL diagnostic without withdrawing this budget from the
  prognostic soil. Positive and negative actual evaporative fluxes are
  taken from ENERBIL. Native diagnostics recompute nroot, US, stress,
  litter water and thermal moisture from the resulting live state. The
  original half-hour C3, ENERBIL, CONDVEG and THERMOSOIL and native daily
  STOMATE carbon fold are retained.

The original physical sources are Fortran `src_sechiba/hydrol.f90`,
hydrol_split_soil 8737–8773, hydrol_soil 5800–5847, 5864–5910,
5953–6075, 6076–6180, 6395–6741, 6863–7174 and 7349–7355,
hydrol_soil_infilt 7485–7566 and hydrol_soil_smooth_under_mcr
7623–7770; `src_sechiba/diffuco.f90`, diffuco_bare 1672–1684 and
diffuco_trans_co2 2357–2367, 2834–2843, 2896–2897;
`src_sechiba/enerbil.f90`, enerbil_flux 1505–1545 and enerbil_evapveg
1766–1832; `src_stomate/stomate_npp.f90`, npp_calc 294–387,
447–531. The upstream process order is sechiba_main 997–1075,
1184–1216. See [WATER_BOUNDARY.md](WATER_BOUNDARY.md),
[STAGE_REPLAY.md](STAGE_REPLAY.md) and [COUPLED_BARE.md](COUPLED_BARE.md).

The supported domain is one PFT14, one mineral soil tile (tile 4, area 1),
USDA texture 2, eleven nodes over two metres, 48 half hours daily, no
active freezing, snowmelt, reinfiltration, ponds, irrigation, forced
water table or lateral routing. Invocation checks verify these conditions
and reject a proposed trajectory with infeasible negative water or a
failed control volume. The actual configured `OK_FREEZE_CWRR` switch
is forwarded to the ledger's saturation correction, including when ice
is zero. The residual-floor transfer uses the common exact representation
`max(x,r)` of `x + max(r-x,0)`, retaining the conservation and low-water
logic. The count of positive saturation corrections and low-water gate
activations is reported. The diagnostic closure checks latent heat equivalence to
actual water fluxes, daily GPP and NPP, and living biomass. They do not
measure whole-column heat energy or total ecosystem carbon closure.

## Reproduction

Run in the research checkout, with the main working tree's archived
initial checkpoints and forcing. A new artifact directory and separate
process per arm keep the physical and learned executable caches independent.
For the dry trajectory site 109 starts in 2002 (source step 718320), and
site 359 starts in 1963 (source step 35040).

```powershell
$root = 'E:/ORCHIDEE-MAN-JAX'
$base = "$root/outputs/research/monthly_coarse_graining"
$out = "$base/coupled-horizon-$(Get-Date -Format yyyyMMdd-HHmmss)"
$cache = Join-Path $env:TEMP "coupled-horizon-$([guid]::newguid())"
$module = 'research.monthly_coarse_graining.coupled_horizon'
conda run -n ORCJAX --no-capture-output python -B -m $module --root $root --cache $cache --output "$out/control" --site 359 --days 7 --cpu 12 --mode control
conda run -n ORCJAX --no-capture-output python -B -m $module --root $root --cache $cache --output "$out/learned" --site 359 --days 7 --cpu 12 --mode feedback --weights <checkpoint.npz> --weights-sha <sha256>
```

Pass `--mode direct` for a direct checkpoint. A parameter-response pair
uses `--vcmax-scale 0.9` and `--vcmax-scale 1.1` on independent runs with
the same frozen weights, initial packet and forcing. For a causal rain
intervention, use e.g. `--rain-scale 0.5 --rain-start 5 --rain-days 1`,
which changes both the normal driver weather input and the corresponding
decoder rain feature in the selected window. Variation of future weather
must leave the already-consumed forcing prefix unchanged.

`coupled_horizon.compare(reference, alternative)` reads two complete
trajectory directories, checks common physical/input provenance and clock
and reports actual water/energy differences, root and supply switches,
daily carbon response and independently recomputed closure. The control
arm runs original physical HYDROL and compares the completed daily output
and state hashes to the original archive after integration, where those
records exist. An untrained `--fresh` checkpoint is for adapter smoke
checks only.

The ordinary daily runtime consumes the soil result's live surface
exchange and output state. CHECK_CWRR is false on both matched decks, so
the native qflux output is zero. Inactive areas, water, sinks and surface
fluxes are required to be zero; the native no-routing state is carried
through. The optional `capture_daily_flux_labels` path reads native
solver stage objects and is outside the adapter's admitted entry point.
Its attempt is rejected before the first half hour. The observation
callback exposes the actual candidate boundary and thermal diagnostics.

For several learned checkpoints of the same architecture, site, numerical
configuration and perturbation, use a batch plan instead of a separate
process for each checkpoint. Each named trial starts from its own copy of
the same initial packet. The prepared context, callback and executable
cache live across trials. Source-clock binding, static context, forcing
template and parameter layout qualify executable reuse; weight and
normalization leaves and the planned rows are dynamic arguments. A
batch plan is JSON, for example

```json
{"trials": [
  {"name": "seed17-short", "weights": "checkpoints/short17.npz", "weights_sha": "...", "seed": 17},
  {"name": "seed17-long", "weights": "checkpoints/long17.npz", "weights_sha": "...", "seed": 17}
]}
```

Paths are absolute or relative to the plan's location. Set
`--batch-plan plan.json` with the shared command-line arguments. Output
directories are created beneath the batch output directory. `batch.json`
records the completed/failed trials, execution times and number of JIT
specializations recorded before/after each trajectory. If a run is
interrupted, use the identical plan and arguments with `--resume-batch`.
It verifies completed artifacts and repeats failed or incomplete trials in
a new subdirectory from the initial packet, preserving earlier attempts.
Domain/ledger failures are retained and the next independent checkpoint
can still be evaluated. Other execution failures stop the batch.

## Local adapter smoke

Windows ORCJAX CPU x64, physical Git tree
`6219279e75803ed1d36847771e56e18689a55001`, CPU affinity 12. In
`outputs/research/monthly_coarse_graining/coupled_horizon_smoke_20261219/`
under the main working tree, the two-day original-physics trajectory
`359-control` matched both archived daily records exactly, including
full state hashes. The two-day fresh feedback batch with exact-floor and
native saturation routing subsequently completed seeds 17 and 41 with
maximum water closure residual 2.59e-14 mm, latent heat equivalent error
5.55e-17 mm, maximum live-carbon residual 1.98e-13 g C/m² and exactly zero
state/limit lag errors. Its fresh checkpoints had respectively 93 and 29
positive saturation corrections. The first two-day run consumed 92.94 CPU
seconds including scan compilation; the second consumed 4.75 CPU seconds.
The batch finished both candidates using the same two scan specializations
and single core specialization. Cumulative peak working set was 3,226 MiB.
These are untrained plumbing and cache checks, using different initial
weights. They are no evidence of forecast accuracy or training advantage.
The first two failed fresh smoke attempts uncovered the native year-start
root initialization and tuple-valued slope gate. The earlier successful
single fresh run used the development ledger before the exact-floor and
native-routing update. All attempts use separately named directories.
The final inactive-area assertions and compatibility gate were added after
the batch smoke. Seventeen targeted tests passed (the live adapter,
water ledger and coupled bare modules) and Ruff lint and format checks
completed successfully.

The 109 dry restart subsequently completed one fresh direct day with the
tightened inactive-area checks, maximum system water residual 7.31e-15 mm,
latent heat equivalent error 4.17e-17 mm and living carbon residual
1.82e-13 g C/m². It took 134.52 CPU seconds for the first trajectory day
(including compilation), 193.22 seconds wall time, and 3,227 MiB peak
working set. No low-water or saturation correction occurred in this
single day. Its record is `109-direct-fresh/run.json`. This run also predates
only the final early rejection of the unused optional native-label path.

Each complete run stores `run.json` with the code, runtime, source input
and parameter identities, `used_run.def`, `days.jsonl` with daily GPP,
NPP, AGB, BGB, carbon accounting and state hashes, and `coupled.npz` with
live half-hour exchanges, soil water, bare limits, heat diagnostics and
network proposals. Observations and all balance tests are diagnostic.
The currently implemented harness is for independent forward prediction
and ordinary perturbations. It does not claim end-to-end multi-day AD
performance through the entire host driver or a GPU speedup.

The dry 109 direct smoke also closed day-one water to 7.31e-15 mm and
living carbon to 1.82e-13 g C/m². Both smoke results predate the final
early rejection of optional native daily flux labels, which the runs left off.
Use `live_plans.py` with the matched training directory to prepare every
final checkpoint in seed and A/B/C order. Its optional `--first-seed`
selection is reserved for the prespecified parameter interventions.
