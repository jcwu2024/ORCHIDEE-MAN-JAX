# Fixed training-panel long extrapolations

This experiment preselects four training-group sites before inspecting any
new extrapolation results:

| Order | Full source site identifier | Selection role |
| --- | --- | --- |
| 1 | 021.0-111.0 | First fixed training panel station |
| 2 | 189.0-093.0 | Second fixed training panel station |
| 3 | 083.0-113.0 | Third fixed training panel station |
| 4 | 313.0-079.0 | Fixed training station with frequent source water interruption |

The primary horizon is 48 consecutive source years (1963–2010, 17,520
365-day calendar days, 840,960 half-hours). Each site starts from its
existing physical control bundle in `compact_20261219/panel/bundles`,
using the genuine archived historical 1962 year-end checkpoint at source
clock 35040. The end clock is 876000. All four baseline physical parameter
multipliers equal one. The second-level horizon is fixed at 20 years
(1963–1982, 7300 days, end clock 385440), applicable only when a primary
run fails the original warm physical domain. Both horizons retain the
same initial checkpoint. Other panel sites and non-base label arms are
outside the scope of this experiment.

## Public physical workflow

The calculations use the original, independently validated compact
physical entry points in `compact_driver`, `compact_package`, and
`compact_run`, unchanged. They compute real atmospheric input from each
original `data/forcing/cruncep_twodeg_<year>.nc`, preserve annual atmospheric
CO2 and source clocks, rebuild the compact numeric initial state from the
historical restart, and integrate the live physical column with no learned
weights. Each source year continues the previous compact prognostic
state and executes the original annual firstcall only where the driver
marks the start of the next year.

The weather process follows `compact_driver.collect/validate`, which
calls the native `_paper_compiled_forcing_day`. The fixed underlying
JAX tree is `6219279e75803ed1d36847771e56e18689a55001`.
`jax_orchidee/driver/orchestration.py` 11670–11745 constructs a forcing day
from the original weather, pressure units and time-step precipitation;
3489–3536 checks the consecutive source timestamps and calendar.
`hybrid_run.source_year` verifies source path, file SHA256, first forcing
and annual CO2, and `compact_driver` validates finite weather, zero snow,
strictly warm temperature, fixed salinity/tides and every source clock.
`compact_run.start/interval` and `compact_model.advance/integrate` preserve
continuity and the original source checks. A physical year includes the
365 daily STOMATE calls and all 17,520 half-hour SECHIBA steps. The
underlying original water, energy, thermal, stress, physiology and carbon
values remain live computations.

The study uses the research checkout on
`research/efficient-differentiable-hybrid`, admitted HEAD
`2582ccd947fdb1980caef575fbf3c1fd3477447a`. ORCJAX imports the repository's
own `jax_orchidee` (Python executable under `C:/Users/admin/.conda/envs/ORCJAX`).
The code graph is indexed on the earlier main-tree snapshot, generation
`u5bd023e1b3be67abg2`; its six research paths are missing and its
orchestration path has unresolved-call coverage. The actual research
source was read for the cited public entry points, including the relevant
orchestration ranges.

## Prefix and physical checks

`long_panel.py` reuses the unchanged public command-line modules, one
site and process at a time. It verifies the fixed genuine restart, deck,
source and configuration hashes and the exact first six years of the
new case against that site's existing training panel only. Specifically:

- Weather format, inputs, original source/checks, 1963–1968 forcing file
  and first-forcing hashes/CO2, all atmospheric time-series arrays and initial
  static values match the original prefix exactly. The entire new clock,
  annual switches, source CO2, warm temperature and zero precipitation
  snow are checked independently.
- Rebuilt case uses the same original bundle and inherited physical
  parameters, with every numeric initial field compared exactly for
  shape, dtype and value. All embedded copies and manifests are hashed.
- Every daily result field in the new free-running control is compared
  against the same site's `panel/labels/<site>/base.npz` for the first
  2190 days. Floating values use absolute tolerance `1e-8, rtol=0`,
  discrete values match exactly, and the daily zero-GPP predicate matches
  exactly. The report contains per-field and aggregate denominators,
  mismatches, maximum absolute differences and first mismatch indices.
- Over the full horizon the runner requires every original checkify
  gate, complete daily clocks, all finite outputs, carbon validity,
  strict closure `1e-8` for live carbon/NPP/soil/canopy/evaporation and
  `1e-7` for energy, matching final biomass/clock, and the original
  annual GPP-zero counts and stock endpoints. These checks do not read
  future panel output or change the selected sites.

The stage output root is
`E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/shared_20261219/long_panel`.
Public command outputs retain `weather/<site>`, `cases/<site>` and
`control/<site>` layouts. Warm-domain failures and original logs remain
there. Where required, the single predeclared 20-year fallback uses the
existing admitted 48-year numeric case if available, or its own
`fallback20` weather/case subdirectories. Fallback results go under
`control/<site>/fallback20`. Each site's stage/verification record is
`<site>-48-result.json` and, if applicable, `<site>-20-result.json`.
`manifest.json` respects the fixed denominator of four.

## Reproduction and resource settings

Run from the research checkout with ORCJAX, x64 CPU and single-thread
BLAS. The supervisor pins CPU20 and sets `PJRT_NPROC=1`,
`JAX_ENABLE_X64=1`, `JAX_PLATFORMS=cpu` and one thread for OMP, OpenBLAS
and MKL. It waits for system free virtual memory above 11 GiB before
starting each heavier process, retains unique output assets, and samples
child process peak working set with a 4 GiB ceiling. The task-specific
cache is `tmp/long-panel-20261219` in the research checkout. It never
runs the original full production driver or network jobs.

```powershell
conda run --no-capture-output -n ORCJAX python -m research.monthly_coarse_graining.long_panel --root E:/ORCHIDEE-MAN-JAX --panel E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/compact_20261219/panel --output E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/shared_20261219/long_panel --cache tmp/long-panel-20261219
```

The first station weather was launched directly through `compact_driver`
with `--days` containing 48 `365` values, the matching source bundle and
paths, and the same pin/environment. Its native log and receipt are
retained with the later supervisor records. The other stage commands and
measured timings are stored in `attempts/` and the official `run.json`
records.

The helper tests passed (three tests, 0.23 s, peak 85.54 MiB). It was also
checked read-only on the existing fixed 021 training control and its
six-year base labels. The helper admitted 1,369,335 weather values, 3753
initial numeric values, 194,910 daily values and all 2190 zero-GPP
predicates. `unit-tests.json` and `harness/tests_run.py` preserve this
lightweight preliminary verification.
## Completed results

All four preselected sites were attempted. Three passed the primary
1963–2010 physical horizon. One failed the primary atmospheric admission
and also failed the predeclared 20-year fallback. The aggregate denominator
remains four original stations; no new station or shorter fallback was
substituted.

| Station | 48-year status | 20-year secondary status | Full admitted days | GPP-zero days | Minimum air K | Minimum soil K |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 021.0-111.0 | Pass | — | 17520 | 211 | 289.2601 | 284.7146 |
| 189.0-093.0 | Pass | — | 17520 | 0 | 291.3252 | 286.7430 |
| 083.0-113.0 | Warm/no-snow atmospheric gate failed | Warm soil profile gate failed | 0 | — | — | — |
| 313.0-079.0 | Pass | — | 17520 | 1695 | 290.3928 | 283.5269 |

On each passing site the original six-year weather prefix agreed exactly
on 1,369,335 elements, the numeric initial packet agreed exactly on
3753 elements in 135 fields, and every physical daily field agreed exactly
on 194,910 values. All 2190 daily zero-GPP predicates per site agreed.
The total across the three full trajectories is 4,108,005 atmospheric,
11,259 initial and 584,730 daily values, and 6570 zero-GPP predicates, with
zero differences. The 20-year 083 fallback also passed its independent
weather/initial comparison on 1,369,335 and 3753 values, respectively.
It produced no admitted daily trajectory.

| Site | Max soil closure | Max live carbon closure | Max energy residual | Physical call CPU s | Physical call wall s | Peak of all successful stages MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 021.0-111.0 | 5.96e-11 | 4.90e-12 | 4.60e-12 | 241.88 | 295.14 | 3385.73 |
| 189.0-093.0 | 3.13e-13 | 3.52e-12 | 7.57e-12 | 205.33 | 245.32 | 3386.05 |
| 313.0-079.0 | 1.40e-10 | 5.45e-12 | 5.99e-12 | 166.16 | 170.31 | 3387.86 |

Every full control ended at clock 876000 and passed the original annual
and daily ledgers, including NPP, live carbon, soil, canopy, evaporation,
and energy balance. The reported physical calls exclude compilation and
loading, with their unaltered official receipts providing all timings.
The 083 full atmosphere rejected the original weather admission at
`compact_driver.py:100`, which checks zero precipitation snow and
minimum air temperature strictly above 273.15 K. The original exception
reports the combined guard, so the failed individual predicate is unknown.
The fallback atmosphere was admitted, with minimum air temperature
278.92697 K. The 20-year numeric case also passed, but its original control
raised `new heat profile is outside warm branch` from
`compact_heat.py:186`, during the unchanged checkified integration.
Neither failed stage published a physical trajectory. Their complete
logs and immutable failed-stage results remain available; no unsupported
partial day outputs were asserted.

The aggregate manifest, official receipts, and five site/horizon
verification records are retained under `shared_20261219/long_panel/`.
The helper and its tests passed the final Ruff checks. At completion the
research Git HEAD was `861d3ccb80247fae83924296d8d897c971ea7063` and the
unchanged physics tree remained `6219279e75803ed1d36847771e56e18689a55001`.
The compact scientific outputs used only the fixed training stations.
