# Prescribed-boundary multi-year carbon replay

`daily_replay.replay` tests whether the five half-hour boundary fields
admitted by the daily hybrid are sufficient for the existing PFT14 living
carbon trajectory. Each of seven parameter arms starts once from the same
verified physical year-end packet at each site. Only the plant, inundation
and source clock are carried by the scan. The atmospheric sequence comes
from the portable case's original DIM2 forcing.

The physical label adapter selects exactly `humrel`, `qsurf`, `growth`,
`stempdiag` and `shumdiag` using `daily_fit.labels`, which verifies the label
manifest, case digest, source script digests, array digest and source
clock. The run independently verifies the arm's actual physiological
parameter values against the four multipliers specified in `daily_labels.ARMS`.

`daily_labels.simulate` already expands the step-entry `humrel` and
`qsurf` from the previous physical state. `daily_replay.boundary` passes
these arrays directly. Growth water stress, the 11-level soil temperature
and the 11-level soil humidity diagnostics are the current half-hour's
post-physics fields. All five retain the original 48-interval order.

At each day, `daily_reduced.opening` checks the clock and recomputes annual
tidal ventilation from its own current biomass on each original year
boundary. It sets the plant season firstcall flag for that day. The annual
logic is from `fortran_source/ORCHIDEE/src_sechiba/diffuco.f90`,
`diffuco_main` 470–622, as implemented by `mangrove_control_inundation` in
`jax_orchidee/sechiba/diffuco.py` 1558–1608 and used by
`compact_prepare.reset` 208–255. For the living-carbon path, `daily_reduced.living` invokes the
20-layer native daily C3 kernel (see [DAILY_CANOPY.md](DAILY_CANOPY.md))
and then `compact_carbon.carbon_step`. The latter preserves signed
half-hour GPP, the source-ordered daily folds, weekly and monthly memories,
carbon budgets, allocation and turnover. Current plant, tidal ventilation,
clock and all carbon observations are generated in this scan. Native
plant arrays, next-step humidity, C3 observations and other archived
outputs are used only by post-scan comparisons.

## Conditional results

Two sites, three consecutive 365-day physical forcing years each, and seven
arms (`base`, `vc90`, `vc110`, `slow_minus`, `slow_plus`, `mixed_lo`,
`mixed_hi`) yield 15,330 days and 735,840 half-hours. Site 109 uses
2002–2004 and site 359 uses 1963–1965. All checked trajectories completed
with no checkify errors and independently closed live-carbon and NPP
budgets. Results are compared on every day or half-hour. The absolute
discrepancy threshold is 1e-8, and discrete values require exact equality.

| Observable or state | Maximum absolute discrepancy across all arms |
| --- | ---: |
| 21 daily carbon state entries | 2.84e-12 |
| 6 daily observations | 1.06e-13 |
| Daily inundation control | 2.22e-16 |
| GPP at original half-hour boundaries | 1.06e-13 |
| Half-hour raw `gsmean` | 8.02e-6 |
| C3 activity, zero-GPP steps and days, zero-`gsmean` steps and daily clock | 0 mismatches |
| Carbon validity, maintenance clipping flag and count of negative GPP steps | 0 mismatches |
| Independent live-carbon balance residual | 9.60e-13 |

All daily carbon, observation, inundation, ancillary carbon diagnostics
and discrete comparisons satisfy their gates. The independent replayed
canopy conductance has 242 half-hour discrepancies above the 1e-8
absolute threshold (0.0329% of the 735,840 values). Its maximum
per-arm relative L2 error is 8.04e-13. The strict raw conductance check
therefore records a failure for each arm, and the validation CLI returns
nonzero after preserving all results. The same threshold is retained in
the reports and tests.

The site 109 `mixed_lo` maximum raw conductance discrepancy occurs on day
583, half-hour 26. At that row, `humrel` is 0.0007504926055366277.
Replayed dawn LAI, vegetated fraction and Vcmax differ from the physical
values by −4.996e-16, −3.331e-16 and −7.105e-15 respectively. The original
scalar exchange at either dawn gives exactly the archived conductance
1395.4290688650128 and GPP 3.5910710545347664e-5. The isolated vectorized
C3 kernel at either dawn gives 1395.429060843217 and
3.59107106517487e-5, exactly the replayed outputs. The conductance
discrepancy is reproduced with identical physical entries and is a
scalar/vector floating-point discrepancy. In the native Yin solution,
the `gs` division by `leaf_ci-ci_star`
(`jax_orchidee/sechiba/diffuco.py` 2772–2780) can amplify small arithmetic
differences. The other investigated row, site 359 `base` day 753,
half-hour 41, has raw archived conductance 6962968.6126773115. The
original scalar exchange reproduces this at its physical dawn. Its scalar
value changes by −1.98e-7 when evaluated at the independently replayed
dawn, whose Vcmax differs by −4.263e-14. The replayed vector value differs
from the recorded value by −1.83e-7.

The original formulas remain unchanged. The two probes are diagnostic
readbacks using physical and replayed dawn values, outside the recursive
scan. GPP and all daily trajectories meet the original numerical gate.
The raw conductance threshold remains unmet, as explicitly recorded above.

These results support the sufficiency of the five fields as a conditional
boundary for the living carbon recurrence across the tested arms. The
fields depend on the original physical water and energy pathway and are
provided here as observations. Free-running accuracy, feedback errors,
physical water and energy conservation and parameter-gradient accuracy
with predicted boundaries require separate evaluation.

## Evidence and reproduction

Run from the research checkout using the ORCJAX environment, CPU 12,
`PJRT_NPROC=1`, JAX 0.10.1 x64 and a task-specific temporary compilation
cache. Use a fresh output directory. The reported job peaked at 607.99 MiB
of working set with process CPU time 11.22 s and wall time 11.95 s. These
include loading the portable inputs, reading labels, compilation,
synchronized computations, comparisons and result serialization.

```powershell
$env:PJRT_NPROC='1'
$researchBase='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/compact_20261219'
$replayCache='E:/ORCHIDEE-MAN-JAX/tmp/horizon_20261219/daily-replay'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.daily_replay --root 'E:/ORCHIDEE-MAN-JAX' --cache $replayCache --cases "$researchBase/cases" --targets "$researchBase/daily/development" --output "$researchBase/daily/replay-rerun" --cpu 12
```

The research checkout HEAD is `612b87553fd0c37c7882127bc81e94cf8d04b5c9`
and physical `jax_orchidee` tree is `6219279e75803ed1d36847771e56e18689a55001`.
The replay script SHA-256 is
`30d602a7fce997fda90f0de3a31a6cc16ff6cca6189ebe7957aec787a0662832`.
The original report is in `$researchBase/daily/replay/run.json`, SHA-256
`cf08963319a455a35522e298d49b092b8888925547d9fbb232257d06586dc5af`.
It records the full checked source identities, package and arm hashes,
per-field and per-axis maxima, indices and values at the worst errors,
the annual source/replay GPP and NPP sums, respiration sums, biomass
endpoints, activity counts, annual tidal controls, clock, timing and
failed threshold fields. The corresponding per-site, per-arm `*.npz`
readbacks contain the replayed daily carbon states and observations,
original `new_year` flags, computed inundation and dawn controls, and
C3 half-hour output and masks. Individual digests are in `run.json`.

`$researchBase/daily/replay/gs-scalar-probe.json`, SHA-256
`f55aed15673369124c47138b5c4ba3d17fc946148243c5691368f05822e62ad3`,
records the two local diagnostics, their executable Python source,
input readbacks, source hashes, and measured peak of 611.50 MiB. The
earlier vector-only probe is preserved as `gs-probe.json`.

`tests/test_monthly_daily_replay.py` separately checks the entry/exit
boundary alignment, endogenous plant and inundation carry across annual
seams, rejection of a non-consecutive clock by checkify, and strict
conductance and discrete comparison reporting. Both tests passed on
CPU 12 in 2.62 s, peak working set 283.54 MiB.
