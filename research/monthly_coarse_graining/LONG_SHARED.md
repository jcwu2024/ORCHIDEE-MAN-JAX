# Long shared-model base evaluation on the fixed training sites

`long_shared.py` extends the fixed long-panel physical experiment to an
already completed shared predictor's baseline four physical parameters.
The planned denominator remains the four stations 021.0-111.0,
189.0-093.0, 083.0-113.0, 313.0-079.0, in that order. A learned trajectory
is launched only over an existing admitted physical horizon from
`long_panel.py`. The 48-year physical and predefined 20-year fallback
failures for 083 remain explicit exclusions. No shorter horizon or new
station is selected, and no non-base parameter perturbation, validation or
test trajectory is opened.

## Implementation and independent predictions

The evaluator uses the public `shared_assess.Daily`,
`rooted_assess.Rooted` and `flux_assess.Flux` assessment classes. The
backend is taken from the completed training diagnostic's candidate
fingerprint. The frozen training report/complete marker, final checkpoint
step, weight hash, network metadata, candidate source and protocol
fingerprints, physical tree and training-roster membership are checked
before forecasts. The supplied training diagnostics must refer to the
same completed final checkpoint and fit path. Both their group and the
training group must be `train`.

The physical verification uses each fixed site's genuine long numeric
case from `shared_20261219/long_panel`, rechecking its atmosphere and
initial packet identities and physical control/label first-six-year
comparisons. The original final physical target hash is verified. A new
forecast is called with that long case's original `Site`, `Column`, four
base parameters and consecutive `Days`. It does not consume the physical
trajectory or previous learned predictions. The previous six-year learned
assessment is opened only for reproducibility checking. Predictor state is
initialized exactly once per site and the public simulation retains its
live end state between consecutive 1095-day blocks, including annual
firstcall flags from the source forcing packet. A full 48-year successful
forecast consists of 16 such blocks. No intermediate physical or learned
trajectory is injected. Original model checkify and trajectory-audit
failures are retained as failed rows with their original messages and
traceback. The physical 48-to-20 hierarchy is decided only by the already
completed physical experiment.

Every corresponding saved first-six-year learned daily field is compared
with the new forecast, preserving shape and dtype, requiring absolute
`1e-8` agreement with `rtol=0` on float fields and exact discrete values.
Explicit GPP zero and negative predicates, active/supplied counts, daily
carbon validity, maintenance and negative half-hour gates are also checked
when present. All original backend audit fields, including the native daily
live-carbon/NPP balance and clock, are retained. The Daily backend does
not implement an independent mineral soil water or surface energy ledger.
The Flux backend supplies its own original interception audit. The current
long run below exercised Daily; Rooted and Flux selection is wired through
their public providers and their separate long executions remain to be
performed by the corresponding candidate evaluations.

For each admitted physical/learned pair, the output contains the first six
years (1963–1968), year7 onward (1969–the available endpoint), the last six
years, the entire interval and every individual year. Each period records
physical and predicted cumulative GPP, NPP, maintenance and growth
respiration, end-period AGB/BGB, corresponding signed errors, daily
MAE/RMSE for all six fields, reference/predicted GPP-zero counts, count
error, missed zero days, false zero days and total mismatches with period
day count. The original predictor supplies its daily balance tests and
kernel CPU/wall samples. The wrapper records inclusive process time and
peak working set to date. Only these compact summaries and the exact
source identities are saved, with no additional full daily output or
model states.

The fixed research physics tree is
`6219279e75803ed1d36847771e56e18689a55001`, using ORCJAX Python 3.11,
JAX CPU x64, `PJRT_NPROC=1` and single-thread OMP/OpenBLAS/MKL on pinned
CPU20. Heavy work starts only with free virtual memory above 11 GiB.
Source evidence comes from the actual research files, particularly
`shared_assess.py`, `rooted_assess.py`, `flux_assess.py`, `daily_run.py`,
`daily_reduced.py`, `shared_data.py`, `shared_score.py` and the original
`compact_run`/`compact_package` contracts. The stale indexed main-tree graph
lacks these research paths, so their source was checked in this checkout.

## Pre candidate, completed final weights

The `cohort/pre` run completed update 1460, seed17, width24, memory48,
with weights SHA256
`0566095b94b5011c356d2d69bb6548684b23a41be9812363d98af5e431bbddad`.
The frozen fit report SHA256 is
`f94fa4ef0ec423af81e72a77d2905bc4fd9ef91c68cefa48a23538c1e417938e`.
The completed `train/pre` diagnostic matches the exact candidate source
and protocol and has report SHA256
`198d5f4cec08079d23fd06ee012408fc0d7901ead79c6dff7935cf279ecb47ae`.

All three physically admitted 48-year forecasts executed successfully
under the existing model gates. 083 was retained as `physical_failed`
with both original physical reasons. The model execution denominator is
therefore 3/4 planned, 3/3 physically admitted. Exact first-six-year
replay reproducibility was demonstrated on 70,080 corresponding learned
daily values per site (210,240 total) and 15,330 explicit gate values per
site (45,990 total), with zero differences. Original physical weather,
initial and daily prefix values were also rechecked exactly on the three
admitted comparisons. These are reproducibility results against the
stored learned training diagnostic and stored physical source separately.
The physical prediction errors are shown below.

| Site | First six years GPP/NPP % error | Year7 onward GPP/NPP % error | Last six years GPP/NPP % error | Full 48-year GPP/NPP % error |
| --- | ---: | ---: | ---: | ---: |
| 021 | +7.86 / +10.26 | +24.79 / +28.27 | +36.03 / +43.97 | +22.77 / +26.18 |
| 189 | −15.67 / −28.72 | −14.31 / −16.56 | −2.25 / −3.82 | −14.40 / −16.97 |
| 313 | +8.47 / +14.54 | +25.55 / +37.90 | +13.27 / +18.55 | +24.44 / +36.66 |

Signed full-period errors (forecast minus physical, in source units)
are preserved with the full annual histories in each compact JSON:

| Site | Cumulative GPP | Cumulative NPP | Cumulative maintenance | Cumulative growth resp. | End AGB | End BGB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 021 | 13389.75 | 9064.22 | 1045.58 | 3279.94 | 34.86 | 10.86 |
| 189 | −8596.14 | −2009.78 | −5912.80 | −673.57 | −13.16 | −4.48 |
| 313 | 8664.61 | 6153.49 | 325.18 | 2185.94 | 63.14 | 26.13 |

| Site | Full zero days physical → forecast | Zero-day gate mismatches / 17520 | Max daily live carbon closure | Kernel CPU s | Kernel wall s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 021 | 211 → 4 | 215 | 7.02e-12 | 7.86 | 7.98 |
| 189 | 0 → 0 | 0 | 3.24e-12 | 8.02 | 8.16 |
| 313 | 1695 → 1644 | 1593 | 7.98e-12 | 7.94 | 8.15 |

The 313 aggregate zero-day count is close while the actual timing differs
on 1593 days. The complete report includes those false and missed zero
counts and the first-six-year, later and last-six-year comparisons. Full
evaluation consumed 37.91 process CPU seconds and 42.60 wall seconds,
including load, prefix verification, compilation, live forecasts, summary
and audit; the total peak working set was 782.03 MiB. Three helper unit
tests passed and Ruff checks passed.

Reproducible command from the research checkout:

```powershell
$x = 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/shared_20261219'
conda run --no-capture-output -n ORCJAX python -m research.monthly_coarse_graining.long_shared --root E:/ORCHIDEE-MAN-JAX --panel E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/compact_20261219/panel --physical "$x/long_panel" --fit "$x/cohort/pre" --training "$x/train/pre" --output "$x/long_assess/pre" --cache tmp/long-panel-20261219 --cpu 20
```

The report, completion marker and one compact row per fixed station are
under `$x/long_assess/pre`. For another completed candidate specify its
matching `--fit` folder, saved training diagnostic `--training` and fresh
`--output`. The same fixed physical manifest and training-only denominator
are retained.
