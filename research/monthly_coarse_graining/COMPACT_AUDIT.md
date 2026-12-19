# Compact and native daily trajectory audit

## Comparison contract

The read-only [compact_audit.py](compact_audit.py) consumes the compact
runner's numeric package and its independently produced daily observations,
and the native runner's archived daily ledgers. It imports NumPy and hashes
files. It neither executes model transitions nor unpickles restart packets.

The numeric gate is absolute error at most `1e-8` with zero relative
tolerance for every field on every compared day. This is the existing
compact carbon comparison tolerance (see
[compact_carbon.py](compact_carbon.py), the native-field checks in the
fixture evaluation). The GPP zero/nonzero classification must also agree
exactly. The audit reports the first unequal floating-point value and the
first day exceeding the fixed tolerance, as well as all differing zero-GPP
days. The closure gates follow
[compact_run.py:126–164](compact_run.py#L126) and
[hybrid_run.py:56–75](hybrid_run.py#L56): absolute residual below `1e-8`,
except the compact energy ledger, which uses `1e-7`.

The 10 comparable daily fields are GPP, NPP, AGB, BGB, maintenance respiration,
growth respiration, live biomass, `co2_to_bm`, death transferred to litter
(`bm_to_litter`), and daily turnover. In the compact implementation the
carbon balance carries no separate `co2_to_bm` contribution, so its comparison
value is the implied zero. Any nonzero native contribution remains observable
in the field comparison. The audit recomputes the balances separately for
each model from fluxes and biomass:

- NPP closure is GPP − maintenance respiration − growth respiration − NPP.
- Native live-carbon closure is live-stock change − `co2_to_bm` + death +
  turnover − NPP. Compact closure uses the compact stock and fluxes with
  its implied zero `co2_to_bm`.

The complete compact run is also checked for finite daily fields,
carbon-transition validity, identical duplicated observations, state/clock
shape, final live-carbon stock, soil, canopy, evaporation and energy ledger
closure, and consistency of its annual summaries. Each selected native
year's complete recorded ledger is checked even if only its prefix falls
within the requested comparison. Summaries contain per-field maximum
absolute difference and location, mean signed difference, mean absolute
difference, RMSE, count of exact differences, count beyond tolerance,
endpoints and daily flux sums. The comparison archive keeps all 10 fields
from both models with the common daily source clocks.

## Provenance and time alignment

The auditor verifies the physical tree and runtime package SHA, shared
source-script SHA values, actual bundle manifest and starting checkpoint
file SHA, used run decks, configuration, effective parameters, ARJV and
active model mode. Learned comparisons also require the same native bundle,
seed, and actual weight file SHA in both archives. A control run may
originate from a compact case exported using a learned bundle because
[compact_package.py:133–158](compact_package.py#L133) disables loading the
weights in control mode. Its native counterpart is checked against the
same physical start, deck and package, with an independently verified
control bundle. The report records the case's archived weights separately
from active weights.

The compact case and weather hashes, daily and final files, native root
and annual contracts, annual metadata and daily ledger SHA values and
final restart pickle SHA values must all agree. Across native year
boundaries, the prior raw restart SHA and reported state SHA must equal the
successor's predecessor SHA and start-state SHA, and the clocks and live
carbon must continue. The native runner actually checks its trusted
restart packet's state digest when resuming; the audit establishes the
archived raw-file and reported-state chain without executing pickle.
See [hybrid_run.py:77–96](hybrid_run.py#L77) and
[hybrid_run.py:209–278](hybrid_run.py#L209).

Every admitted daily record is aligned to the same source checkpoint and
48 half-hours per day, on the native fixed 365-day source calendar. The
forcing metadata includes each year, raw forcing SHA, annual CO₂ and all
14 first-forcing field hashes. The auditor recomputes those first-forcing
hashes from the compact atmosphere NPZ, reconstructing the 48 identical
samples of static salinity and tide height. It checks the entire atmosphere
half-hour clock, annual markers and actual CO₂ array. See
[compact_driver.py:85–170](compact_driver.py#L85) and
[hybrid_run.py:99–146](hybrid_run.py#L99). The `--verify-forcing-files`
option additionally hashes the original annual DIM2 files in the
requested interval; both native and compact generators already recorded
hashes of the files they independently read.

Native root directories are supplied in chronological order. Every
requested year must have exactly one completed annual receipt containing
the required number of days; insufficient receipts are reported and cannot
supply that part of a requested interval. Multiple adequate overlapping
receipts, missing intermediate years, order reversals, malformed ledgers,
and inconsistent continuation identities fail the audit. A completed
longer native record may supply a requested final prefix. Only the years
in the interval are selected, so subsequent unfinished years in a running
native root can be present. The 359 control 29-day 1964 receipt in the
first root is intentionally omitted from the three-full-year comparison
because the second root has the unique adequate 365-day 1964 receipt.
No restart is taken from the partial 1964 run in this comparison.

## Measured comparisons (2026-12-19)

Physical tree `6219279e75803ed1d36847771e56e18689a55001`, physical package
`b3cd41866f31d9fd569d08232f307b14ae1034cafe765f7c0d6c4fb021998361`.
All three reports with suffix `-verified` also rehashed the original
annual DIM2 forcing files. The compact record closure inspections cover
its complete run (3,285 days at 109, 17,520 days at 359). The cross-model
comparisons below cover the stated prefixes of independently run native
trajectories. Parent model executions are distinct from this audit.

Maximum absolute daily differences from the definitive audits:

| Field | 109 control, 1,095 d | 359 control, 1,095 d | 109 feedback_17_C, 394 d |
|---|---:|---:|---:|
| GPP | 1.552e-11 | 1.570e-12 | 1.615e-11 |
| NPP | 1.111e-11 | 1.124e-12 | 1.165e-11 |
| AGB | 9.450e-13 | 1.954e-14 | 4.583e-13 |
| BGB | 7.070e-13 | 2.132e-14 | 3.961e-13 |
| Maintenance respiration | 1.058e-13 | 1.288e-14 | 6.584e-14 |
| Growth respiration | 4.322e-12 | 4.369e-13 | 4.531e-12 |
| Live biomass | 8.299e-11 | 2.046e-12 | 4.354e-11 |
| CO₂ to biomass | 0 | 0 | 0 |
| Death transferred to litter | 3.081e-15 | 3.886e-16 | 1.610e-15 |
| Daily turnover | 5.471e-14 | 3.886e-15 | 2.645e-14 |
| Days with zero GPP in both models | 104 | 0 | 137 |
| GPP zero-branch disagreements | 0 | 0 | 0 |

All compared fields were within `1e-8` on all 2,584 compared days, and
each exact-zero GPP classification agreed. Each comparison had nonzero
floating-point differences on its first day. For the 109 control first
day GPP, the compact/native values were 1.2240593260320074 and
1.2240593260319867; the difference was 2.065e-14. For the 359 control
first day GPP, the values were 3.0612266504538197 and 3.0612266504538206;
the difference was -8.882e-16. For the learned 109 first day GPP, the values
were 1.2250256628461813 and 1.2250256628461826; the difference was -1.332e-15.
No first-above-tolerance day occurred. The actual learned weight SHA was
`5ba4f6f248710fcf6f1d30da1121194409f3860a5e8bd62ca27b7c0846bcef42`.

The largest independent live-carbon closure residual on the entire compact
record was 9.428e-13 (109 control), 7.191e-12 (359 control), and 4.871e-13
(109 learned). On the compared native prefixes, they were 4.397e-13,
9.368e-13, and 4.555e-13, respectively. The largest NPP closure residual
on any of the full compact records was 1.333e-15. The largest compact
soil-ledger gap was 8.386e-10 and energy-ledger gap 5.736e-12.
The complete report provides annual endpoint, sum and discrepancy location
metrics rather than reducing the evidence to these maxima.

This is forward-output agreement on the exercised sites, clock boundaries,
parameter values, mode and learned weights. The audit compares archived
daily observables and ledgers. Full native trajectories, complete underlying
state equivalence, other landpoints, and parameter/weight gradient
validation require their respective evidence.

## Reproducing the audit

From the research checkout, use the existing ORCJAX environment. Results
are under the project's `outputs/research/monthly_coarse_graining/compact_20261219/audit/`.
Output folders must be new to preserve the evidence. The `-verified`
folders below were the runs of the finalized audit code.

PowerShell:

```powershell
$b = 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining'
$c = "$b/compact_20261219"
$r = "$b/roll_20261219"
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'

conda run --no-capture-output -n ORCJAX python -m research.monthly_coarse_graining.compact_audit `
  --compact "$c/span/109" --case "$c/cases/109" `
  --native "$r/B28-109-control" "$r/B28-109-control-Y23" `
  --days 1095 --output "$c/audit/109-control-3y-verified" --cpu 18 --verify-forcing-files

conda run --no-capture-output -n ORCJAX python -m research.monthly_coarse_graining.compact_audit `
  --compact "$c/span/359" --case "$c/cases/359" `
  --native "$r/B28-359-control" "$r/B28-359-control-Y23" `
  --days 1095 --output "$c/audit/359-control-3y-verified" --cpu 18 --verify-forcing-files

conda run --no-capture-output -n ORCJAX python -m research.monthly_coarse_graining.compact_audit `
  --compact "$c/learned-span/109" --case "$c/cases/109" `
  --native "$r/B28-109-feedback_17_C-v2" `
  --days 394 --output "$c/audit/109-learned-394d-verified" --cpu 18 --verify-forcing-files
```

### Longer control comparisons at the 2026-12-19 pause

Both controls passed all ten daily fields, the zero-GPP classification,
closure checks, restart continuity and rehashing the original DIM2 files.
These comparisons apply to baseline physical trajectories. They do not
test inferred parameters or the network.

| Audit folder | Calendar | Days | Max absolute GPP gap | Largest gap across ten fields | Zero GPP days in each |
|---|---|---:|---:|---:|---:|
| `109-control-9y-verified` | 2002–2010 | 3,285 | 1.413e-10 | 1.413e-10 GPP | 226 |
| `359-control-20y-verified` | 1963–1982 | 7,300 | 5.937e-12 | 2.274e-11 live biomass | 0 |

For these audits append `"$r/B28-109-control-Y4_9"` or
`"$r/B28-359-control-Y4_48"` to the respective three-year roots above,
use the day counts in the table and choose a fresh output folder.
The native 359 run stopped at the last sealed annual restart in 1982.
The 1983 directory contains only a deck and supplies no observations.
The 48-year compact physical and neural runs are complete. Direct
comparison to the native driver covers only the first 20 years at 359.

If a further native comparison is requested, retain the existing roots.
Use the [run environment](COMPACT_RUN.md) and a new output directory:

```powershell
$years = @(1..28 | ForEach-Object { 365 })
conda run -n ORCJAX python -B -m "$m.hybrid_run" --root $root --cache $cache --cpu 8 `
  --bundle "$r/bundles/359-control" --resume "$r/B28-359-control-Y4_48/1982" `
  --days @years --block 28 --output "$r/B28-359-control-Y21_48"
```

Only after 28 more annual receipts exist can the fourth root be
appended to the three already audited for 359 and 17,520 days requested.
Original DIM2 rehashing can be omitted when relying on the two archived
SHA receipts. The report records whether the optional rehash was performed.

The command exits with status 0 when all numeric and zero-branch checks
pass, 1 for numeric/zero-branch disagreement (with a completed comparison
report), and 2 for invalid or incompatible inputs (no comparison result).
Each result contains `audit.json` and `comparison.npz` with an archival
SHA value. The recorded audit command, script SHA and Python executable
identify the audit process. The first preliminary runs without raw DIM2
rehash have folder names without `-verified`; their reports remain as
earlier evidence.

The synthetic test suite `tests/test_monthly_compact_audit.py` exercises
valid complete/final-prefix selection, inadequate and overlapping receipts,
out-of-order roots, altered digests, malformed clocks and ledgers, numeric
and exact-zero classification, closure errors, raw forcing readback, and
incompatible mode, parameters or year continuation. All 19 tests pass in
ORCJAX using a CPU-18 affinity.
