# Independent flux daily runner and shared evaluation adapter

`flux_run.py` forecasts the daily flux hybrid from one numerical physical
case and one selected `flux_boundary` checkpoint. No teacher daily output,
plant history or water labels enter the forecast. The state transition is
the existing `flux_model.encode`, `flux_model.begin` and `flux_model.scan`
with the model's original `checkify` checks. The runner does not modify
the network, its weights or any of the already published physical or
daily-model evidence.

## Block and disk continuation

`simulate(values, length, cache)` takes `(site, initial_flux_state, params,
days, p, norm)` on the selected JAX device. Each contiguous driver block
is encoded with the currently selected weights inside its checked compiled
call and continues the preceding flux state. The cache key covers the
complete argument pytree, leaf shape, dtype and weak typing. Neither a
site's atmospheric values nor a particular weight array is captured in
the cache. The original source clock and annual flags remain in the
block, and annual transitions are exclusively owned by `flux_model`
and `daily_reduced.opening`. Arbitrary computational block boundaries do
not invoke another initialization or biological reset.

The disk state is the full `flux_model.State` numeric packet. It includes
plant carbon and season state, network memory, last `humrel` and `qsurf`,
inundation, source clock, surface roughness and albedo, temperature,
canopy store, old structure resistance, bare evaporation limit and the
four signed previous-day flux inputs. Numeric restoration reuses the
strict named-tree schema check in `rooted_run.restore`, with every leaf's
shape, dtype and finite value compared to the source-initialized template.
The previous `daily.npz` and `final.npz` checksums and full previous clock
sequence are verified before resuming. The cumulative run offset is
the exact source-day count and `initial_clock + 48 * offset` is checked
against the saved final state. A continuation retains the previous
`run.json` SHA in its manifest.

The runner can use an explicit saved step from ongoing development
training, as well as completed training. It reads the training report
once and restores that snapshot's selected checkpoint through the
original `flux_boundary.restore`. Model-source hashes and the saved
training contract are checked. The report, step, numeric weight SHA and
network are recorded in `fit`. The immutable continuation contract
contains the original case receipt, the physical parameter values,
source digests, step, weight digest, architecture and hash of the fit's
immutable training contract. It can continue the same selected checkpoint
while the training report accumulates newer history. Every run preserves
the exact actual bytes of its read report in `fit-run.json`, whose SHA is
also recorded and checked on continuation. The selected checkpoint file
is rehashed at run completion, and all runner source files are rechecked.
Reports and forecast NPZ packets are newly written in an exclusive output
directory. Original training artifacts and case files are read-only.

`--block` controls the computational chunk size, `--days` the number of
source days from the current cursor, and `--resume` the previous independent
run directory. The four optional `--scale` multipliers follow the fixed
physical parameter order (`VCMAX25`, `MAINT_RESP_SLOPE_C`, `ALLOC_MIN`,
`RESIDENCE_TIME`). `--step` selects an explicit checkpoint. Use the same
value when continuing a development checkpoint as its training report
advances. Run with the existing ORCJAX CPU x64 environment and a single
declared logical core, for example:

```text
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.flux_run \
  --root E:/ORCHIDEE-MAN-JAX --cache <task-cache> --case <numeric-case> \
  --fit <flux-fit> --step 5 --output <new-output> --cpu 0 --block 137 --days 400
```

The independent run's results are `daily.npz`, `final.npz`, `fit-run.json`
and `run.json`, with separate loading, compile and synchronized execution
time. Repeated executions begin from the same admitted state and require
equal numeric outputs.

## Independent ledger audit

The original live-carbon audit in `daily_run.audit` is retained, including
the six observation columns, clock, source carbon-valid field, NPP identity,
live-stock closure, final stock and finite daily fields. The additional
daily flux packet comes from `flux_model.Record`. The separate daily
canopy balance uses source signed mm quantities and the initial store:

\[
\epsilon_d=S_d-S_{d-1}+E_{wet,d}+G_d-P_d .
\]

The absolute daily maximum and the model-reported maximum half-hour
residual both must be below `1e-8`. The signed cumulative residual is
reported. Rain totals and clocks are also independently checked against
the actual source forcing. The final canopy store has to equal the last
daily record, and the saved `previous` input vector has to equal the last
day's `(transpir, wet, bare, ground)`. The last surface temperature and
bare-limit state are within the checked warm boundary domain. The audit
does not require a nonnegative canopy store or force a positive flux.

Water-flux summaries report total, summed positive and negative daily
values, negative and exact-zero day counts and minima/maxima for
transpiration, wet evaporation, bare evaporation, ground delivery and
rain. These describe the signed daily-integrated fluxes, with possible
half-hour cancellation within a day. Negative daily GPP and source
negative-GPP half-hour counts are retained as diagnostics. This does not
claim a conserved mineral-soil water balance or surface-energy balance;
those boundaries remain the model's predictions.

Each synchronized block's complete state and daily packet is checked for
nonfinite values before publication. Forecast numerical failures raise
`FloatingPointError`, while the original model's checked errors retain
their source messages.

## Shared evaluation

`flux_assess.Flux` implements the existing `shared_assess` backend
interface. Its name is `flux`, its source fingerprint includes the actual
forecast and shared evaluation scripts, and its initializer verifies
that the loaded weight receipt equals the selected checkpoint fingerprint.
Each site and parameter arm starts once from that case's physical initial
state. The backend computes the complete forecast, performs the independent
flux audit, and returns `(final_state, daily_numeric_fields, audit_and_timing)`.
It uses `shared_assess.run` unchanged for roster and train-prefix checks,
completed-training receipt, forecast-before-score order, failure counts,
the frozen validation/test selection guard and standard carbon metrics.
Prediction audit failures become explicit failed arms through the shared
`FloatingPointError` handling. Input/weight/roster checks remain outside
that exception conversion.

## Validation status

Four portable tests passed under ORCJAX on logical CPU 0, with x64 and
single-thread BLAS/PJRT settings. They cover complete nested numeric state
restoration and incompatible lineage/clock/digest rejection, an independent
signed daily canopy ledger including nonfinite and feedback mismatch
rejection, a real JAX segmented carry on a synthetic state with cache schema
reuse, and the fixed-checkpoint/read-report distinction when training
history advances plus shared adapter failure propagation. Ruff passed.
These are runner tests; they do not fit or inspect any validation/test data.

### Independent 400-day development-checkpoint restart proof

The base arm of training site `313.0-079.0` starts at the 1963 source clock
35040 and ends at 54240. The disk seam is exactly day 365 at clock 52560,
immediately before the 1964 opening. The case receipt is
`e9b24add77a60dec5322ec96d65546717d5640b99e74e57f7ebc648f97f54a03`.
The fixed `flux_w1` step-5 weights have SHA256
`e0182997567c920b5730154460ac01cc952452a5949b400baa37f02b9c63f34b`.
The evidence's runner SHA256 is
`226ee603203c43989521ece79e2542a7c05856f1db3419d01c88769d4dca0fbe`.
The run used JAX 0.10.1, NumPy 2.4.6, Windows AMD64, ORCJAX Python 3.11.15,
x64, logical CPU 0 and one PJRT/BLAS thread. All forecasts read the same
checkpoint even as the development fit report advanced from completed
step 105 to 140. Both exact report snapshots, the immutable training
contract and each forecast NPZ SHA were independently verified.

| Run | Block days | Source clocks | Synchronized CPU / wall (s) | Peak working set (MiB) |
| --- | --- | --- | ---: | ---: |
| `whole` | 400 | 35040–54240 | 0.140625 / 0.135392 | 515.34 |
| `chunked` | 137, 137, 126 | 35040–54240 | 0.125 / 0.140775 | 564.52 |
| `part-A` | 137, 137, 91 | 35040–52560 | 0.125 / 0.129444 | 592.56 |
| `part-B` (disk resume) | 17, 17, 1 | 52560–54240 | 0.015625 / 0.025482 | 551.98 |

The 400-day whole and chunked forecasts were bytewise identical in all
35 daily fields (16,000 values) and all 29 final-state fields (121 values).
The concatenated disk continuation differed from the single block only on
day 400 in six daily carbon fields (`obs`, `carbon.gpp`, `carbon.npp`,
`carbon.resp_growth`, `carbon.balance`, `carbon.available_carbon`) with
maximum absolute difference `4.440892098500626e-16`, and in the final
network memory with maximum absolute difference `2.220446049250313e-16`.
The same-block in-process control used the exact schedule
`137,137,91,17,17,1`, separated the two compilation caches, and passed the
numeric state at the seam directly in memory. Both its 365-day and 35-day
daily and final-state packets matched their disk counterparts byte for
byte. Thus the observed roundoff depends on block compilation shape and
the disk restart preserved the exact numeric state on this trajectory.

The whole trajectory had carbon live/NPP residual maxima
`4.48474590797332e-13` / `2.220446049250313e-16` gC, daily/half-hour canopy
residual maxima `7.105427357601002e-15` / `2.220446049250313e-16` mm,
zero cumulative canopy residual, no zero or negative daily GPP and 33
negative-GPP half-hours. Its GPP/NPP totals were 417.6391574990548 and
163.8903563479771, with final AGB/BGB 6.224186591821543 / 7.043689532523784.
The signed daily totals for transpiration, wet evaporation, bare
evaporation, ground delivery and rain were 296.5549909662306,
353.5150979502422, 112.81303006658301, 1365.5962722500299 and
1719.1131532494296 mm. All four runs passed the independent audits.

Evidence is under
`outputs/research/monthly_coarse_graining/shared_20261219/flux_run/restart-313-step5/`
with command, full provenance and packets in each run directory. Fieldwise
comparisons, maximum errors, checksums and timings are in `comparison.json`
(SHA256 `6e952040b04929ac22788a9f206bf5ce8a558cb81b3cc4ba67d2ba70753d0842`).
The additional `same-block-control.json` (SHA256
`884a4ee236efa1da34c5a8b4c6cffa69586c3bd1a3c9aa465ad9c293396c6a44`)
records the matched block-schedule control and its exact report snapshot.
The shared assessment was not executed and no teacher labels or
validation/test site data were read in this proof.
