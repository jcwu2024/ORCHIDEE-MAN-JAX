# Independent daily mineral-water ledger runner

`ledger_run.py` forecasts from a single numerical physical case and a
selected `ledger_decoder` checkpoint. The initial total mineral liquid
water comes from the physical initial profile. During the forecast the
model carries a daily total liquid amount and the entering actual soil
evaporation state together with the complete `flux_model.State`. It uses
`ledger_model.begin`, `ledger_model.encode` and the public checked
`ledger_model.scan` with its strict nonnegative-soil-water domain.
No teacher daily labels or plant history enter the forecast.

## Block and disk continuation

The independent runner uses the same numeric package, CLI, physical
parameter scales, clock/annual flags, cache signature and strict numeric
restart schema as `flux_run`. The cache key includes the complete argument
pytree, leaf shape, dtype and weak typing. Atmospheric inputs, physical
parameters, current state and weights are dynamic. A block continues its
preceding state on the selected device, then the full daily packet and
state are transferred and checked for nonfinite values.

The additional restart leaves are `column.soil_mm` and `column.ae`.
The latter is the last source-step actual bare evaporation used at the
following day's first step. The earlier `flux_run.continuation` verifies
the exact prior daily packet, source clock, report snapshot, complete
named-tree schema and immutable continuation contract. Restoring a state
preserves its full canopy, total mineral store and signed entering ae.

The original training report is read once. Its selected saved weight
packet is checksummed and assembled with those exact report bytes in a
short-lived task temporary directory. `ledger_decoder.load_fit` loads
that snapshot and enforces all original training source hashes and
checkpoint restoration rules. The immutable training contract, numeric
weight digest, step, physical parameters, source files and case receipt
bind every continuation. An explicit step can be held fixed while the
development report advances. Each run retains the exact read report as
`fit-run.json`; no completion marker is manufactured. The selected weight
digest and every recorded source digest are checked again on completion.

Run using the existing ORCJAX CPU x64 environment with one logical core.
For example, a CPU 0 forecast of 400 source days in blocks of size 137:

```text
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.ledger_run \
  --root E:/ORCHIDEE-MAN-JAX --cache <task-cache> --case <numeric-case> \
  --fit <column-fit> --step 5 --output <new-output> --cpu 0 --block 137 --days 400
```

`--resume <previous-output>` continues from an independent run directory,
and `--days` counts source days from that exact cursor. The optional
`--scale` values follow `VCMAX25`, `MAINT_RESP_SLOPE_C`, `ALLOC_MIN`,
`RESIDENCE_TIME` in that order. Each run publishes `daily.npz`, `final.npz`,
`fit-run.json` and `run.json` in a new exclusive directory, with independent
loading, compilation and synchronized execution timings.

## Signed water balance and mineral amount

The forecast retains `flux_run.audit` for source clock, carbon, canopy,
rain, and the prior feedback inputs. The additional daily fields from
`ledger_model.Record` are total mineral `soil_mm`, actual integrated soil
evaporation `soil_ae`, actual gated root `uptake`, `runoff`, `drainage`, and
the model's signed `water_residual`. The actual evaporation and root uptake
are the quantities entering the mineral balance. The predicted energy
boundary's bare evaporation and transpiration remain separately available.

The independent audit recomputes both daily balances, including the
starting stores. With mineral store (W), interception store (S),
ground delivery (G), actual soil evaporation (E_s), root uptake (U),
runoff (R), drainage (D), wet evaporation (E_w), and precipitation (P):

\[
\epsilon_{soil,d}=W_d-W_{d-1}-G_d+E_{s,d}+U_d+R_d+D_d
\]

\[
\epsilon_{water,d}=W_d-W_{d-1}+S_d-S_{d-1}+E_{w,d}+E_{s,d}+U_d+R_d+D_d-P_d.
\]

The independent mineral and combined maxima and the model-reported
water-residual maximum must be below `1e-8` mm. The independently formed
cumulative residuals are reported. Soil evaporation, uptake, wet loss
and ground delivery retain their signs. Runoff and drainage must be
nonnegative. Every daily mineral amount must be nonnegative and within
the source-grid saturation capacity, and must match the saved final
mineral amount at the last day. The strict model raises a checked error
on a negative mineral amount, including between computational blocks.

The model reports the USDA2 uniform-MCR amount using the source's nodal
weights `(dz[i]+dz[i+1])/2` (zero after the final node) on the warm 11-node,
2-m mineral grid. Daily ending stores below that amount are enumerated
with their exact source clocks and mm deficits, the maximum and sum of
deficits, and the initial deficit. These diagnostics leave the numerical
store untouched. The total liquid ledger does not resolve the vertical
CWRR distribution or a layerwise residual water bound. The below-MCR
diagnostics therefore cannot establish equivalence to a physical profile.

## Shared assessment

`ledger_assess.Ledger` uses the existing `shared_assess.run` interface
and the same completed-training provenance and frozen validation/test
selection guard. It verifies the selected weight receipt, starts each
site and arm from the case's physical initial state, forecasts with the
public strict scan, and returns complete daily fields, final state,
audit and timings. Original model checked errors and audit numerical
failures produce explicit failed arms in the shared evaluator. It uses
the established forecast-before-score protocol and unchanged carbon metrics.

## Portable validation

Four independent runner tests passed on ORCJAX CPU 0 with x64 and
one PJRT/BLAS thread. They include signed mineral/combined ledger closure,
MCR deficit reporting and domain/audit rejection, full numeric nested
restart and missing ae rejection, checked JAX block state carry and cache
reuse with negative-water failure, fixed checkpoint provenance as a report
advances, model-source mismatch rejection, and shared adapter failed-arm
propagation. No validation/test site data or teacher labels are used.

### Independent 400-day development-checkpoint restart proof

The base arm of training site `189.0-093.0` begins in 1963 at source
clock 35040. The case receipt is
`ebccc32d797316de3986b0001d3f8b5ffde33c53e0704f39c0611af16053599a`.
The original fit was `shared_20261219/pilot/ledger_w1`. Its completed
step-10 report (SHA256
`70f54a3e653c91b3209f7b15a4b05289e9b51dbd2a90ca316fc4c2dbe9b7d80b`)
and selected step-5 packet (SHA256
`84d101d1336147f337782af89a3baa1e3f345ebab7fc5adb237d15660f881176`)
were copied unchanged to `tmp/horizon_20261219/ledger-run-proof-fit`.
No training completion marker was created. All runs use this same
snapshot and the checkpoint digest was checked against the original
training file. The runner/model/decoder SHA256 values are respectively
`2c99c26576c36419aa23b0d84254e2bf2d63dd7bae8a6a7760933596d5f91a5f`,
`999e040f4c04b299f5db134cf91009b8827776cb116a2a537487149fb886bbb8`, and
`d7878c83cf508f500e2883c2dcb447ce17e0c2834c259bf0c26a76ef81ccee72`.
The runtime is ORCJAX Python 3.11.15, JAX 0.10.1, NumPy 2.4.6, Windows
AMD64, x64, single logical CPU 0 and one PJRT/BLAS thread.

| Run | Block days | Source clocks | Synchronized CPU / wall (s) | Peak working set (MiB) |
| --- | --- | --- | ---: | ---: |
| `whole` | 400 | 35040–54240 | 0.140625 / 0.135703 | 548.29 |
| `chunked` | 137, 137, 126 | 35040–54240 | 0.1875 / 0.170366 | 610.28 |
| `part-A` | 137, 137, 91 | 35040–52560 | 0.171875 / 0.172806 | 624.71 |
| `part-B` (disk resume) | 17, 17, 1 | 52560–54240 | 0.03125 / 0.030234 | 596.48 |

The 400-day whole and chunked forecasts are bytewise equal in all 41
daily fields (18,400 values) and all 31 final-state fields (123 values).
The disk continuation with blocks `137,137,91,17,17,1` differs from the
single 400-day block only on the final day in `runoff` and `drainage`
(maxima `5.421010862427522e-20` and `6.938893903907228e-18` mm) and in
one final memory component (`1.1102230246251565e-16`). The final soil
amount and entering ae are bytewise identical. The matched block-schedule
control passes the state directly in memory at the same day-365 seam
and starts a new compilation cache for each interval. It agrees byte
for byte with both independently published disk intervals in every daily
field and final-state leaf. The differences therefore depend on the
block compilation shape. The disk continuation preserves the exact
numeric state on this trajectory, including the state at clock 52560
immediately before the 1964 source opening (soil 307.0899314062822 mm,
ae `2.360311790807261e-05` mm).

All four independent runs passed carbon, canopy, mineral and combined
water audits. The whole forecast has maximum live-carbon/NPP residuals
`4.79366546457527e-13` / `2.7755575615628914e-16` gC, daily/half-hour
canopy residuals `5.329070518200751e-15` / `4.440892098500626e-16` mm,
independent mineral/combined water residuals
`8.615330671091215e-14` / `8.526512829121202e-14` mm, and original model
water-residual maximum `8.526512829121202e-14` mm. The cumulative mineral
and combined residuals are `-2.2737367544323206e-13` and `0.0` mm.
The initial mineral amount is 337.1762157622832 mm, the final amount
237.14578565207066 mm and the daily range 235.43005133584575 to
462.9206039231968 mm, below the saturation capacity 820.00000037802 mm.
The uniform-MCR amount is 114.000000052554 mm; no day falls below it.

The 400-day actual root uptake / mineral evaporation / runoff / drainage
totals are 781.2858506787344 / 417.48894984555966 / 7.215729979810032 /
747.5223979243602 mm. Wet evaporation, ground delivery and rain are
461.44792036636846 / 1853.482498318252 / 2314.772303769132 mm. GPP/NPP
total 937.6929267537214 / 17.151836560120245, with final AGB/BGB
7.227654675691598 / 7.286727258732597. No daily GPP values are zero or
negative; 34 source half-hours have negative GPP.

All evidence is under
`outputs/research/monthly_coarse_graining/shared_20261219/ledger_run/restart-189-step5/`.
`comparison.json` (SHA256
`355c106a40b42c2295a1d2e01ec78bce757550219c1f6a31a04acf35a8f3570f`)
records all field-level comparisons, input and packet checksums, source contracts,
clocks, timing, and audit results. `same-block-control.json` (SHA256
`e3bd744a39f06f192c01d5e5bb7f5f04b444a02d9419b77d802c8eb615665d3c`)
records the matched numeric continuation control. The independent proof
uses only this admitted training case, its base parameters, physical initial
restart and atmospheric forcing. The shared assessment was not executed.
Ruff checks of the three new Python files also passed.
