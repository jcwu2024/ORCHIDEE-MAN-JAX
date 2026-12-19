# Portable first-round error-weighted estimation

`hybrid_metric.py` exports the first-round frozen `roots_joint` training
error Cholesky factor and uses it with an independent numerical forecast
bundle. It preserves the original `error_metric.solve` objective and
the physical parameter coordinates of `hybrid_observe`.

## Produce the factor side bundle

From the research checkout, in the existing ORCJAX environment, run:

```text
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.hybrid_metric pack \
  --freeze <decision/frozen.json> --metric <error/roots_joint> --output <new-factor-directory>
```

Packing verifies the first-round selected winner through
`error_metric.selected` and `daily_bundle.authorization`. It reads the
original training-period error report through `error_metric.load`, which
verifies its complete receipt, source, training population, original
archive digest and numerical covariance/factor identity. The following
identities are also fixed to the published first-round receipts in
`SPATIAL_FREEZE.md`:

| Original artifact | SHA256 |
| --- | --- |
| Freeze | `90adee60e6b46fb60fb88f2846846153dadb57942f985449a7404695990b45be` |
| Rooted fit report | `0d4f44ea1234b987fa7c81375439ca8caacbe2852e70eb32c3a51cadebff6704` |
| Step-730 weights | `bccb2231553c8e94b8c54528edd457fe3cc09543677ba8c2cc06262683978065` |
| Training assessment | `c0d666eb4afe6ff551a1094471d5561a6f2dd6730b86e6571f8616978e6fca11` |
| Error report | `04ceaa4fe94d0aec8ef70aba2e9c6303ed2aae6c160795c033c577fb49318d45` |
| Original error archive | `bbc15148c3a844f283a9b868800c46ebb46a070456bd884bd3bac1a05de47779` |

The side bundle contains two files, `factor.npz` and `manifest.json`.
The numeric archive contains just the original `factor` array, a finite
78×78 float64 lower-triangular Cholesky factor with positive diagonal.
The manifest records its file checksums, the minimal selected candidate
fingerprint and freeze receipts, original report and archive digests,
source identity, the ordered observation coordinates and fixed prior.
The original residuals, covariance, assessment/fit reports, historical
paths, teacher samples and training directory are excluded from the
delivery. The independent canonical raw factor SHA256 (little-endian
float64 in C order) is fixed in the code:

`5a8168a21c44f891924a5ff5582a5994a5be293c99eebfd50b94d0181f5733ec`

Consequently, changing the numeric factor and rewriting its new file
checksum in a manifest still fails the independent numeric identity
check. The separate manifest SHA printed by packing provides a
verification receipt for the entire side bundle.

## Independent solve

Run in ORCJAX CPU x64 with single PJRT, OMP and BLAS threads:

```text
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.hybrid_metric solve \
  --bundle <independent-rooted-delivery> --factor <factor-directory> \
  --observations <monthly.csv> --root . --cache <task-cache> --cpu 12 --output <new-output>
```

The only numerical inputs are the forecast bundle, factor side bundle
and the user's independent observation CSV. The rooted bundle must
match the exact frozen `roots_joint` candidate, original step-730
weight/report identity, authorization, current forecast sources, and
physical tree. The factor loader checks the numeric archive and pinned
factor value digest, original fixed metric receipts, source identity,
complete ordered axes and prior. Neither training nor a freeze file is
needed by the independent solver.

The CSV has exactly the five fields `year,month,variable,value,sigma`,
and its columns and rows may be in any order. The operator requires all
78 distinct frozen coordinates, using only these three source years:

- 1963, 1964 and 1965 January–December mean daily `GPP`.
- Each year's January–December mean daily `Ra` (autotrophic respiration).
- Each year's December-end `AGB` and `BGB`.

The reader canonicalizes each year's observations to twelve GPP,
twelve Ra, December AGB and December BGB, in that order, before solving.
Every coordinate must occur exactly once. Duplicate, missing, outside
date, invalid channel, nonfinite value and nonpositive or nonfinite
sigma are rejected. Fluxes and stocks use the native units documented
by `HYBRID_OBSERVE.md`; `sigma` is supplied in the corresponding native
unit. The factor is specific to the first-round 78-axis training error
model. For other years, channels or sparse data, use `hybrid_estimate`
with its uncorrelated observation-error objective.

The prepared observer uses exactly the 1963–1965 prefix and four
direction JVPs across all three years. The original `error_metric.solve`
computes

\[
 r=(y-o)/\sigma,\qquad w=L^{-1}r,\qquad
 J=\tfrac12 w^Tw+\tfrac12\sum_i\big((q_i-1)/\sigma_{p,i}\big)^2,
\]

where the fixed training factor satisfies
\(LL^T=I+\operatorname{mean}(r_{\rm train} r_{\rm train}^T)\).
The same triangular solve acts on the standardized four-column
prediction Jacobian. The prior is centered at one with the original
four uncertainty scales 0.10, 0.25, 0.10 and 0.15. The original four
multiplier bounds, all-ones initial vector and 40-evaluation TRF budget
are retained. There is no change to the original source-model gates.

The estimator retains its original evaluated initial and final
predictions. `run.json` records the source and input identities, solver
status, active bounds, evaluation counts, full proposal history, native
physical parameter values, initial and final weighted data and prior
loss contributions, gradients and data-only rank/condition diagnostics.
Compilation, synchronized model calls, weather preparation and total
solver costs are recorded separately. As in `hybrid_estimate`,
`parameters.csv`, `observations.csv` and `estimate.npz` provide the
physical-coordinate readback, complete monthly predictions and
derivatives, and selected initial/final observations and standardized
residuals. The observation output is in the canonical frozen order.
`weighted.npz` additionally saves initial and final whitened residuals,
whitened multiplier/physical Jacobians and total multiplier gradients.

The fixed training error covariance is an estimate under the original
training-domain assumptions. This independent solve preserves that
objective and does not recalibrate it using external observations.
Record the returned model parameter vector and its local data rank for
later independent prediction or interpretation.

## Portable tests

The tests build their own synthetic original metric and freeze receipts
in temporary directories and temporarily replace the fixed expected
digests for those tests. The actual `error_metric.selected` and `load`
functions receive those synthetic inputs. They verify factor-only
publication, exact receipt matching, rejection after original report or
freeze changes, rejection of a changed factor even with a recomputed
manifest checksum, CSV order independence and failure for incomplete or
wrong coordinates. A synthetic three-year linear observer with a known
error-weighted MAP solution exercises the unchanged `error_metric.solve`
and checks its recovered vector, transformed Jacobian, cost and prior
separation. Four tests passed under ORCJAX CPU 12 x64 with one thread.
No original training, validation or test scientific data was accessed
for the implementation and lightweight tests.
