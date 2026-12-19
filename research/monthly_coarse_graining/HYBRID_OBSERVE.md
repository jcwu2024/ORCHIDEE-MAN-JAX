# Independent monthly observation operator

`hybrid_observe.py` evaluates an independently supplied verified
`daily_bundle` for the `daily` or `rooted` backend. It consumes the
bundle's numerical initial state, atmospheric sequence and frozen weight
packet. The four physical parameter multipliers are the only adjustable
inputs to the observation operator. The public prediction transition,
source clock, annual opening, biological state, hard carbon and supply
gates, and the original fixed empirical parameter-dependent inputs are
retained. There is no parameter fitting in this entry point.

## CLI

From the research checkout in the ORCJAX CPU x64 environment with one
PJRT and BLAS thread, run:

```text
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.hybrid_observe \
  --bundle <delivery> --root . --cache <task-cache> --cpu 12 \
  --output <new-output> --scale 1 1 1 1
```

The optional `--years N` selects N complete no-leap calendar years from
the beginning of the source sequence. The default is the complete
bundle; an incomplete final source year requires selecting a complete
prefix. The four scale values follow the original physical order
`VCMAX25`, `MAINT_RESP_SLOPE_C`, `ALLOC_MIN`, `RESIDENCE_TIME`. The source
parameter units in that order are µmol CO₂ m⁻² s⁻¹, K⁻¹, fraction, and
years. Positive finite multipliers and the original `ALLOC_MIN <= 0.8`
gate apply. The original parameter values are recorded along with the
scaled physical values. `ARJV` remains the fixed case value, consistent
with the existing independent runners' physical coordinates.

Before computing the trajectory, the operator calls
`daily_bundle.validate` with the recorded bundle authorization and
current source identity, and reloads the numeric physical case through
`compact_package.load` and the checkpoint through the backend's actual
weight loader. Only a bundle that passes the existing full payload,
physical tree, decoder and source checks is admitted. The source hashes
and bundle payload are checked again after the evaluation.

## Sampling and derivative coordinates

The source's no-leap dates follow January to December with month lengths
`31,28,31,30,31,30,31,31,30,31,30,31`. Each year has 365 source days and
48 source steps per day. The seven reported monthly channels, in order,
are:

| Variable | Monthly sampling | Native unit |
| --- | --- | --- |
| `GPP` | Mean daily GPP | g C m⁻² d⁻¹ |
| `NPP` | Mean daily NPP | g C m⁻² d⁻¹ |
| `AGB` | Last day of month | Mg dry matter ha⁻¹ |
| `BGB` | Last day of month | Mg dry matter ha⁻¹ |
| `resp_maint` | Mean daily maintenance respiration | g C m⁻² d⁻¹ |
| `resp_growth` | Mean daily growth respiration | g C m⁻² d⁻¹ |
| `Ra` | Mean daily maintenance plus growth respiration | g C m⁻² d⁻¹ |

The same trajectory also yields a legacy array in the existing
`daily_inverse.observe` order. Each year contributes 12 monthly GPP
values, 12 monthly Ra values, and December-end AGB and BGB. This is
26 values per year, flattened in chronological yearly order. The
legacy output has matching derivative arrays.

Encoding atmospheric weather is independent of the four physiological
parameters. Each 365-day weather block is encoded once using the actual
model encoder under the fixed weights and normalization. An outer
`jax.lax.scan` runs the sequence of complete years with a rematerialized
annual transition, and the source `module.scan(remat=True)` performs
the daily steps. Every year receives the full prior ending state.
The annual gate remains in the original model. Neither its encoder nor
the numerical initial state is regenerated for a parameter proposal.

For monthly estimate \(y(q)\), the physical parameter vector is
\(\theta=q\odot\theta_0\). A single checked compiled call uses
`jax.vmap(jax.jvp)` to evaluate all four multiplier-coordinate basis
directions through the complete time sequence. The multiplier Jacobian
is \(J_q=\partial y/\partial q\), and the physical-coordinate Jacobian is
\(J_\theta=J_q/\theta_0\) column by column. These are local automatic
derivatives of the checked hybrid at the given admissible multiplier
vector, including its evolving memory, complete plant state and annual
transitions. Piecewise model branches retain their original derivatives.

## Sparse observations and loss gradient

Optionally add `--observations <observations.csv>` to the same command.
The CSV header is exactly `year,month,variable,value,sigma`. The year
and month identify a sample in the requested complete-year prefix, and
the case-sensitive variable names follow the table above. Values must
be finite and `sigma` must be finite and strictly positive, in the same
unit as that observation. The sample dates may be unordered, years may
be absent, and the channels may be mixed. Repeated rows are treated as
independent supplied observations and retained in their original order.

Given observations \(o_i\) and errors \(\sigma_i\), the scalar objective
and its local residual are

\[
L(q)=\frac12\sum_i\left(\frac{y_i(q)-o_i}{\sigma_i}\right)^2,
\qquad r_i=\frac{y_i(q)-o_i}{\sigma_i}.
\]

`jax.value_and_grad` differentiates this scalar with respect to the same
four multipliers through the complete checkpointed time sequence. The
gradient is independently checked against \(J_q^T(r/\sigma)\), using the
selected Jacobian rows. The scalar is also recomputed from the selected
predictions and residuals. The agreement gate is relative `1e-8`,
absolute `1e-9`; the discrepancy and both coordinate gradients are
recorded. The supplied observations affect only that scalar and gradient,
not the simulated state, the Jacobian or the selected physical parameters.

## Reusable Python interface

The compiled interface can be reused within one process after the
existing `runtime(args)` setup establishes the selected CPU and package
identity. The `load(bundle, ident, physics, years=None)` function returns
an `Observer` and admission/encoding provenance. For example:

```python
from research.monthly_coarse_graining import hybrid_observe
import numpy as np

observer, provenance = hybrid_observe.load(bundle, ident, physics)
result, timing = observer.evaluate(np.ones(4))
result2, timing2 = observer.evaluate(np.array([1.01, 1.0, 1.0, 1.0]))
sparse, input_sha = hybrid_observe.read_observations(csv_path, observer.years)
loss, loss_timing = observer.loss_gradient(result.scale, sparse, result)
```

`result.estimate` has shape `(Y, 12, 7)`. Both Jacobians have shape
`(Y, 12, 7, 4)`. Each `evaluate` checks the supplied multiplier, and
subsequent calls with the same prepared object reuse the existing
executable, source weather and numerical initial state. `Observer.observe(q)`
is the pure JAX multiplier-to-monthly function for a caller's own
transformations. As with the source model scans, apply `checkify` before
JIT to preserve their checked gates. Optional `loss_gradient` reuses
the supplied evaluation at the same multiplier, or evaluates it when
none is supplied. Loss executables are reusable at the same number of
observation rows with new row indices, values and error scales.

## Outputs

`monthly.npz` contains the numeric calendar, selected multipliers,
baseline and physical parameter arrays, monthly predictions,
multiplier/physical Jacobians and legacy 26-coordinate arrays.
`monthly.csv` provides every month and channel with its unit, value,
four multiplier derivatives and four physical-coordinate derivatives.
If observations are supplied, `loss.npz` contains the selected indices,
observations, errors, predictions, standardized residuals, scalar loss,
both gradients and the Jacobian contraction. `residuals.csv` provides
the original observation rows and their selected predictions and residuals.
`run.json` records the source and bundle identities, authorization,
physical coordinates, dates, checksum of the input CSV and output
files, weather encoder and model compile/call timings, CPU and wall
time, peak working set, and gradient agreement.

## Independent evaluation evidence

Three previously published and frozen numeric deliveries were admitted
and evaluated at the unchanged base parameter multipliers. The inputs
were `independent/joint-6y/bundle`, `independent/rooted-6y/bundle` and
`independent/rooted-48y/bundle` under
`outputs/research/monthly_coarse_graining/shared_20261219/`. The input
bundles passed their current public `daily_bundle.validate`, case-loader
and weight-loader checks. The three cases have 2190, 2190 and 17,520
source days, respectively. The proof uses only those delivered numerical
inputs and the corresponding existing independent public daily forecasts
for arithmetic comparisons. No external assimilation experiment or
teacher targets were read.

Each test CSV contains six sparse, mixed-channel values created by
adding prescribed small offsets in units of the chosen strictly positive
synthetic standard errors to its public predictions. The CSVs and
construction receipts are under `independent/observe_inputs/`. They
exercise the arithmetic objective and complete reverse gradient without
optimizing parameters or treating the synthetic error scales as measured
uncertainties. The expected scalar is 0.25375 in all three cases.

| Delivery | Site | Monthly values / Jacobian entries | Source clocks |
| --- | --- | ---: | --- |
| `joint-6y` | `021.0-111.0` | 504 / 2016 | 35040–140160 |
| `rooted-6y` | `131.0-091.0` | 504 / 2016 | 35040–140160 |
| `rooted-48y` | `021.0-111.0` | 4032 / 16128 | 35040–876000 |

The first comparison independently reduced every monthly channel from
the existing public daily forecasts using the known month lengths and
checked the complete sequence of daily source clocks. A separate
application of the existing `daily_inverse.observe` checked every legacy
coordinate. The new operator's CSV and NPZ values and both Jacobians
also agree entry by entry, and the physical chain-rule division by the
baseline parameter values is exact. The maximum absolute differences
against the public monthly and existing legacy projections are below.

| Delivery | Public monthly estimate | Existing legacy 26 | Sparse scalar | Reverse vs JVP contraction |
| --- | ---: | ---: | ---: | ---: |
| `joint-6y` | 1.7764e-14 | 1.4211e-14 | 0.2537500000000033 | 7.6916e-13 |
| `rooted-6y` | 1.7764e-14 | 1.0658e-14 | 0.2537499999999985 | 2.3803e-13 |
| `rooted-48y` | 1.2790e-13 | 9.9476e-14 | 0.2537500000000162 | 1.9629e-13 |

The full rooted 48-year operator's multiplier-gradient vector is
`[-7.51615074064068, 0.0959426371485394, -1.46419806732173, -6.03210820959441]`.
All gradient components are finite, and the agreement gate passes for the
three complete checked trajectories. The observed forward differences
are roundoff-level and are recorded per channel. A six-year prefix of
the same 48-year bundle was also computed twice with one prepared
observer. All 504 predictions and both 2016-entry Jacobians were
bytewise identical across the two calls and to the corresponding exact
prefix of the full 48-year result. The second call reports
`build={"reused": true}` and uses the originally encoded weather.

These runs used the research checkout under ORCJAX Python 3.11.15,
JAX 0.10.1, NumPy 2.4.6, Windows AMD64, x64, logical CPU 12 and one
PJRT/BLAS thread. Inputs remained within the original prediction gates.

| Delivery | Four-direction JVP CPU / wall (s) | Sparse reverse CPU / wall (s) | Total CPU / wall (s) | Peak MiB |
| --- | ---: | ---: | ---: | ---: |
| `joint-6y` | 0.796875 / 0.815465 | 1.390625 / 1.444989 | 29.546875 / 30.545445 | 692.59 |
| `rooted-6y` | 0.96875 / 0.972828 | 1.53125 / 1.635937 | 32.328125 / 33.600975 | 730.30 |
| `rooted-48y` | 7.609375 / 7.804391 | 12.984375 / 13.129637 | 51.34375 / 52.793918 | 959.08 |

The three CLI forecasts consumed 113.21875 CPU seconds total including
bundle checks, encoding, compilation, derivative evaluations, checks and
publication. The separate 48-year-bundle prefix/reuse proof used 9.734375
CPU seconds and 565.85 MiB peak. Its repeated compiled JVP calls used
0.90625 and 0.953125 CPU seconds. Every forecast preflight free virtual
memory exceeded 9 GiB, and the maximum recorded peak was below 1 GiB.

The complete output directories are `independent/observe_joint_6y/`,
`independent/observe_rooted_6y/`, and `independent/observe_rooted_48y/`.
`independent/observe_comparison.json` contains the independent fieldwise
checks, input and output SHA256 values, timing and gradient data. Its
SHA256 is `fb64e5ce7e6d6de2e34b57f2de4f451c741189eb304c519501031f0662755c09`.
`independent/observe_prefix_reuse.json` records the prefix and repeated
call control with SHA256
`f1771c15006a2e957688d8694f4a73639aaad7c41d5b3b97f8d0b31168db0d66`.
The independently verified observation-operator source SHA256 used in
these results is
`ddae1e8089bef22f5d4f6aff0008720d586c217895fb953ce42d5e4d553ba594`.

Four portable tests also passed, exercising month sampling and the old
26-coordinate projection, a continuous synthetic checked trajectory
with a known derivative through three years of carry, independent sparse
VJP, repeated executable use, source-clock failure and CSV admission.
Ruff check and formatting check passed.
