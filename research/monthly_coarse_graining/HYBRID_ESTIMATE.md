# Independent four-parameter estimation from monthly observations

`hybrid_estimate.py` estimates the four existing physical parameter
multipliers of a verified daily or rooted `daily_bundle` using the
user's monthly observation CSV. It prepares the existing
`hybrid_observe.Observer` once and reuses the original daily or rooted
state transition, complete year-to-year memory, encoded weather and
compiled four-direction JVP. It uses `daily_inverse.solve` directly for
the bounded SciPy trust-region reflective least-squares solve.

## CLI

Run from the research checkout in the ORCJAX CPU x64 environment with
one PJRT and BLAS thread. For example:

```text
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.hybrid_estimate \
  --bundle <delivery> --root . --cache <task-cache> --cpu 12 \
  --observations <monthly.csv> --years 6 --output <new-output>
```

`--years N` chooses N complete no-leap source years from the beginning of
the bundle. The default is the complete source sequence. The input
CSV uses exactly `year,month,variable,value,sigma`. Its finite values,
strictly positive finite standard errors, calendar and variable names
follow `HYBRID_OBSERVE.md`. The supported channels are `GPP`, `NPP`,
`AGB`, `BGB`, `resp_maint`, `resp_growth` and `Ra`. All flux values are
monthly means of daily g C m⁻² d⁻¹, and the two stocks are month-end Mg dry
matter ha⁻¹. Rows may mix channels, have gaps in their dates, and occur
in any order. Repeated rows are treated as independent supplied
observations. At least four rows are required to estimate four
multipliers. Local rank is still evaluated on the actual error-weighted
data Jacobian, including when repeated or correlated samples lead to a
rank-deficient problem.

The initial `--scale` defaults to `1 1 1 1`. The parameter order, native
physical units and existing multiplier bounds are:

| Axis | Native unit | Lower | Upper |
| --- | --- | ---: | ---: |
| `VCMAX25` | µmol CO₂ m⁻² s⁻¹ | 0.80 | 1.20 |
| `MAINT_RESP_SLOPE_C` | K⁻¹ | 0.50 | 1.50 |
| `ALLOC_MIN` | fraction | 0.80 | 1.20 |
| `RESIDENCE_TIME` | yr | 0.70 | 1.30 |

`--limit` defaults to 40 residual evaluations and may be lowered to 1.
The source solver's TRF tolerances are `ftol`, `xtol` and `gtol`, all
`1e-8`. The physical parameter and biological gates are retained; a
failed model prediction raises its existing checked error. Actual
initial multipliers are the solver's first evaluated vector, which
may differ slightly from the user-requested initial vector if SciPy
moves a boundary point into the feasible interior. The active bound
mask records `-1` for a lower bound, `1` for an upper bound, and `0` for
an interior parameter.

The data objective is

\[
L_d(q)=\frac12\sum_i\left(\frac{y_i(q)-o_i}{\sigma_i}\right)^2.
\]

Optional `--prior <sigma>` adds the original independent Gaussian
multiplier penalty centered at one in every axis,

\[
L_p(q)=\frac12\sum_{k=1}^{4}\left(\frac{q_k-1}{\sigma_p}\right)^2.
\]

The prior scale must be positive and finite. With the default absent
prior, the objective consists only of the supplied observation rows.

## Model execution and provenance

Each proposal evaluates the prepared observation operator's complete
calendar-year sequence. The selected monthly predictions and their
four multiplier derivatives are passed to `daily_inverse.solve`, which
forms the standardized residual and divides each Jacobian row by the
same `sigma`. Its internal proposal cache uses one shared synchronized
forecast/JVP for the residual and Jacobian asks at the same proposal.
The independent wrapper retains each actual evaluation, allowing both
the initial and returned final predictions to be reported without an
additional forecast. It verifies that the final reported model vector
was evaluated inside the stated optimization budget.

The numerical physical case, weights, exact original and derived fit
receipts, authorization and source fingerprint are admitted through the
same `hybrid_observe.load` and `daily_bundle.validate` calls as an
independent forecast. The requested parameter scales change the four
source physical parameter values and keep the original model's fixed
state/forcing inputs. There is no source panel access, teacher target
access, use of training labels or data-dependent construction of
observation error scales. The exact input CSV digest and the original
bundle payload are rechecked before publication.

The solver's existing local diagnostic includes singular values, rank,
condition number, weakest multiplier direction and the linearized
standard error when the selected data Jacobian is full rank. These are
local results in the supplied observation-error coordinate system. The
initial and final data objective, prior contribution, total residual
objective, standardized RMS, local rank and gradient are recorded
separately. A maximum-evaluation stop is reported with the evaluated
final result and `budget_exhausted=true`; a positive SciPy status is
reported as numerical solver success.

## Output and reuse

`run.json` includes the exact bundle and CSV provenance, runtime and
source identities, four parameter bounds, requested initial vector,
evaluated initial and final physical values, solver status, active
bounds, complete proposal history, budget and timings. The synchronized
forecast/JVP calls are timed separately from compilation, local adapter
work, total trust-region solve, weather encoding and loading. Every
recorded proposal includes its multiplier vector, cost, local data
condition diagnostic and gradient infinity norm.

`parameters.csv` contains the baseline, initial and final multiplier
and native physical values and the active bound status for each axis.
`observations.csv` preserves the original CSV row order and includes
both predictions and standardized residuals. `estimate.npz` includes
both complete monthly estimates and Jacobians, selected rows and
residuals, baseline native parameters and bounds, initial and final
multipliers and physical values. The exact final multiplier vector or
its corresponding physical parameter vector can be returned to the
user for an independent forecast with the published model. The script
does not access an original physical model replay.

From a prepared `hybrid_observe.Observer`, the reusable Python
function is `hybrid_estimate.estimate(observer, sparse, q0, limit=40,
prior=None)`. It returns a solver/report dictionary and the already
evaluated initial and returned final `hybrid_observe.Evaluation`
objects. `hybrid_observe.read_observations` provides the sparse packet
in the same coordinate order as the calendar operator.

## Same-hybrid numerical control

The development check uses the admitted numeric delivery
`independent/rooted-48y/bundle`, site `021.0-111.0`, frozen rooted step
730, and the six complete source years 1963–1968. A separate process
first evaluated `hybrid_observe` at the prescribed combined multiplier
vector `[1.06, 0.88, 1.05, 0.92]`. Its monthly GPP, Ra and December-end
AGB/BGB values supplied 26 rows per year, with no additional random
noise. Errors were assigned once using `daily_inverse.normalize` on
the synthetic target coordinates. These error scales serve this
arithmetic check and do not represent scientific measurement errors.
The resulting standalone CSV has 156 unique rows and SHA256
`18d0d4617e2137163f58fe9812bd23443968b0fa333e1bc5901bf434d91061f7`.

A different process then ran the independent estimator with only the
same bundle, six-year selection, the CSV and the initial all-ones scale.
It was not given the prescribed target multipliers or the target
prediction NPZ. The solve used the default absent prior and 40-evaluation
budget:

```text
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.hybrid_estimate \
  --bundle <independent/rooted-48y/bundle> --root . --cache <task-cache> --cpu 12 \
  --years 6 --observations <estimate_dev/observations.csv> --limit 40 \
  --output <estimate_dev/solution>
```

The independent solve terminated with SciPy status 1 (`gtol`) after
9 residual, 9 Jacobian and 9 actual model/JVP executions, of which 8
reused the first executable. None of the four returned multipliers is
on its bound. A subsequent independent comparison process read the
prescribed target receipt and checked the returned parameter vector,
full monthly predictions, input row order, residual arithmetic and
physical-coordinate readback. The result is a same-hybrid numerical
control. It does not establish recovery of true physical parameters
from field data, a physical model replay or a generalization score.

| Coordinate | Prescribed multiplier | Recovered multiplier | Absolute multiplier error |
| --- | ---: | ---: | ---: |
| `VCMAX25` | 1.06 | 1.060000000013992 | 1.3992e-11 |
| `MAINT_RESP_SLOPE_C` | 0.88 | 0.8799999975085739 | 2.4914e-9 |
| `ALLOC_MIN` | 1.05 | 1.0499999999898169 | 1.0183e-11 |
| `RESIDENCE_TIME` | 0.92 | 0.9199999998587137 | 1.4129e-10 |

The baseline native parameter vector is
`[66.1801803, 0.0012653, 0.350546, 14.188788]`. The prescribed physical
vector is `[70.15099111800001, 0.001113464, 0.36807330000000005,
13.053684960000002]`. The returned native physical parameters differ
from that prescribed vector by absolute amounts about
`[9.2599e-10, 3.1524e-12, 3.5697e-12, 2.0047e-9]` in their respective
native units. The maximum absolute difference from the synthetic
observations and from the entire 504-value monthly target is
`1.8323476069781464e-10`.

The data cost began at `174.68939463124113` and fell to
`6.6281186572502575e-18`. The initial and final weighted Jacobians each
have rank four, and their respective condition numbers are 113.6114
and 100.4406. The initial and final gradient infinity norms are
2570.4032 and `5.3013024780685165e-9`. The prior contribution is zero
throughout this control.

The runtime was ORCJAX Python 3.11.15, CPU logical 12, JAX x64 and one
PJRT/BLAS thread. The preflight free virtual memory was 19,793,964 KiB
for target evaluation, 16,319,964 KiB for CSV creation and 13,228,028 KiB
for estimation, all above the 10 GiB threshold. The target evaluation
consumed 15.09375 CPU seconds and the solve process consumed 15.296875
CPU seconds, or 30.390625 combined CPU seconds. The peaks were 573.89
and 565.89 MiB, within the 1.6 GiB budget. The optimization itself used
10.21875 CPU seconds, comprising 2.609375 CPU seconds compilation and
7.5625 CPU seconds synchronized model/JVP calls, inside the 220 CPU
second experimental resource budget.

Evidence is under
`outputs/research/monthly_coarse_graining/shared_20261219/independent/estimate_dev/`.
`target_prediction/`, `observations.csv` and `target_control.json` retain
the independent synthetic-target generation. `solution/` retains the
solver's complete receipt, parameter and observation CSVs, and numeric
initial/final packet. Its `run.json` SHA256 is
`b909327020fe2c8a5d1d31c78784ccf3db5036d2d74a0889155a3f36144195a7`.
The independent comparison record `control_comparison.json` has SHA256
`88aa85f3a0e9ed62b3409e6687862864bd304102ccaa31c197bf3cc0508be9fc`.
The estimator source SHA256 used by this proof is
`85b95cb06109149cc3e7044100310264e6a7ea447acb79c916a6755dd60154ff`.

Three lightweight tests passed with the unchanged real `daily_inverse`
solver and synthetic linear monthly evaluator. They exercise mixed and
repeated rows, full-rank recovery, physical coordinate readback, call and
compile reuse accounting, optional prior cost separation, active bounds,
budget exhaustion and rejection or reporting of insufficient or
rank-deficient observation sets. Ruff check and formatting passed.
