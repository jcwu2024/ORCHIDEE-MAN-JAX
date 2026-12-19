# Finite physical parameter response and distinguishability

`independent_response.py` reads the archived six-year native trajectories
for development sites 109 and 359 and the frozen first eight training
sites, preserving their original ordering and source/clock identity. Nine
sites have complete physical label sets; 219.0-109.0 remains excluded by
its upstream native plant-state failure. The traditional five labels and
the independent-direction archives use the same physical restart,
atmospheric forcing and original compact source (see
[PANEL_DIRECTIONS.md](PANEL_DIRECTIONS.md)). Each ordinary and additional
array is read through `daily_fit.labels`; the original-base receipt,
direction inventory and actual intervention Arjv and parameters are checked.
No validation or test trajectory is consumed.

## Targets and finite geometry

For each site's first and last three calendar years, the same
`daily_inverse.observe` returns 78 observations: each year contributes
twelve monthly mean GPP, twelve monthly mean autotrophic respiration
(maintenance plus growth), and year-end AGB and BGB. Both windows come
from the original continuous six-year trajectories. The independent later
three-year observations inherit the previous three years' dynamics.
`daily_inverse.normalize` is applied to the site's original physical base
on that window. Its nominal synthetic positive weights are then fixed for
all the site's physical and candidate forecast arms in that window. Each
window has its own weight vector, since the physical base scales can
differ across windows. These are the inverse experiment's numerical
weights, with no empirical observational-noise interpretation.

For base observation vector `y0` and the same-site perturbations `y-` and
`y+`, let `h` be the positive multiplier displacement and `σ` the physical
base weights. The two oriented one-sided finite response columns are
`L=(y0-y-)/(hσ)` and `U=(y+-y0)/(hσ)`. The central finite secant is
`C=(L+U)/2`. The bilateral asymmetry score is
`||U-L||₂/(||U||₂+||L||₂)`, between zero and one, and the report also
contains the two side norms and their cosine. The finite displacements
are 0.10 VCMAX25, 0.15 maintenance-respiration slope, 0.10 allocation and
0.10 residence time. There are no local-Jacobian claims for these finite
columns; state thresholds and compounded trajectory changes can make them
highly asymmetric.

The four-column response matrices use these same weighted secants. The
fixed matrix uses fixed-ARJV VCMAX25, respiration, allocation and residence
time. The linked matrix replaces the VCMAX25 column with the calibrated
VCMAX25–ARJV relation `100/new_VCMAX25 + 0.875`; the other three columns
are unchanged. The two-column matrix uses fixed VCMAX25 and the traditional
simultaneous slow perturbation. The latter is normalized to a unit
multiplier direction using `h=||(0.15,0.10,0.10)||₂`. For each matrix we
report its singular values, numerical rank, condition number in multiplier
coordinates, column-normalized condition number, weakest direction and
column cosines. Columns are finite observations per multiplier unit. The
condition reflects this response geometry and hence neither a numerical
rank threshold for an actual inverse optimum nor a proof of parameter
identifiability in noisy data.

We also compare the actual simultaneous slow secant with the sum of the
three independent columns weighted by that same unit multiplier
direction. Their relative L2 discrepancy measures the failure of this
finite additive reconstruction. For each VCMAX25 pair the linked response
is compared with the fixed response by cosine, norm ratio and relative L2
error, using precisely the same physical base and weights.

## Physical evidence

All 18 site/window fixed and linked four-column matrices have numerical
rank four at the evaluated finite displacements. The condition numbers
span a much larger range than the two-column geometry, with strong
variation by period and site.

| Site | First 3 years 2D | First 3 years fixed 4D | Last 3 years 2D | Last 3 years fixed 4D |
| --- | ---: | ---: | ---: | ---: |
| 109 | 3.46 | 115.16 | 1.73 | 12.61 |
| 359 | 14.06 | 36.87 | 17.36 | 35.35 |
| 021.0-111.0 | 32.48 | 177.67 | 7.48 | 123.62 |
| 189.0-093.0 | 9.94 | 271.69 | 15.33 | 528.84 |
| 083.0-113.0 | 50.04 | 52.33 | 40.50 | 71.09 |
| 025.0-109.0 | 19.78 | 39.70 | 78.23 | 129.42 |
| 325.0-087.0 | 7.30 | 217.00 | 56.53 | 503.64 |
| 109.0-107.0 | 4.74 | 358.53 | 5.26 | 138.25 |
| 313.0-079.0 | 14.75 | 77.02 | 8.97 | 32.24 |

The original two-direction baseline imposes a common scale on three slow
parameters, which hides weak independent directions. At development site
109 the first-period fixed four-column singular values are 223.705,
165.090, 52.976 and 1.943. The weakest unit direction is almost entirely
allocation, even though the two-column condition is only 3.46. The last
window improves the four-column condition to 12.61, but its weakest
direction combines mainly respiration slope and residence time. At 359
the fixed four-column condition is 36.87 and 35.35. Binding slow parameters
can therefore show a moderately conditioned constrained problem while the
four-control problem remains less distinguishable in the same observations.

Across the nine sites the median fixed four-column condition rises from
115.16 in the first window to 123.62 in the later window. Their
column-normalized condition medians are 2.99 and 11.47, indicating that
unequal response magnitudes explain much of the first-window condition,
whereas aligned columns can contribute strongly in the later window.
The weakest directions vary across respiration, allocation and residence
time, so the same parameter is not always the limiting axis.

The simultaneous slow response is sometimes well reconstructed by the
three independent finite columns, but not generally. For example, the
relative L2 reconstruction discrepancies at 109 are 1.13 and 1.07, and at
359 are 1.43 and 2.15 across the two windows. Across all nine sites the
median is 0.175 and 0.536. Bilateral asymmetry can be extreme: at 109 the
first three-year fixed-ARJV VCMAX25, allocation and residence-time
scores are 0.959, 0.993 and 0.973, respectively. Those finite secants can
therefore differ substantially from either individual side's response.

The linked VCMAX25 column cannot be assumed parallel to the fixed column.
For 109 its weighted cosine is −0.375 and −0.363 across the windows;
at 359 it is about 0.989 but the norm ratios are 0.602 and 0.647. At
109.0-107.0 in the last period the cosine is 0.306 and the linked norm
ratio 0.300. The two intervention definitions can therefore change the
observable response orientation as well as its magnitude. This is a
statement about these physical finite directions.

## Optional independent forward fit diagnostic

`--fit` accepts a completed compatible checkpoint from the shared or paired
training pathway, resolved through `daily_fit.load_fit`. Its source hashes,
complete checkpoint receipt and seven admitted prefix training rows are
checked. The forward path uses `daily_reduced.begin`, ordinary
`daily_run.simulated` and `daily_run.audit`, with the original case state
and arm-specific physical parameters and Arjv. Every arm advances from the
same initial state; the independently produced forecast is scored only
afterward against its physical label. If a forecast arm fails the native
daily checks, its failure is recorded, and the directions that have both
sides and a valid base remain eligible. The same physical-base observation
weights determine both trajectory errors in nominal sigma units and
response errors after subtracting the forecast's own base; the report
also compares lower, upper and center slopes by norm ratio, cosine and
relative L2 error. Four-column geometry is evaluated only with all its
required finite pairs.

### Seven-site joint8 forward demonstration

The `pilot/joint8` checkpoint at step 210, weights SHA-256
`79c7d37b872c46a1507841381c0d326c965135e9e4427c6ae97926dbf7828f5d`,
trained on the traditional five arms at the seven admitted training sites
over all six years. No additional independent-direction arms were used
by that fit. All 91 arm forecasts (13 per training site) passed the
original checkify and daily audit. This demonstration reuses the trained
sites and years. New independent intervention pairs are used for direction
diagnostics; these results are not a spatial or temporal generalization
test.

| Direction | Median center cosine, first 3 years | Median relative L2 error, first 3 years | Median center cosine, last 3 years | Median relative L2 error, last 3 years |
| --- | ---: | ---: | ---: | ---: |
| Fixed VCMAX25 | 0.932 | 0.424 | 0.895 | 0.558 |
| Respiration slope | 0.276 | 1.896 | 0.307 | 1.282 |
| Allocation | 0.696 | 0.763 | 0.354 | 0.954 |
| Residence time | 0.486 | 1.052 | 0.275 | 0.984 |
| Linked VCMAX25–ARJV | 0.766 | 0.739 | 0.868 | 0.732 |
| Joint slow intervention | 0.497 | 0.991 | 0.502 | 1.006 |

The median predicted fixed four-direction condition number is 223.49 for
the first window and 496.94 for the last, against the physical medians
177.67 and 129.42 on these seven sites. Predictions retain the strongest
fixed-VCMAX25 response direction more consistently than the respiration,
allocation or residence-time directions. In the later three years,
individual respiration, allocation and linked-column comparisons include
negative cosines. Joint slow response agreement also leaves independent
errors obscured: its median center cosine is about 0.50 in both windows,
while residence-time and respiration response cosines are below that in
the later period. At site 109.0-107.0 in the later three years, the cosine
between the model's own linked and fixed VCMAX25 response columns is
approximately 1.000, while the physical linked-to-fixed cosine is 0.306.
The model has missed a large change of the physical response direction.

The per-arm report additionally keeps weighted absolute trajectory RMS
and base-subtracted response RMS (both in the fixed physical nominal
sigma units), and lower as well as upper finite-column agreement. For
example, the joint8 base RMS at 025.0-109.0 in the later window is 0.427
sigma, while the mean of its nonbase arm response RMS values is 1.260
sigma. A small base projection error can coexist with a substantial
finite response error.

### Evidence identities

The initial physical-only analysis `independent/run.json` has SHA-256
`06a62844d28632f74ac999e7423e081da41400af084f1fc6f49f976f28834cae`.
The joint8 demonstration `independent/joint8/run.json` has SHA-256
`f2a1314ddbe9a7f4510c175b036eda0dff8423fbaa83524e5d9228d70c3b465d`.
Both refer to the frozen direction design
`a3fc65516c3ac0012e0f0f5b2ccfe5c349cae3084ac3a25b7ec2ee333baffd47`
and inventory
`aa0d1d07b8062774adaee87e7df6b75f634f730f53ddacf0c9132968dd106da3`.
The physical-only run took 20.75 s, peak 558.39 MiB. The demonstration
including physical recomputation took 121.77 s, peak 581.82 MiB. Both
recorded checkout HEAD `2582ccd947fdb1980caef575fbf3c1fd3477447a` and
physical tree `6219279e75803ed1d36847771e56e18689a55001`.

The initial physical-only wrapper digest was
`4e892e2cda77fb01a6f8727a0f03ea72d6f2c34037770fe1b3b1cf0042905b68`.
Support for partial model forecasts and import formatting were added before
the demonstration (delivered source digest
`b43059ae752a4b12ee559ad23e7dceb02f9c9242b8dc13169359e84d04e7470c`).
The demonstration recomputed the physical projections, weighted one-sided
and central columns, matrices and complete physical reports; every such
array and report entry was independently verified identical to the initial
physical-only run. All eighteen per-site evidence NPZ archive hashes were
also verified against their reports. The per-site array archives retain
the 78-vector observations, physical sigma, finite slopes and matrices;
the demonstration additionally saves the complete daily forecast
observations. Three lightweight tests of finite secants, matrix geometry,
linked direction changes and partial paired comparisons passed, and Ruff
check and formatting passed.

Run the physical analysis and optional fit diagnostic from the research
checkout, using CPU6, ORCJAX x64 and single-thread BLAS/MKL/OpenMP.

```powershell
$env:PJRT_NPROC='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$base='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining'
$out="$base/shared_20261219/independent"
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.independent_response --root 'E:/ORCHIDEE-MAN-JAX' --compact "$base/compact_20261219" --directions "$base/shared_20261219/directions" --output $out --cache "$out/.cache" --cpu 6
$modelOut="$out/joint8"
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.independent_response --root 'E:/ORCHIDEE-MAN-JAX' --compact "$base/compact_20261219" --directions "$base/shared_20261219/directions" --output $modelOut --cache "$modelOut/.cache" --fit "$base/shared_20261219/pilot/joint8" --cpu 6
```
