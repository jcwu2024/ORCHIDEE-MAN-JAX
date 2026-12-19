# Humrel threshold and positive-supply amount in the shared Daily model

## Conditional experiment

The previous four-factor training attribution identified humrel as the
largest contributor to four post-hoc selected training-site errors.
This follow-up uses the same frozen prefit checkpoint (update 1460),
sites (109.0-107.0, 331.0-067.0, 249.0-111.0, 021.0-111.0), five
parameter arms and original admitted restarts. Each of four conditional
experiments runs independently for all 2190 days, so there are 80
trajectories.

The source photosynthesis routine `diffuco_trans_co2`
(fortran_source/ORCHIDEE/src_sechiba/diffuco.f90 2338–2384) includes
the strict humrel > min_sechiba gate alongside the vegetation, LAI,
temperature and light gates. See constantes_var.f90 line 174
(min_sechiba=1e-8). The same value becomes water_lim at line 2400,
which subsequently affects conductance and photosynthetic temperature
response (2470–2550). The experiment varies only the humrel component
of the source gate. The other factors in C3 activity, including live
plant state and full atmospheric forcing, evolve naturally through the
original Daily forward path.

Write h for the ordinary decoder end output, a for its sigmoid amount
head (daily_boundary.emit), and t for the aligned physical end value.
The threshold is e=1e-8. Four modes are:

| Mode | Humrel supplied at each end |
|---|---|
| Ordinary | h |
| Amount-common | t where h>e and t>e; h elsewhere |
| Gate | a where t>e; t elsewhere |
| Full H | t |

The amount-common intervention corrects the amount only when
the current raw forecast and source are both open, retaining
the forecast's own gate classification for that trajectory.
The gate intervention still uses the current network amount on
true-open intervals, even when its raw prediction had closed the
gate. It retains source values at and below the threshold, including
tiny positive values (and would retain negative values if present).
The latent amount is used without clipping. Residual cases where it
is at or below the threshold are counted. No correct positive amount
can be inferred for a truly closed interval, so the amount-common
experiment preserves the false-open forecast on those intervals.

Each day's teacher h/q ends are reconstructed by teacher_ends from
the source entries shifted one half-hour and the archived next values.
The selected end h, ordinary q end and previous ends then pass through
the original daily_boundary.inlet. The initial entry is the fixed
restart and the last end is carried across days without supplying
any plant label. Both the neural recurrence and dawn plant features
remain live in every mode. The raw gate itself can consequently
change in the amount-common trajectory, although its own classification
is preserved within each invocation. Raw end and selected end humidity
and latent amount are aligned to actual C3 entries across day seams
before scoring. The initial restart has no network latent amount and
is excluded specifically from latent-head statistics. The terminal
end emission supplies no C3 entry within the six-year window.

These conditional counterfactuals break physical coupled feedback when
the plant state differs from the source trajectory. The two partial
experiments therefore do not constitute additive contributions or
generalization results. In particular, changing both decisions corrects
the positive magnitude on newly opened intervals as well.

## Controls and results

All 80 trajectories passed the original forward audit and no failures
or invalid raw h/q/amount days occurred. The ordinary controls match
all 20 previously archived complete daily and final-state packets
bit for bit. Each of the 20 full-H controls reproduces its prior
four-factor-attribution H-only daily observation array bit for bit.
All selected gate and full-H entries match the physical threshold
classification, including the daylight subset. The latent amount
never falls to or below e on a physically open entry in any of these
80 experiments. The amount-common trajectory matches its current
raw gate on all intervals and has zero used common-open amount error.

A and D preserve the previously registered shared_score directions
and normalizations (see TRAIN_ATTRIBUTION.md). Positive error is
undesirable. Each table cell below gives A / D.

| Training site | Ordinary | Amount-common | Gate | Full H |
|---|---:|---:|---:|---:|
| 109.0-107.0 | .865940 / .399228 | .106763 / .129587 | .873934 / .460466 | .048540 / .056073 |
| 331.0-067.0 | .645353 / .107353 | .090245 / .051410 | .589494 / .107314 | .024337 / .021444 |
| 249.0-111.0 | .332298 / .171829 | .171649 / .111157 | .255010 / .154908 | .052891 / .059539 |
| 021.0-111.0 | .135906 / .059030 | .032062 / .025301 | .127115 / .055976 | .020165 / .017612 |
| Equal-site mean | .494874 / .184360 | .100180 / .079364 | .461388 / .194666 | .036483 / .038667 |

| Metric across the four sites | Ordinary | Amount-common | Gate | Full H |
|---|---:|---:|---:|---:|
| Mean A+10D | 2.338475 | .893819 | 2.408049 | .423155 |
| Mean absolute six-year base GPP error | 850.315 | 59.559 | 785.543 | 22.480 |
| Five-arm total daily zero-GPP mismatches | 1702 | 1677 | 0 | 0 |

| Training site | Physical base GPP | Ordinary | Amount-common | Gate | Full H |
|---|---:|---:|---:|---:|---:|
| 109.0-107.0 | 985.948 | 2161.472 | 987.588 | 2068.573 | 976.594 |
| 331.0-067.0 | 2209.877 | 3717.825 | 2346.967 | 3625.023 | 2164.250 |
| 249.0-111.0 | 643.632 | 809.427 | 614.084 | 799.798 | 627.503 |
| 021.0-111.0 | 7021.593 | 7573.587 | 7091.551 | 7509.830 | 7040.400 |

The following ordinary base-arm errors concern half-hour entries with
source daylight (swdown>e). False opens have modeled h>e and physical
humrel<=e. Missed opens are the opposite. Error days have at least one
daylight misclassification. Amount errors compare the modeled and
physical values on entries where both open.

| Training site | False opens | Missed opens | Error days | Common-open amount bias | MAE | RMSE |
|---|---:|---:|---:|---:|---:|---:|
| 109.0-107.0 | 259 | 264 | 49 | .063255 | .144570 | .266966 |
| 331.0-067.0 | 2663 | 373 | 297 | .095031 | .198958 | .315792 |
| 249.0-111.0 | 1989 | 4059 | 484 | .033353 | .173615 | .265696 |
| 021.0-111.0 | 486 | 0 | 35 | .030857 | .067672 | .158877 |

The source includes no negative humrel entries across these five-arm
histories. The four sites respectively have 2, 49, 761 and 1 tiny
positive entries (0<t<=e), so defining strictly positive as t>0
would differ from DIFFUCO's activity criterion.

### Parameter arms

In each gate-error column values are daylight false opens / missed
opens. In each zero-error column values are missed physical zero-GPP
days / falsely zero forecast days over 2190 days. Both gate and
full-H have zero gating and zero-date mismatches for every site-arm
combination. The full record also provides normalized A and D
per variable and arm, GPP sums, trajectory metrics, all-light
classification, and latent and common-open amount RMSE against
physical positive supply.

| Training site | Arm | Ordinary gate | Ordinary error days | Amount-common gate | Amount-common error days | Ordinary zero errors | Amount-common zero errors |
|---|---|---:|---:|---:|---:|---:|---:|
| 109.0-107.0 | base | 259/264 | 49 | 259/0 | 30 | 2/0 | 2/0 |
| 109.0-107.0 | vc90 | 92/12 | 18 | 92/0 | 15 | 1/0 | 1/0 |
| 109.0-107.0 | vc110 | 597/142 | 66 | 793/2 | 59 | 12/0 | 12/0 |
| 109.0-107.0 | slow_minus | 936/2 | 74 | 1215/0 | 72 | 33/0 | 33/0 |
| 109.0-107.0 | slow_plus | 311/149 | 54 | 311/0 | 39 | 2/0 | 2/0 |
| 331.0-067.0 | base | 2663/373 | 297 | 3016/166 | 276 | 57/1 | 57/0 |
| 331.0-067.0 | vc90 | 1557/341 | 219 | 1780/156 | 191 | 32/1 | 32/0 |
| 331.0-067.0 | vc110 | 4201/631 | 391 | 4578/415 | 381 | 101/1 | 101/0 |
| 331.0-067.0 | slow_minus | 2626/371 | 297 | 2977/165 | 276 | 55/1 | 55/0 |
| 331.0-067.0 | slow_plus | 2657/373 | 298 | 3012/168 | 278 | 55/1 | 55/0 |
| 249.0-111.0 | base | 1989/4059 | 484 | 2256/3506 | 465 | 76/198 | 86/176 |
| 249.0-111.0 | vc90 | 1557/3139 | 411 | 1702/2825 | 403 | 71/170 | 76/159 |
| 249.0-111.0 | vc110 | 1998/2950 | 402 | 2341/2447 | 404 | 79/177 | 110/149 |
| 249.0-111.0 | slow_minus | 2415/3705 | 491 | 2657/3276 | 476 | 86/189 | 95/171 |
| 249.0-111.0 | slow_plus | 3055/2621 | 474 | 3191/2397 | 467 | 129/152 | 134/151 |
| 021.0-111.0 | base | 486/0 | 35 | 500/0 | 35 | 7/0 | 7/0 |
| 021.0-111.0 | vc90 | 135/0 | 21 | 135/0 | 21 | 0/0 | 0/0 |
| 021.0-111.0 | vc110 | 694/3 | 112 | 743/2 | 112 | 5/0 | 5/0 |
| 021.0-111.0 | slow_minus | 426/0 | 33 | 435/0 | 33 | 4/0 | 4/0 |
| 021.0-111.0 | slow_plus | 485/0 | 38 | 504/0 | 38 | 4/0 | 4/0 |

Positive-supply amplitude predominantly explains the six-year
integrated carbon and parameter-response errors in this experiment.
Supplying only common-open magnitude lowers mean A by 79.8% and D
by 57.0% from ordinary. Correcting the gate alone lowers mean A by
6.8% and raises mean D by 5.6%, with heterogeneous site effects.
Gate correction alone does recover all 1702 zero-date mismatches.
At 249.0-111.0 a gate intervention matters more than at the other
three sites, and magnitude correction leaves many residual false
and missed open days. At 109.0-107.0 the amplitude intervention
removes ordinary daylight missed opens for base, while it cannot
eliminate its false opens. The amplitude and classification losses
are distinct intervention targets, and classifications should be
evaluated under live perturbed plant trajectories as well as under
fixed dawn conditions.

## Reproducibility

Research parent SHA 20e5e8c73be1fb7332381078eaef574e07a33906 plus the
new train_attribution and train_supply_cross modules. ORCJAX CPU22,
x64 JIT, Python 3.11.15, JAX/JAXlib 0.10.1, NumPy 2.4.6, Optax
0.2.8, one process and OMP/MKL/OpenBLAS one thread. Two continuous
1095-day compiled chunks per forecast.

~~~powershell
$env:PJRT_NPROC='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:JAX_ENABLE_X64='1'
$env:JAX_PLATFORMS='cpu'
$base='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining'
$out="$base/shared_20261219/supply_cross"
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.train_supply_cross --root 'E:/ORCHIDEE-MAN-JAX' --panel "$base/compact_20261219/panel" --fit "$base/shared_20261219/cohort/pre" --baseline "$base/shared_20261219/train/pre" --attribution "$base/shared_20261219/attribution" --output $out --cache "$out/.cache" --cpu 22
~~~

Wall 107.136 s; process CPU 104.672 s; Windows peak working set
531.988 MiB. Three new lightweight tests passed; Ruff passed.
Independent archive readback verified all four SHA-256s, all 80
trajectories, all A/D/selection scores, all 320 daily confusion
packets, their error-day counts and the zero-date mismatches, and
the exact controls in the record. The archives retain each site's
source and all four forecasts' daily observations and the raw/used
four-count confusion packets per day, all intervals and daylight.

| Artifact | SHA-256 |
|---|---|
| supply_cross/run.json | d81d5fc378a387a58ce4884b58411d3aa8bf9260d48e6b96740684ebffd27c6e |
| supply_cross/109.0-107.0.npz | ae1236acc0e14af6eb9bd3d2cf49049546be8d859da4863bee3b86a5e51a27c5 |
| supply_cross/331.0-067.0.npz | 51742cb348352e30c75f3d43741b1de365c60c5a2ff5e10641f2bef190b4ed51 |
| supply_cross/249.0-111.0.npz | 8fcc86d5afbfa4c5e4b947a3c5b5c14590b5f32014351033f13151505ba2d1dc |
| supply_cross/021.0-111.0.npz | 09f27fb38cba860ce4735118241a218dc57726009a323770d818f58c5e5a0cb3 |
| train_supply_cross.py | 593a6b1df3766fc21dcbc1bc877e8f1bbcc88ff338c570555c961f2d50becf90 |
| Prior attribution run.json | 0d16118d3d1d4ea5b7b9264971200fb01ce9a45e5c2db26d7f5b330be2b1f8f8 |
| Ordinary train/pre/run.json | 198d5f4cec08079d23fd06ee012408fc0d7901ead79c6dff7935cf279ecb47ae |
| Cohort/pre fit receipt | f94fa4ef0ec423af81e72a77d2905bc4fd9ef91c68cefa48a23538c1e417938e |
| Checkpoint weights | 0566095b94b5011c356d2d69bb6548684b23a41be9812363d98af5e431bbddad |
