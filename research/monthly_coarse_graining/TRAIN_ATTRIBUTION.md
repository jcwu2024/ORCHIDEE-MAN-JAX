# Four-factor training-set attribution of the shared Daily model

## Experiment

The frozen six-year shared Daily checkpoint was fitted on 29 admitted
training sites. The four examined here were selected post hoc from that
training cohort. For each site, all 16 subsets of four boundary factors
were run under base, vc90, vc110, slow_minus and slow_plus independently
from the original admitted restart. This gives 320 forecasts of 2190
days each, exclusively within the training partition.

The factors are H (humrel), Q (qsurf), G (growth moisture), and S (soil
temperature and humidity diagnostic profiles stempdiag and shumdiag).
For a selected factor the corresponding arm's physical trajectory is
used at each interval. Humrel and qsurf are reconstructed as 48
step-end outputs by shifting their archived C3 entries and appending
next_humrel and next_qsurf. The restart and interday seams are checked
exactly. Original daily_boundary.inlet then recovers the entries, and
the final selected ends are carried to the next day. G and S are
already step-end diagnostics.

Every dawn uses the modeled plant and original biomass-dependent
annual inundation calculation. The unchanged recurrent decoder
updates its own memory, producing all five fields. Unselected
outputs remain the decoder forecasts. The original daily_reduced
opening/living, daily_canopy and compact_carbon routines evolve the
plant and carbon. Raw invalid h/q days are counted even when these
outputs are replaced. The interventions diagnose conditional boundary
error and do not determine a conserved water or energy budget. The
prescribed fields correspond to the physical carbon trajectory, which
may differ from the plant state in a partial replacement. The four
post-hoc training sites cannot establish spatial generalization.

## Metrics and decomposition

The existing shared_score.score is used unchanged. A is the equally
weighted mean of normalized period RMSE across six variables and five
arms (72 monthly means for fluxes and six year-end stocks). D averages
the normalized period RMSE of predicted minus physical response relative
to base across six variables and four perturbation arms. Each
normalization scale is the physical base period RMS floored by
(0.25, 0.20, 1, 1, 0.10, 0.05) in observation order (GPP, NPP, AGB,
BGB, maintenance respiration, growth respiration). Selection is A+10D.
Zero-date mismatch is the sum of missed and false days with exactly
zero daily GPP. Base GPP error is the absolute difference of the two
six-year sums.

Let E(S) be the error with exactly subset S supplied and
v(S)=E(empty)-E(S). The interaction dividend d(S) is v(S) minus all
proper-subset dividends, with d(empty)=0. Singletons are the direct
reductions. Positive higher-order dividends indicate extra reduction
and negative ones indicate overlap or antagonism. The Shapley value
for factor i sums d(S)/|S| over subsets containing i. Shapley values
therefore sum to complete error reduction. No incomplete arms are
imputed.

## Results

All 320 forecasts were successful. The full-off daily records and final
states match all 20 original forecasts bit for bit. In all 20 full
replacements, carbon, clock, tide, supply, activity, humidity and soil
temperature controls and 21 plant-carbon axes pass the 1e-8 absolute
gate and all discrete values are exact. Maximum discrepancies are
8.62e-14 for the observation array, 3.64e-12 for plant carbon and
2.27e-12 over all daily packet fields excluding raw gs_sum.
Raw gs_sum exceeds 1e-8 in all 20 full replacements (arm-specific
maxima 4.00e-8 to 3.48e-7). This is separately reported because prior
conditioned daily_replay also showed a raw conductance discrepancy;
gs_sum is diagnostic-only in daily_reduced.living. The raw-conductance
gate fails while all carbon and other boundary controls pass. No
nonfinite h/q or negative q decoder days occurred under any subset.

Each score cell gives A / D.

| Training site | None | H | Q | G | S | Full |
|---|---:|---:|---:|---:|---:|---:|
| 109.0-107.0 | .865940 / .399228 | .048540 / .056073 | .946611 / .413200 | .728027 / .330761 | .868531 / .434623 | <2e-15 / <2e-15 |
| 331.0-067.0 | .645353 / .107353 | .024337 / .021444 | .657502 / .107614 | .647748 / .109061 | .649693 / .111534 | <1e-15 / <1e-15 |
| 249.0-111.0 | .332298 / .171829 | .052891 / .059539 | .345121 / .174579 | .322074 / .171449 | .334939 / .170770 | <2e-15 / <3e-15 |
| 021.0-111.0 | .135906 / .059030 | .020165 / .017612 | .136290 / .059092 | .131959 / .058442 | .124323 / .057647 | <1e-15 / <1e-15 |
| Equal-site mean | .494874 / .184360 | .036483 / .038667 | .521381 / .188621 | .457452 / .167428 | .494372 / .193644 | 8.95e-16 / 1.25e-15 |

Shapley contributions below are reductions in the indicated error.
The aggregate H share is 93.8% of A reduction, 85.2% of D reduction
and 87.0% of selection reduction. H is the largest contribution
for every examined site.

| Metric and site | H | Q | G | S |
|---|---:|---:|---:|---:|
| A 109.0-107.0 | .796153 | -.014256 | .084274 | -.000231 |
| A 331.0-067.0 | .634055 | .003472 | .005026 | .002799 |
| A 249.0-111.0 | .306193 | .011275 | .011103 | .003727 |
| A 021.0-111.0 | .119831 | .000165 | .004299 | .011612 |
| A mean | .464058 | .000164 | .026175 | .004477 |
| D 109.0-107.0 | .345719 | .010138 | .053158 | -.009786 |
| D 331.0-067.0 | .094373 | .006896 | .004432 | .001651 |
| D 249.0-111.0 | .140031 | .014128 | .011368 | .006303 |
| D 021.0-111.0 | .047884 | .000338 | .004450 | .006357 |
| D mean | .157002 | .007875 | .018352 | .001131 |
| Selection mean | 2.034077 | .078913 | .209695 | .015790 |
| Base GPP abs error mean | 806.333 | -4.958 | 42.893 | 6.046 |
| Five-arm zero-date mismatch mean | 426.000 | -1.167 | 1.000 | -.333 |

The mean interaction dividends (before allocation into the Shapley
contributions) are as follows.

| Subset | A | D |
|---|---:|---:|
| H+Q | .033706 | .004492 |
| H+G | -.037268 | -.015806 |
| Q+G | .009047 | -.007180 |
| H+S | .006218 | .016052 |
| Q+S | -.002560 | .004478 |
| G+S | -.007925 | -.001614 |
| H+Q+G | .005270 | .030096 |
| H+Q+S | .003114 | -.008194 |
| H+G+S | .003870 | -.000757 |
| Q+G+S | .010577 | .006147 |
| H+Q+G+S | .001015 | .007564 |

At 109.0-107.0 the largest A interaction is H+G (-.147829),
and H+Q+G gives +.111629 D. At 249.0-111.0, H+Q contributes
+.043514 A and +.025794 D, while Q+S contributes -.008048 A and
-.015869 D. At 021.0-111.0 soil is the second-largest Shapley
contributor for both A and D. Q by itself raises A and D on all
four sites, while its mean Shapley D reduction is .007875.

| Training site | Physical GPP | None | H only | Q only | G only | S only | True base zero days | Pred base zero days (none) | Five-arm zero mismatches (none) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 109.0-107.0 | 985.948 | 2161.472 | 976.594 | 2193.991 | 1838.948 | 2170.436 | 2 | 0 | 50 |
| 331.0-067.0 | 2209.877 | 3717.825 | 2164.250 | 3751.985 | 3752.999 | 3735.115 | 57 | 1 | 305 |
| 249.0-111.0 | 643.632 | 809.427 | 627.503 | 822.321 | 802.886 | 811.175 | 507 | 629 | 1327 |
| 021.0-111.0 | 7021.593 | 7573.587 | 7040.400 | 7580.468 | 7591.952 | 7515.052 | 7 | 0 | 20 |

H-only recovers all 1702 mismatched five-arm zero dates, including
all 341 mismatched base dates. Mean absolute base-GPP sum error falls
from 850.315 to 22.480. Prioritize the humrel boundary fidelity
for these sites. The secondary growth and soil errors and qsurf
interactions remain relevant to response sensitivity. Separately
assessing the humrel activity classification and positive supply
magnitude can distinguish their contributions to C3 error.

## Reproducibility and evidence

Research checkout parent SHA 95d00cf2e6979775a883d36b35c644c7ed407343
with the new attribution module. ORCJAX Python 3.11.15, JAX/JAXlib
0.10.1, NumPy 2.4.6, Optax 0.2.8, Windows AMD64, CPU affinity [22],
x64 and JIT enabled. One process and OMP/MKL/OpenBLAS each configured
for one thread. Network seed 17, width 24, memory 48, checkpoint
update 1460. Each trajectory uses two continuous 1095-day blocks.

PowerShell command from the research checkout:

~~~powershell
$env:PJRT_NPROC='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:JAX_ENABLE_X64='1'
$env:JAX_PLATFORMS='cpu'
$base='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining'
$out="$base/shared_20261219/attribution"
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.train_attribution --root 'E:/ORCHIDEE-MAN-JAX' --panel "$base/compact_20261219/panel" --fit "$base/shared_20261219/cohort/pre" --baseline "$base/shared_20261219/train/pre" --output $out --cache "$out/.cache" --cpu 22
~~~

Elapsed 352.559 s, process CPU 346.125 s, Windows peak working set
511.352 MiB. Four added lightweight tests passed and Ruff passed.
All four numeric NPZ archives were independently loaded and verified
against their recorded SHA-256. The 2190-day clock and all 320
trajectories were checked. A, D and selection were recomputed exactly
for every subset, and the Shapley values for all six metrics were
independently reconstructed from all 24 ordered permutations.

Results reside in outputs/research/monthly_coarse_graining/shared_20261219/attribution.
The run record retains source receipts, all metric values, the
ordinary and full-supply controls, raw invalidity and complete
factorial dividends. Site NPZs retain all daily observations and
physical labels.

| Artifact | SHA-256 |
|---|---|
| run.json | 0d16118d3d1d4ea5b7b9264971200fb01ce9a45e5c2db26d7f5b330be2b1f8f8 |
| 109.0-107.0.npz | 9c67158cbe874d4661790f036d9bd44841354286e6d9d05e690b4450ebea67a8 |
| 331.0-067.0.npz | 795218d5b47c5c28154d5908a29a11ddcf75f7f6403cf19fb081cff1fe8570d6 |
| 249.0-111.0.npz | 9f8b310486d1f1a9eaa146905ba8506a6f4aacc6b8ae7e95ebc2004fa6252d70 |
| 021.0-111.0.npz | 9f29c64db3bc95d322017f729b70c09a0b50d26ad2ee934c9bf6664cbc355e47 |
| train_attribution.py | 55ed755d9b35a2a107a39f10cf56f0aa5c39e95df26a5dbc1403025c679b5dfd |
| cohort/pre fit receipt | f94fa4ef0ec423af81e72a77d2905bc4fd9ef91c68cefa48a23538c1e417938e |
| frozen checkpoint weights | 0566095b94b5011c356d2d69bb6548684b23a41be9812363d98af5e431bbddad |
| ordinary train/pre run.json | 198d5f4cec08079d23fd06ee012408fc0d7901ead79c6dff7935cf279ecb47ae |
