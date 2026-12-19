# Training-cohort extrapolation and 48-year dry-column forecasts

## Frozen forecasts and denominators

The three completed dry-column pilot models are dry1 (the restricted
dry model), bare0 (matched continuation without the bare-limit
supervision term), and bare1 (matched continuation with the identified
bare-limit target and loss). All use their completed update-210
checkpoints. Training covered five ordinary parameter arms on seven
admitted sites from the fixed prefix of eight planned training sites.
Their previous strict prefix assessments completed all 35 eligible
arms. The prediction recurrence does not receive source observations,
bare-limit eligibility, or future soil or plant data.

The training-lineage receipts were also traced from bare0/bare1
through dry1, ledger_w1, flux_w1, joint8 and pre8. Each training
report has the same train-prefix-eight site list and a verified
completion receipt, with each child's starting report hash matching
the archived parent. The original pre8 checkpoint starts without a
preceding fit receipt. This confirms the remaining 24 sites were
outside the recorded training lineage, including earlier shared
weights.

The full original training partition contains 32 planned sites. This
experiment verifies the exact prefix-eight receipts and evaluates
only the remaining 24 planned sites in the registered order. Physically
unadmitted sites and failed model arms remain in the original planned
denominators. This is within-original-training-cohort spatial
extrapolation for these pilot fits. Those sites were outside the fit
prefix, while validation and test numerical targets are sealed.

Every arm uses the original strict shared_assess.evaluate entry point
with dry_assess.Dry for dry1 or bare_fit.Bare for bare0 and bare1.
Both latter classes inherit the same strictly restricted forward
execution as Dry. The five ordinary arms are base, vc90, vc110,
slow_minus and slow_plus; each starts independently from its source
restart. Every six-year forecast uses two continuous 1095-day blocks.
Compiled executables are shared by restricting mode and dynamic
argument schema, with the parameters and each model's full weights
supplied as runtime arguments. Only the original frozen training
data receipts are used for the matched post-forecast scoring.

The previous registered metrics A and D (shared_score.score) compare
the six normalized monthly flux and annual stock trajectories and
their four perturbation responses relative to base. Base GPP absolute
relative error is the absolute predicted-versus-physical six-year sum
percentage; cases with zero physical sum are reported as undefined.
Exact zero-day mismatch counts missed physical zero-GPP dates and
false predicted zero dates. We report each model's eligible and
successful arms, complete five-arm sites, and the common complete
site subset across three fits. The per-arm common subset is recorded
as well. Conservation and domain checks are those of the strict
original forward path.

## Continuous long physical cases

The independent long physical panel has four predetermined original
training sites, 021.0-111.0, 189.0-093.0, 083.0-113.0 and
313.0-079.0. The primary duration is 48 no-leap years, 1963–2010.
The fixed admission and 20-year fallback status are read from
long_shared.fixed_physics. The three admitted physical control series
are rechecked using long_shared.verify_and_load, including the full
forcing and case hashes, 1963 initial state, original physical
control and its first six years against the frozen training
labels, and the complete source clock. Each model then starts its
base arm at that physical restart and forecasts 17520 days
without resetting the state. Its first 2190 days are checked against
that model's previously archived strict prefix base trajectory.

Long records retain full, first-six, years-seven-onward, last-six,
annual and the first/second 24-year carbon scores. The latter
halves report signed GPP, NPP and respiration flux total errors and
year-end AGB, BGB stock errors and relative percentages. They
independently compare daily physical and modeled water supply counts
for daylight intervals (entry humrel>1e-8 and swdown>1e-8), their
zero-supply days, and actual dry and blocked half-hours in the
forecast. These daily counts cannot identify the exact half-hour
coincidence of a supply classification. Mineral amount is the
11-node source liquid-moisture integral with the same nodal weights
as the dry-column capacity. Physical runoff and drainage are
explicit archived sums. The long physical control's unrecorded
ground, actual ae and uptake are not converted into arbitrary
source targets. Strict conservation checks are retained and the
model's daily and cumulative mineral, interception, combined
water and live-carbon residuals independently recomputed per half.
Every long failure is retained; no new partial forecast is evaluated
after a strict gate failure.

Annual source calendar updates remain active in this continuous
trajectory. The first 24-year interval includes the fitted site
and forcing's first six years, followed by 18 additional years.
The last 24 years are entirely beyond the fitting interval.

## Six-year extrapolation results

Of the 24 planned remaining sites, 22 are physically admitted.
Site 221.0-107.0 failed the source's daily plant transition and
319.0-055.0 was excluded by the source warm no-snow forcing gate.
All three models strictly completed all 110 eligible arms. The
common complete site subset and all five common-arm subsets
therefore each contain exactly 22 sites.

| Metric (equally weighted sites) | dry1 | bare0 | bare1 |
|---|---:|---:|---:|
| Complete sites / 24 planned | 22 | 22 | 22 |
| Strict successful arms / 110 admitted (120 planned) | 110 | 110 | 110 |
| Mean A | .220797 | .214627 | .222799 |
| Mean D | .132973 | .138323 | .131116 |
| Mean base absolute GPP relative error (%) | 19.802 | 19.738 | 20.137 |
| Median base absolute GPP relative error (%) | 10.482 | 11.400 | 8.779 |
| Maximum base absolute GPP relative error (%) | 118.572 | 115.620 | 144.786 |
| Mean all-arm absolute GPP relative error (%) | 17.523 | 16.690 | 18.148 |
| Correct informative GPP response directions | 72/76 | 73/76 | 73/76 |
| Correct informative response directions across all six axes | 445/470 | 449/470 | 445/470 |

The matched supervised bare1 reduces D relative to bare0, while
average A and all-arm GPP error increase. The base median GPP
error improves but the average and worst-site error increase,
with 193.0-079.0 contributing the largest error for every model.
The six-year experiments demonstrate spatial rollout robustness
under the existing physical gate, despite heterogeneous magnitudes
of carbon error.

Each site cell is A / D / absolute base GPP relative error (%).

| Remaining training site | dry1 | bare0 | bare1 |
|---|---:|---:|---:|
| 295.0-083.0 | .1981/.2418/5.28 | .2092/.2598/14.51 | .2460/.2689/15.46 |
| 101.0-097.0 | .2189/.1883/28.67 | .1905/.2250/28.28 | .1761/.1443/16.55 |
| 169.0-095.0 | .1381/.1829/16.83 | .1104/.1898/16.42 | .1343/.1472/4.13 |
| 221.0-107.0 | physical failed | physical failed | physical failed |
| 287.0-085.0 | .1329/.1692/1.50 | .1261/.1558/2.13 | .0842/.0920/2.19 |
| 301.0-085.0 | .0923/.1698/17.06 | .0935/.1705/16.62 | .0789/.0857/.45 |
| 193.0-079.0 | .6824/.1915/118.57 | .6680/.1887/115.62 | .8005/.1926/144.79 |
| 223.0-089.0 | .3425/.1508/23.45 | .3528/.1512/26.84 | .4097/.1653/51.57 |
| 307.0-099.0 | .0763/.1208/7.23 | .0732/.1204/7.06 | .0689/.1200/6.95 |
| 249.0-111.0 | .3570/.1720/4.66 | .3885/.2006/2.75 | .3979/.2085/17.36 |
| 143.0-077.0 | .1260/.0821/7.58 | .1161/.0820/6.08 | .1030/.0835/2.94 |
| 255.0-101.0 | .2626/.1114/10.13 | .2665/.1128/11.90 | .2752/.1137/12.11 |
| 231.0-075.0 | .0348/.0319/.83 | .0316/.0307/.67 | .0384/.0339/1.00 |
| 227.0-077.0 | .1455/.1202/6.33 | .1398/.1199/5.76 | .1567/.1189/7.00 |
| 103.0-117.0 | .2532/.1427/30.25 | .2499/.1419/30.06 | .2034/.1820/10.07 |
| 273.0-109.0 | .4110/.2839/58.71 | .3754/.3304/58.53 | .3511/.3582/58.07 |
| 319.0-099.0 | .0500/.0134/2.55 | .0430/.0125/2.23 | .0568/.0118/2.31 |
| 319.0-055.0 | physical excluded | physical excluded | physical excluded |
| 331.0-067.0 | .4510/.0786/39.12 | .4347/.0788/37.18 | .4653/.0761/40.53 |
| 281.0-103.0 | .2339/.1641/8.90 | .2439/.1693/10.40 | .2463/.1688/8.36 |
| 219.0-081.0 | .1249/.0483/.28 | .1188/.0466/.53 | .1323/.0503/1.07 |
| 009.0-087.0 | .1891/.1016/11.16 | .1623/.0961/4.67 | .1616/.0992/6.23 |
| 173.0-095.0 | .2076/.1211/25.74 | .1983/.1225/25.11 | .1980/.1230/24.67 |
| 115.0-123.0 | .1296/.0390/10.83 | .1293/.0380/10.90 | .1169/.0404/9.20 |

Each ordinary-arm subset has 22 physical sites and 22 successes
for each model. Each cell is mean absolute relative six-year
GPP error (%) / missed true-zero GPP dates / falsely zero
predicted dates.

| Arm | dry1 | bare0 | bare1 |
|---|---:|---:|---:|
| base | 19.802/602/943 | 19.738/582/983 | 20.137/516/1158 |
| vc90 | 17.534/495/765 | 15.494/475/791 | 15.270/445/1040 |
| vc110 | 15.945/627/1200 | 16.021/515/1309 | 17.815/359/1577 |
| slow_minus | 15.300/605/957 | 14.479/568/1026 | 17.244/483/1230 |
| slow_plus | 19.034/608/914 | 17.719/586/952 | 20.273/558/1159 |

| Gates and closure across all 110 six-year arms | dry1 | bare0 | bare1 |
|---|---:|---:|---:|
| Evaluated site-arm days | 240900 | 240900 | 240900 |
| True zero-GPP days | 7205 | 7205 | 7205 |
| Predicted zero-GPP days | 9047 | 9540 | 11008 |
| Missed true zero days | 2937 | 2726 | 2361 |
| False zero days | 4779 | 5061 | 6164 |
| Total mismatched zero days | 7716 | 7787 | 8525 |
| Actual dry half-hours | 636361 | 678518 | 833706 |
| Blocked half-hours | 278007 | 295087 | 376952 |
| Minimum half-hour mineral water (mm) | 113.215 | 113.208 | 113.246 |
| Daily endpoints below total MCR | 13100 | 13884 | 17411 |
| Maximum daily combined water residual (mm) | 1.65e-12 | 1.86e-12 | 1.87e-12 |
| Maximum half-hour soil residual (mm) | 2.57e-13 | 2.60e-13 | 2.57e-13 |
| Maximum absolute cumulative water residual (mm) | 3.64e-11 | 3.27e-11 | 3.64e-11 |
| Maximum live-carbon residual (gC) | 3.49e-12 | 3.13e-12 | 4.37e-12 |

The supervised continuation produces more dry and blocked
half-hours and false zero days, while reducing missed zeros.
Lower response error and precise conservation do not eliminate
the classification and absolute carbon errors.

## Continuous 48-year results

The primary physical panel admitted 021.0-111.0, 189.0-093.0,
and 313.0-079.0. Site 083.0-113.0 failed at the primary weather
stage because of the warm no-snow forcing gate. Its predefined
20-year fallback also failed due to the new heat profile outside
the warm branch. It contributes a physical failure for every
model, with no eligible numerical trajectory.

On the remaining three sites, all three models passed the full
48-year strict forecast, giving 3/4 planned and 3/3 physically
admitted sites per model, and all nine complete predicted
trajectories. For each model all 341640 prefix field samples
across its three trajectories match the six-year strict prefix
exactly, including every source-gate comparison. Thus each long
forecast reproduces its trained six-year behavior and evolves
continuously beyond it.

The source reference values for the two halves are six-year
metric conventions extended to 24 years, i.e. integrated fluxes
and terminal stocks. Carbon units are the packaged physical units.

| Site / 24-year interval | GPP | NPP | Ending AGB | Ending BGB |
|---|---:|---:|---:|---:|
| 021 1963–1986 | 29470.927 | 17437.689 | 88.033 | 48.219 |
| 021 1987–2010 | 29339.457 | 17185.274 | 106.580 | 39.496 |
| 189 1963–1986 | 21059.519 | 3623.664 | 34.235 | 16.803 |
| 189 1987–2010 | 38652.205 | 8218.675 | 97.777 | 34.315 |
| 313 1963–1986 | 14663.991 | 6480.716 | 54.813 | 31.366 |
| 313 1987–2010 | 20783.916 | 10306.240 | 143.261 | 55.870 |

Each bias below is signed (prediction minus physical) relative
percentage. The record retains corresponding absolute errors and
reference and forecast values at full precision.

| Site | Model | Half | GPP % | NPP % | Ending AGB % | Ending BGB % |
|---|---|---|---:|---:|---:|---:|
| 021 | dry1 | first | +11.28 | +11.97 | +22.49 | +14.73 |
| 021 | dry1 | last | +44.65 | +50.16 | +60.71 | +53.65 |
| 021 | bare0 | first | +14.54 | +15.46 | +25.95 | +18.24 |
| 021 | bare0 | last | +47.70 | +52.95 | +62.98 | +56.60 |
| 021 | bare1 | first | +12.72 | +14.12 | +25.24 | +16.68 |
| 021 | bare1 | last | +47.85 | +54.81 | +67.25 | +58.27 |
| 189 | dry1 | first | -8.75 | -12.08 | -12.65 | -10.42 |
| 189 | dry1 | last | +.73 | +4.48 | +1.61 | -.44 |
| 189 | bare0 | first | -8.66 | -11.87 | -12.36 | -10.20 |
| 189 | bare0 | last | +.72 | +4.43 | +1.70 | -.38 |
| 189 | bare1 | first | -8.51 | -11.13 | -11.28 | -9.28 |
| 189 | bare1 | last | +2.17 | +6.52 | +3.60 | +1.51 |
| 313 | dry1 | first | +4.43 | +10.49 | +12.47 | +6.33 |
| 313 | dry1 | last | +28.52 | +45.40 | +45.06 | +35.03 |
| 313 | bare0 | first | +6.57 | +13.70 | +15.83 | +9.72 |
| 313 | bare0 | last | +31.60 | +49.97 | +49.99 | +40.10 |
| 313 | bare1 | first | +6.20 | +14.69 | +17.36 | +11.40 |
| 313 | bare1 | last | +29.17 | +48.35 | +49.72 | +39.87 |

The comparatively wet 189 trajectory has low second-half carbon
biases, with no missed or false zero-GPP dates, no dry half-hours,
and all physical daylight supply counts reproduced on all 17520
days. Conversely, in 021 and 313, substantial positive GPP, NPP
and stock biases develop in the second half for all models.
Supervising the bare limit does not recover the source long-term
carbon trajectory on those sites. The long strict domain and
arithmetic-budget stability extend further than the source carbon
accuracy.

For clarity the source/forecast supply field is measured in
half-hours and the remaining zero fields in whole days. Each
half contains 8760 days.

| Site | Model | Half | Physical zero days | Missed zero days | False zero days | Physical supplied | Forecast supplied | Days with different supply count | Dry / blocked steps |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 021 | dry1 | first | 60 | 24 | 205 | 202818 | 196883 | 1092 | 26058/13174 |
| 021 | dry1 | last | 151 | 112 | 87 | 197746 | 202629 | 1253 | 15071/7691 |
| 021 | bare0 | first | 60 | 26 | 170 | 202818 | 198698 | 1063 | 22632/11436 |
| 021 | bare0 | last | 151 | 133 | 54 | 197746 | 206049 | 1205 | 8652/4447 |
| 021 | bare1 | first | 60 | 20 | 242 | 202818 | 194045 | 1231 | 31345/15869 |
| 021 | bare1 | last | 151 | 114 | 96 | 197746 | 202089 | 1274 | 16004/8200 |
| 189 | all three | first | 0 | 0 | 0 | 209616 | 209616 | 0 | 0/0 |
| 189 | all three | last | 0 | 0 | 0 | 209616 | 209616 | 0 | 0/0 |
| 313 | dry1 | first | 608 | 99 | 409 | 179096 | 171239 | 1563 | 55454/18667 |
| 313 | dry1 | last | 1087 | 206 | 472 | 162005 | 161432 | 1796 | 91298/39601 |
| 313 | bare0 | first | 608 | 61 | 459 | 179096 | 169847 | 1559 | 61830/20832 |
| 313 | bare0 | last | 1087 | 235 | 476 | 162005 | 162802 | 1830 | 88115/37322 |
| 313 | bare1 | first | 608 | 30 | 581 | 179096 | 164694 | 1702 | 81058/34513 |
| 313 | bare1 | last | 1087 | 153 | 569 | 162005 | 156719 | 1851 | 103700/50642 |

Over the three physically admitted 48-year trajectories per
model, the worst mineral state and independent closure were
as follows. Detailed closure and signed cumulative residuals
are also stored separately for each half.

| Metric | dry1 | bare0 | bare1 |
|---|---:|---:|---:|
| Minimum model half-hour mineral water (mm) | 113.541 | 113.529 | 113.631 |
| Maximum daily combined water residual (mm) | 1.67e-12 | 1.69e-12 | 1.45e-12 |
| Maximum source-step soil residual (mm) | 2.37e-13 | 2.46e-13 | 2.35e-13 |
| Maximum absolute cumulative water residual (mm) | 4.37e-11 | 4.37e-11 | 2.91e-11 |
| Maximum live-carbon residual (gC) | 8.31e-12 | 7.99e-12 | 8.89e-12 |
| Negative soil steps | 0 | 0 | 0 |

## Cost, source receipts and independent readback

Executed in the research checkout with parent SHA
95a165c1f42fb8559ff31d06e4b5cd28ee32abfd, using the pre-existing
bare_fit source and the added bare_generalize source. ORCJAX
JAX/JAXlib CPU x64, logical CPU 20, one PJRT process and one
OMP/OpenBLAS/MKL thread. Free virtual memory before the primary run
was 21.28 GiB, and the resource guards checked at least 9 GiB
available before each new case and 1100 CPU seconds and 1.8 GiB
peak working set as limits. All source and weight report hashes
were rechecked at completion.

| Cost | dry1 | bare0 | bare1 |
|---|---:|---:|---:|
| Six-year tail CPU s, 110 arms including scoring | 229.06 | 215.86 | 217.05 |
| Six-year tail wall s, 110 arms including scoring | 238.86 | 225.53 | 226.40 |
| Successful strict six-year execution CPU s, excluding scoring | 191.91 | 189.58 | 191.20 |
| Three 48-year strict forecasts CPU s | 43.84 | 42.25 | 41.78 |
| Three 48-year strict forecasts wall s | 44.92 | 43.57 | 43.14 |

The complete forecast process used 870.266 CPU s and 946.006
wall s, including physical-case IO, source verification, compilation,
scoring and repeated progress serialization. Peak Windows working
set was 824.230 MiB. The initial independent readback encountered
a verifier-only error because the strict ledger final state
archives the clock under column.canopy.clock. The producing source
was committed without modification
(0fc017a89373f217ea3883dc1ad897962158ccca), and the corrected
independent bare_readback.py uses the nested canopy clock and
binds the original candidate sources and receipts. There was no
repeat prediction after the verification fix.

Independent readback was successful, checking 330 daily and 330 final
six-year NPZ digests and stored metrics, 66 complete-site A/D scores,
and nine long daily/final packets, prefixes, periods and supply
counts. It additionally recomputes the strict mineral, combined,
interception and NPP daily closures plus dry/blocked, negative
and below-MCR checks. Readback used 11.391 CPU s, 11.617 wall s
and peak 135.340 MiB. Four lightweight tests passed and Ruff
passed. No validation/test numerical labels were opened.

~~~powershell
$env:PJRT_NPROC='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:JAX_ENABLE_X64='1'
$env:JAX_PLATFORMS='cpu'
$base='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining'
$x="$base/shared_20261219"
$out="$x/bare_generalize"
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.bare_generalize --root 'E:/ORCHIDEE-MAN-JAX' --panel "$base/compact_20261219/panel" --physical "$x/long_panel" --pilot "$x/pilot" --output $out --cache "$out/.cache" --cpu 20
conda run -n ORCJAX --no-capture-output python -B -c "from research.monthly_coarse_graining.paired_cost import pin; pin(20); import runpy; runpy.run_module('research.monthly_coarse_graining.bare_readback',run_name='__main__')" --panel "$base/compact_20261219/panel" --physical "$x/long_panel" --pilot "$x/pilot" --output $out
~~~

The result directory is
outputs/research/monthly_coarse_graining/shared_20261219/bare_generalize.
The manifest retains individual SHA-256 receipts for each full
forecast daily packet and final numeric state.

| Artifact | SHA-256 |
|---|---|
| bare_generalize/run.json | 13f0b5c3fb2c7806c4ffab83670ee6c15b899ae0d9c517b62c700891cd7f1cf7 |
| bare_generalize/archive_verification.json | ad05fc07eec2aad4e0d0795e1ad5804c1246544d66837f0f9f4f76685a4b8433 |
| bare_generalize.py, producing source | 3417a8bcf356d4cddae155bdde009d2c90dff088a6c65a238184b57617e4c221 |
| bare_readback.py, independent verifier | dc5bd3708c144250db0abfedeeda517a99c72bd9956d0e45b5b8ca1ba092bfca |
| long_panel/manifest.json | c73ac926d622388adb532e19753e8357fcd5fb7a2bead24f4c26953ba40b80ba |
| dry1 fit report | fbb63105527ee47a4e158b4f064c4c6d1f0cc44c81789323af8dcaf117f017c5 |
| bare0 fit report | 155572fac532603f54ebe5a36caed8c290d13e9f9fbf1201b8055cda4cff5693 |
| bare1 fit report | 05f10b404a983ca279508624eb6bab623af069737a07c4d032252e57c30d0c7b |
| dry1 final weight step 210 | 26b5c916715c7c7d6ce2cb7546639c6320920c09f40ad285befa4941f90f0d56 |
| bare0 final weight step 210 | 951eedd57ae89931795370093c38617a2d2deaca3c368224e5baff3c2e03e3c9 |
| bare1 final weight step 210 | 424d18621bb6092f5c1ce03cda5c28fb46e468d2b65a84fb9d24ed90bcbe0efb |
| Previously assessed dry1 prefix run.json | 54695436c8b4ddc513bfefe092aa7bcdbf7ffa6dbda4583e4856b9b1aa15ea4d |
| Previously assessed bare0 prefix run.json | 4426a9fbdfff9f61b0d745e6a64273ee2b7e338f647eb6fb9255a39021ce39fa |
| Previously assessed bare1 prefix run.json | b69fdb95b3d7d1de12a017ab0646884fa23e6bdbea415b712d18e626d3ff0424 |
