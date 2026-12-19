# Training diagnostic of the total mineral-water ledger

## Scope and method

This comparison uses only the prefix-eight training cohort of the
completed pilot ledger fits w0 (column feedback disabled) and w1
(column feedback enabled). Seven sites were admitted and one failed
physical admission. Each model starts every admitted site's five
ordinary arms independently from the same archived physical restart,
physiological parameters, and 1963–1968 DIM2 forcing. The two final
checkpoints each have 280 updates.

The independent strict evaluator remains ledger_assess.Ledger through
ledger_run.simulate and ledger_run.audit. Its model check and audit
reject every negative daily mineral-water amount. This supplementary
diagnostic calls the same complete-horizon training primal as
ledger_model.loss_trace, by invoking ledger_model._scan with
training=True, remat=True and retaining the daily record and final
state. Unlike a strict 1095-day block split, this permits a negative
amount to persist across day 1095 in the same way it does in the
training loss. The remaining source checks, carbon balance, canopy
balance, warm domain, nonnegative discharge and upper mineral capacity
still apply. No target enters the simulated recurrence. Negative
storage values are infeasible forecast failures, even when signed
arithmetic balances close precisely.

### Physical source labels

The original physical daily label packet records end-of-day 11-node
mineral moisture, interception store, integrated runoff and drainage,
and half-hour energy exchange transpir, wet and bare. In warm USDA2
the mineral amount in mm is the liquid moisture profile multiplied
by the nodal weights (dz[i]+dz[i+1])/2, taking the following thickness
as zero at the bottom boundary. This is the same integral as
water_ledger.weights and ledger_fit.labels (HYDROL source
hydrol.f90 6302–6314). The uniform-MCR total uses USDA_MCR[1] times
the sum of these weights. Below that total is a column diagnostic,
and it does not specify which soil layers are below their physical
thresholds.

The labels do not directly archive actual ground delivery, soil
evaporation ae or root uptake. The source half-hour ground delivery
is reconstructed in daily totals as rainfall minus wet evaporation
minus the change in interception store (compact_water.interception,
HYDROL hydrol_canop 4992–5117). Uptake is reconstructed as the sum
of the source energy transpir on intervals where the entering
humrel exceeds 1e-8. hydrol_water_stress_diagnostics constructs
us and humrelv=sum(us), with the absence and below-MCR gates on both.
The source compact_water.step calls flux_replay.uptake, which
distributes signed transpir over us when its sum >1e-8, yielding
that total. Initial us and each day's recorded exiting us are checked
against the stored source humidity classification, and the entry
seams are checked exactly.

Actual soil ae differs from the energy exchange bare flux because
compact_water.split_evaporation uses a carried ae, entering bare
limitation and the bare-tile fraction. The daily source ae is
reconstructed from ground delivery minus the mineral storage change,
uptake, runoff and drainage. The source daily labels contain the
maximum absolute half-hour soil and canopy residuals, so the absolute
daily ground reconstruction residual is bounded by 48 times the
source canopy residual and ae by 48 times the sum of the soil and
canopy residuals, plus reconstruction roundoff. The record includes
both daily and cumulative error bounds and discrepancies between
energy bare and inferred ae and between transpir and gated uptake.
The source's signed ae is thus a balance-derived estimate with a
measured bound. The modeled actual ae and uptake are the separate
ledger fields calculated by daily_evap.split (not inferred from the
forecast). This permits comparison of both energy exchange and
actual mineral withdrawal without substituting one for the other.

Each diagnostic reports the independent daily and cumulative
residuals for mineral, combined water, interception, live carbon
and NPP, alongside the model's signed water and carbon residuals.
Total flux and storage errors are retained over all 2190 days, before
the first negative end store, and through that day. For every first
deficit the previous end store, source and predicted contributions
on the crossing day, and available water before release are recorded.
Carbon metrics use the existing compact_score physically matched scores,
including the exact GPP zero-date mismatch. Complete strict sites
are assessed with the registered shared_score A and D metrics over
the five matched parameter arms.

## Strict outcomes and diagnostic alignment

All 70 training-primal trajectories were retained. The eighth site,
219.0-109.0, had a physical admission failure from an unsupported
daily plant transition and entered neither model. The separately
completed strict evaluations match the diagnostic classifications.

| Strict result | w0 | w1 |
|---|---:|---:|
| Successful arms of 35 | 32 | 33 |
| Complete five-arm sites of seven | 6 | 5 |
| Failed negative-storage arms | 3 | 2 |
| First failure clock exactly reproduced | 3/3 | 2/2 |
| Successful daily packets within 1e-8 | 32/32 | 33/33 |
| Successful final states within 1e-8 | 32/32 | 33/33 |
| Largest daily-packet absolute discrepancy | 2.38e-12 | 5.00e-12 |
| Largest final-state absolute discrepancy | 3.75e-12 | 4.80e-10 |
| Discrete or exact zero-GPP-date mismatches in aligned arms | 0 | 0 |

The numerical comparisons are within tolerance for every successful
packet. The full-horizon training primal and the strict 1095-day
two-block compilation do differ at floating-point roundoff, so
packet comparisons are not bitwise exact.

The four common strictly complete sites are 021.0-111.0,
189.0-093.0, 025.0-109.0 and 325.0-087.0.

| Common-site mean | w0 | w1 |
|---|---:|---:|
| A | .06059187 | .06599301 |
| D | .05406670 | .05444635 |

The strict completeness change is geographically uneven. w1 restores
all five arms at 083.0-113.0, while its vc110 arms at 109.0-107.0
and 313.0-079.0 become infeasible. Although overall there is one
additional successful arm, w1 has one fewer complete site and its
mean errors on the common strictly complete sites increase slightly.

## Daily mineral amounts per site and arm

Each cell is the six-year minimum ending mineral amount (mm) / number
of negative end days / days below the uniform-MCR amount
114.00000005 mm. Values rounded here are recorded with full precision
in run.json.

| Site | Arm | Physical | w0 | w1 |
|---|---|---:|---:|---:|
| 021.0-111.0 | base | 113.96/0/15 | 65.72/0/125 | 41.37/0/269 |
| 021.0-111.0 | vc90 | 113.97/0/5 | 130.42/0/0 | 80.92/0/86 |
| 021.0-111.0 | vc110 | 113.95/0/28 | 21.81/0/256 | 1.01/0/388 |
| 021.0-111.0 | slow_minus | 113.98/0/4 | 85.59/0/96 | 44.22/0/270 |
| 021.0-111.0 | slow_plus | 113.96/0/22 | 61.55/0/130 | 40.43/0/271 |
| 189.0-093.0 | base | 241.83/0/0 | 214.89/0/0 | 214.47/0/0 |
| 189.0-093.0 | vc90 | 259.01/0/0 | 277.00/0/0 | 271.57/0/0 |
| 189.0-093.0 | vc110 | 214.96/0/0 | 199.90/0/0 | 199.33/0/0 |
| 189.0-093.0 | slow_minus | 206.47/0/0 | 164.71/0/0 | 166.80/0/0 |
| 189.0-093.0 | slow_plus | 255.17/0/0 | 269.27/0/0 | 267.76/0/0 |
| 083.0-113.0 | base | 113.90/0/63 | -0.02/1/455 | 96.55/0/114 |
| 083.0-113.0 | vc90 | 113.88/0/9 | 134.49/0/0 | 135.35/0/0 |
| 083.0-113.0 | vc110 | 113.89/0/11 | -269.82/852/1487 | 20.13/0/464 |
| 083.0-113.0 | slow_minus | 113.88/0/60 | -1.39/12/466 | 95.06/0/127 |
| 083.0-113.0 | slow_plus | 113.88/0/62 | 1.61/0/388 | 95.44/0/117 |
| 025.0-109.0 | base | 313.09/0/0 | 303.96/0/0 | 309.52/0/0 |
| 025.0-109.0 | vc90 | 313.55/0/0 | 312.08/0/0 | 312.17/0/0 |
| 025.0-109.0 | vc110 | 304.53/0/0 | 294.07/0/0 | 300.75/0/0 |
| 025.0-109.0 | slow_minus | 313.09/0/0 | 304.45/0/0 | 309.96/0/0 |
| 025.0-109.0 | slow_plus | 312.92/0/0 | 303.76/0/0 | 309.30/0/0 |
| 325.0-087.0 | base | 306.12/0/0 | 283.38/0/0 | 281.89/0/0 |
| 325.0-087.0 | vc90 | 314.11/0/0 | 309.63/0/0 | 308.31/0/0 |
| 325.0-087.0 | vc110 | 281.05/0/0 | 298.49/0/0 | 297.82/0/0 |
| 325.0-087.0 | slow_minus | 283.29/0/0 | 300.51/0/0 | 299.97/0/0 |
| 325.0-087.0 | slow_plus | 312.93/0/0 | 308.67/0/0 | 307.27/0/0 |
| 109.0-107.0 | base | 114.06/0/0 | 124.44/0/0 | 124.56/0/0 |
| 109.0-107.0 | vc90 | 122.56/0/0 | 124.44/0/0 | 124.56/0/0 |
| 109.0-107.0 | vc110 | 113.95/0/8 | 124.44/0/0 | -78.18/184/564 |
| 109.0-107.0 | slow_minus | 114.00/0/1 | 124.44/0/0 | 45.40/0/210 |
| 109.0-107.0 | slow_plus | 114.01/0/0 | 124.44/0/0 | 124.56/0/0 |
| 313.0-079.0 | base | 113.87/0/239 | 43.87/0/393 | 14.71/0/480 |
| 313.0-079.0 | vc90 | 113.88/0/99 | 90.02/0/119 | 60.85/0/267 |
| 313.0-079.0 | vc110 | 113.85/0/199 | 4.78/0/568 | -23.88/96/656 |
| 313.0-079.0 | slow_minus | 113.87/0/263 | 44.59/0/390 | 12.47/0/508 |
| 313.0-079.0 | slow_plus | 113.87/0/188 | 48.15/0/371 | 18.09/0/469 |

| Across 35 six-year physical/diagnostic trajectories | Physical | w0 | w1 |
|---|---:|---:|---:|
| Minimum ending soil water (mm) | 113.847 | -269.823 | -78.179 |
| Negative days | 0 | 865 | 280 |
| Total negative-water deficit (mm-days) | 0 | 89684.39 | 7358.51 |
| Days below uniform MCR | 1276 | 5244 | 5260 |
| Maximum MCR deficit (mm) | .153 | 383.82 | 192.18 |
| Total MCR deficit (mm-days) | 22.55 | 367024.77 | 244091.07 |

The source does have small sub-MCR deviations, whereas the mineral
water deficits in the modeled columns are large. The timing and
magnitude of the deficits are useful diagnostics, even for some
strictly successful arms that stay positive. In w1 the days with
negative and very low amounts decrease in severity, but low-MCR
day frequency stays elevated.

## Water flux errors and the first deficit

The reconstructed source soil ae differs from energy bare by at most
2.85e-9 mm/day, within the maximum daily reconstruction bound
3.39e-9 mm (worst single-arm cumulative bound 1.51e-7 mm).
Source energy transpir and gated uptake have identical daily totals
across the 35 physical arms. The modeled ae and uptake also match
their energy analogues in this particular population (maximum
daily difference 8.88e-16 mm for ae and exactly zero for uptake).
The distinction
remains necessary for the ledger equations because the underlying
source gates and previous-ae state can make these quantities differ
in other runs.

Here are equal-arm means of six-year totals (mm), including infeasible
diagnostic continuations, with signed model minus source errors.
The terminal storage rows are stock amounts instead of flux sums.

| Term | Physical | w0 predicted | w0 error | w1 predicted | w1 error |
|---|---:|---:|---:|---:|---:|
| Rain | 11295.584 | 11295.584 | .000 | 11295.584 | .000 |
| Wet evaporation | 1274.611 | 1286.104 | +11.493 | 1301.276 | +26.665 |
| Ground delivery | 10020.992 | 10009.503 | -11.489 | 9994.330 | -26.662 |
| Energy bare | 2190.158 | 1970.715 | -219.443 | 2136.458 | -53.700 |
| Actual soil ae | 2190.158 | 1970.715 | -219.443 | 2136.458 | -53.700 |
| Energy transpir | 3026.736 | 2786.222 | -240.514 | 2941.511 | -85.225 |
| Actual uptake | 3026.736 | 2786.222 | -240.514 | 2941.511 | -85.225 |
| Runoff | 48.139 | 33.991 | -14.147 | 33.264 | -14.875 |
| Drainage | 4664.944 | 5140.362 | +475.419 | 4814.390 | +149.446 |
| Ending mineral water | 352.203 | 339.400 | -12.803 | 329.895 | -22.309 |
| Ending interception | .012138 | .008564 | -.003574 | .009253 | -.002884 |

For actual ae the mean absolute six-year sum error falls from
649.38 to 484.98 mm, for uptake from 328.41 to 203.27 mm and for
drainage from 841.93 to 555.89 mm. Mean absolute terminal mineral
amount error is 40.85 versus 41.71 mm. This distinguishes an
improved average partition from arbitrary compensation of positive
and negative flux errors.

The cumulative differences before the first negative-water day
are listed below. All deltas are model minus physical (mm); ground
is an input, while ae, uptake, runoff and drainage are subtracted
from available water. The first negative-day clock was independently
reproduced by the strict evaluator. Available before release is the
previous modeled amount plus that day's ground delivery minus the
actual ae and uptake.

| Model / site / arm | First clock | Ground delta | AE delta | Uptake delta | Runoff delta | Drainage delta | Previous ending storage delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| w0 083 base | 77424 | -26.562 | +64.701 | -33.083 | -4.484 | +60.177 | -113.874 |
| w0 083 vc110 | 70992 | -36.205 | +68.091 | +62.321 | -4.535 | +41.102 | -203.183 |
| w0 083 slow_minus | 77232 | -26.409 | +63.651 | -31.787 | -4.485 | +59.896 | -113.684 |
| w1 109 vc110 | 127536 | -324.270 | -432.640 | +266.819 | -8.766 | -36.206 | -113.476 |
| w1 313 vc110 | 99648 | -134.285 | +127.188 | +57.812 | -8.603 | -197.263 | -113.420 |

| Model / site / arm | Previous modeled storage | First-day available before release | Worst six-year storage |
|---|---:|---:|---:|
| w0 083 base | .1280 | -.02095 | -.02095 |
| w0 083 vc110 | .3193 | -.86526 | -269.82271 |
| w0 083 slow_minus | .3141 | -.03081 | -1.39424 |
| w1 109 vc110 | .5595 | -1.00948 | -78.17902 |
| w1 313 vc110 | .5753 | -.94232 | -23.88127 |

In every strict failure, available water is already negative when
the daily release calculation receives it. The release mixture
produces no positive discharge on such an input and preserves the
entire deficit, consistent with ledger_decoder.partition. The w0
deficits at 083 involve excess ae and drainage, sometimes combined
with excess uptake. The w1 deficit at 109 instead occurs despite a
large cumulative ae reduction and lower drainage, because reduced
ground delivery and excess uptake exhaust the reservoir. At 313,
reduced ground delivery plus excess ae and uptake exceed the
compensation from lower discharge. A single universal flux correction
is therefore insufficient to explain all failure arms.

The maximum independent daily and absolute cumulative signed
residuals over each model's 35 trajectories are:

| Closure | w0 max daily | w0 max cumulative | w1 max daily | w1 max cumulative |
|---|---:|---:|---:|---:|
| Mineral water (mm) | 1.88e-13 | 3.27e-12 | 1.85e-13 | 2.36e-12 |
| Combined water (mm) | 1.87e-13 | 3.62e-12 | 1.85e-13 | 2.66e-12 |
| Interception (mm) | 2.84e-14 | 6.57e-13 | 1.42e-14 | 7.86e-13 |
| Model water (mm) | 1.88e-13 | 3.63e-12 | 1.85e-13 | 2.64e-12 |
| Live carbon (gC) | 1.85e-12 | 2.33e-12 | 1.85e-12 | 5.58e-12 |
| Model carbon (gC) | 1.85e-12 | 2.21e-12 | 1.85e-12 | 5.69e-12 |
| NPP (gC) | 1.33e-15 | 2.20e-14 | 1.33e-15 | 9.99e-15 |

These near-machine-precision balances coexist with infeasible
negative and very low column amounts.

## Carbon diagnostics

The table includes every diagnostic trajectory, even ones which
became infeasible. The A/D scores for such sites therefore describe
the training objective only. The strict common-site comparison above
is the appropriate complete five-arm paired assessment.

| Site | w0 A / D | w1 A / D | w0 base GPP bias % | w1 base GPP bias % | w0 base missed/false zero days | w1 base missed/false zero days |
|---|---:|---:|---:|---:|---:|---:|
| 021.0-111.0 | .105517/.063534 | .115387/.058906 | +2.324 | +4.746 | 7/0 | 7/0 |
| 189.0-093.0 | .081346/.092264 | .080459/.090778 | -.885 | -.589 | 0/0 | 0/0 |
| 083.0-113.0 | .281045/.149768 | .216356/.117286 | +23.604 | +8.930 | 37/0 | 37/0 |
| 025.0-109.0 | .029696/.037044 | .049594/.051198 | -1.349 | -1.165 | 0/0 | 0/0 |
| 325.0-087.0 | .025809/.023425 | .018531/.016904 | -1.680 | -1.013 | 0/0 | 0/0 |
| 109.0-107.0 | .303074/.255288 | .293485/.258687 | +8.874 | +12.272 | 2/0 | 2/0 |
| 313.0-079.0 | .173699/.122174 | .220705/.122051 | +6.267 | +15.302 | 112/40 | 119/28 |

Across all 35 diagnostic arms mean absolute six-year GPP sum
error is 173.49 gC for w0 and 213.95 gC for w1. Missed physical
zero-GPP days total 787 versus 813 and falsely zero forecast days
total 199 versus 146. One w0 diagnostic GPP day is negative and
none for w1. Per-arm GPP, NPP, AGB, BGB, maintenance and growth
respiration biases and zero-date errors are retained in run.json.

## Reproduction and verified archives

The worktree parent was
37d1fd69a9c5a014ea17dcccd98dfc45e29df7e7, branch
research/efficient-differentiable-hybrid, with the untracked ledger
implementation and this diagnostic. ORCJAX CPU 16, x64 with JIT,
one PJRT process and one OMP/MKL/OpenBLAS thread. The diagnostic
started with more than eight GiB free physical and virtual memory.
Elapsed 181.252 s, process CPU 166.469 s, peak working set
676.559 MiB. The independent strict comparison and archive verification
both ran subsequently on CPU 16.

~~~powershell
$env:PJRT_NPROC='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:JAX_ENABLE_X64='1'
$env:JAX_PLATFORMS='cpu'
$base='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining'
$x="$base/shared_20261219"
$out="$x/ledger_measure"
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.ledger_measure --root 'E:/ORCHIDEE-MAN-JAX' --panel "$base/compact_20261219/panel" --pilot "$x/pilot" --output $out --cache "$out/.cache" --cpu 16
conda run -n ORCJAX --no-capture-output python -B -c "from research.monthly_coarse_graining.paired_cost import pin; pin(16); import runpy; runpy.run_module('research.monthly_coarse_graining.ledger_measure',run_name='__main__')" --root 'E:/ORCHIDEE-MAN-JAX' --panel "$base/compact_20261219/panel" --pilot "$x/pilot" --output $out --cache "$out/.cache" --cpu 16 --compare-strict
~~~

Three lightweight tests passed and Ruff passed. Independent NPZ
readback checked 175 files against their stored digests (35 physical
packets, 70 daily trajectories and 70 final states), recomputed
all diagnostic A and D scores, storage minima, negative/low-MCR
day counts, first failure clock, all six-year flux totals, GPP zero
dates and mineral/combined water closures. Strict success alignment
checked all saved daily fields and final state leaves and recomputed
the common-site score directly from strict saved trajectories.

The result directory is
outputs/research/monthly_coarse_graining/shared_20261219/ledger_measure.
Every archive's digest is in its corresponding site/arm record.

| Artifact or checkpoint | SHA-256 |
|---|---|
| ledger_measure/run.json | c83c30d212692eabcf030ecc8181c254e99741c0de013585a4af8b6b3e21d191 |
| ledger_measure/strict_comparison.json | dfea973911c3bb6e60e70373d8ba72657f5e28f369e93edb5f1d4d9767d3addf |
| ledger_measure.py | 5dec4fe0f146acc5902255c924315b232af60187b00032c479145b96ddfb711d |
| pilot/ledger_w0 fit report | 267bec4d13ec7518f81e989e59deafdc6780197858361ded2eb0f77019c38f69 |
| w0 weight step 280 | 4b552b8c56e2448c7d9aefb10f10b9d1d86530f56af47fc245b81a3d5f73565f |
| pilot/ledger_w1 fit report | a704f9ab8defa09aab162081c642558eaa68d26f95329dc56eca67f5ef93a6d8 |
| w1 weight step 280 | 3f47d3b7aa262139ec2e9104e57a54e8910ea0f431a165884235a345edc0e76a |
| pilot/eval_ledger_w0/run.json | 2dd3bc2ba9a0b72eaaa10520d6afb6c83c2d4872f42966eb07944c13ad8cfe85 |
| pilot/eval_ledger_w1/run.json | 2f8ca90412d69d7d9a0a965da5149bab8447d81ab4859359915dc2091fff1795 |
