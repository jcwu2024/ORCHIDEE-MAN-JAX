# Independent parameter directions for six-year physical labels

`panel_directions.py` augments the fixed ordinary daily physical label
library with single-parameter interventions. Site order is frozen to the
two development sites 109 and 359 followed by the first eight training
sites in the panel selection
`9a10065cc71f78500422e11572a108bab9a6dfd1382f4b4b0d724045e89b3ef1`.
The eight selected training sites, in order, are
021.0-111.0, 189.0-093.0, 083.0-113.0, 025.0-109.0, 325.0-087.0,
109.0-107.0, 313.0-079.0, and 219.0-109.0. None of the development sites
are in this shared-model training selection. A training site must already
have an ordinary `admitted` label receipt; a terminal failure is preserved
and no additional site is drawn. The validation and test label
archives are outside this job's input set.

The ordinary fixed-ARJV VCMAX25 perturbations `vc90` and `vc110` already
exist in the original daily physical label library. The new directions
complement them with the following independent parameter interventions.

| Arm | VCMAX25 | MAINT_RESP_SLOPE_C | ALLOC_MIN | RESIDENCE_TIME | ARJV |
| --- | ---: | ---: | ---: | ---: | --- |
| `base` | 1 | 1 | 1 | 1 | original |
| `resp_minus` | 1 | 0.85 | 1 | 1 | original |
| `resp_plus` | 1 | 1.15 | 1 | 1 | original |
| `alloc_minus` | 1 | 1 | 0.90 | 1 | original |
| `alloc_plus` | 1 | 1 | 1.10 | 1 | original |
| `residence_minus` | 1 | 1 | 1 | 0.90 | original |
| `residence_plus` | 1 | 1 | 1 | 1.10 | original |
| `linked_minus` | 0.90 | 1 | 1 | 1 | 100 / new VCMAX25 + 0.875 |
| `linked_plus` | 1.10 | 1 | 1 | 1 | 100 / new VCMAX25 + 0.875 |

The four numerical columns are multipliers of each case's own calibrated
physical values. The linked ARJV formula is the paper's
`fortran_run_scripts/paper_250919/c2.4_Model_run_functions_sensitivity.py`,
`make_job`, lines 145 and 149. That source writes the independently
scaled four parameters at lines 154–157 and constructs them at 284–287.
The compact original `compact_prepare.initialize` reads ARJV into its
`Site` packet at line 159. `compact_model.exchange_step` passes that live
site field to the original C3 exchange at lines 80–81. Each linked arm
therefore changes the four-parameter input's VCMAX25 component and the
site's ARJV field together. All other site fields and case arrays are
unchanged. The same original living and fast states and source clocks
enter each arm. The original carbon kernel updates Vcmax in its daily
feedback using the new VCMAX25, after the first day's entry canopy state.
No preceding year is reconstructed under the intervention.

For each of the original cases the code passes 2,190 continuous days into
the unchanged `daily_labels.simulate` function. The development 109
case uses 2002–2007, the other cases use 1963–1968. The compiler caches
the checked native executable by input pytree structure and array signature.
The changed site, full intact initial state, actual parameter vector and
original atmosphere remain dynamic arguments. No accelerated water/heat
variant or learned decoder enters this scan.

The new base compares every archived daily and half-hour physical base
label against the original base read by the public `daily_fit.labels`
reader. Numeric fields use the original `atol=1e-8`, `rtol=0` comparison
and bool/int states, zero GPP steps and zero GPP days require exact
equality. Differences and maximum errors are recorded by field. If a
zero-control comparison fails, its native checked output is retained as
`base-diagnostic.npz` with digest, and the failed base is identified
separately. Each perturbation still has its own complete native audit,
`daily_labels.validate`, and checkify result. The original first-day LAI,
vegetation, Vcmax and growth temperature are explicitly checked against
the unchanged input state. The annual summary provides GPP, NPP,
respiration sums and end stocks, their differences from the independently
archived matching-year base, and the ordinary carbon/water/energy closure
checks. Failed arms have their actual parameter vector, multiplier, ARJV,
failure stage and reason in `run.json`. No gates are weakened.

Each site output is `shared_20261219/directions/<site>/run.json` and its
successfully generated `<arm>.npz`. The `source` and `script` identity
fields match the unmodified original daily label reader contract; `caller`
identifies the directional wrapper. Actual `arjv`, `multipliers` and
`parameters` are stored per arm. A consumer of `daily_fit.labels` must
apply the recorded arm-specific ARJV to its live site for linked arms.
`design.json` freezes the complete scope, while terminal `receipt.json`
and `inventory.json` identify success, individual failed arms and upstream
failures without changing the station list.

## Completed results

The two development sites and the first seven training sites completed
their original base and all eight new interventions. The final frozen
training site, 219.0-109.0, had an ordinary label receipt with
`JaxRuntimeError: unsupported daily plant transition (check failed)`.
Its directional receipt records `upstream_failed` and the ordinary label
receipt digest, with no new direction arrays. The fixed training assignment
therefore gives seven completed directional training sites.

All 81 completed six-year arms passed the original audit, validation
and public label-reader checks. These comprise 72 supplemental directions
and nine regenerated zero controls, 177,390 arm-days and 8,514,720
half-hours. Each of the nine zero controls agreed exactly with the
original six-year base across every numeric field and discrete readout.
The maximum independent closure residuals across the completed arms were
1.92e-12 g C m⁻² for live carbon, 1.34e-15 g C m⁻² for NPP, and
1.44e-10 for the soil water budget, with all native thresholds satisfied.
The other maxima and full yearly summaries are preserved by arm.

| Site | Role | Status | Wall time (s) |
| --- | --- | --- | ---: |
| 109 | Development | 9 arms | 166.64 |
| 359 | Development | 9 arms | 150.87 |
| 021.0-111.0 | Train | 9 arms | 152.88 |
| 189.0-093.0 | Train | 9 arms | 151.46 |
| 083.0-113.0 | Train | 9 arms | 163.90 |
| 025.0-109.0 | Train | 9 arms | 158.49 |
| 325.0-087.0 | Train | 9 arms | 157.98 |
| 109.0-107.0 | Train | 9 arms | 168.09 |
| 313.0-079.0 | Train | 9 arms | 143.75 |
| 219.0-109.0 | Train | Upstream failure | — |

A single CPU6 process completed the work with maximum working set
850.98 MiB. Sum of completed site wall times was 1,414.04 s, of which
1,293.10 s was synchronized native trajectory execution. The 81 checked
NPZ files total 1,236,122,712 bytes. The final verification reread every
NPZ digest, per-site manifest digest and receipt; also every recorded
parameter vector, multiplier, actual ARJV, six annual summaries and
source identity. All those comparisons passed.

The checkout HEAD at launch was
`06f334e28fbc1ccc6e3222d67c3be63056f3d344` (the first five sites).
The subsequent four completed sites recorded HEAD
`ddcb7d7785e6876b06ba8e82b3957aa99af1f9cd` after concurrent research
commits. All per-site reports retain physical `jax_orchidee` tree
`6219279e75803ed1d36847771e56e18689a55001` and identical physical source
script hashes. The original daily_labels script hash is
`b99ecb56770f215912476b99dfacac499ac51a6ab6a85a911e5c285f12ad16ab`.
The directional wrapper hash is
`431d69afb32f4e0eb5a257cc31fbbd77ae436b761c03b59f0a5b0227187311c1`.
The final frozen `design.json` SHA-256 is
`a3fc65516c3ac0012e0f0f5b2ccfe5c349cae3084ac3a25b7ec2ee333baffd47`
and `inventory.json` SHA-256 is
`aa0d1d07b8062774adaee87e7df6b75f634f730f53ddacf0c9132968dd106da3`.
Three lightweight tests passed for independent and linked parameter
values, exact/discrete zero readback and year alignment in the annual
differences. Ruff check and formatting passed.

## Reproduction

Run from the research checkout with ORCJAX, CPU 6, `PJRT_NPROC=1`, CPU x64
and one BLAS, MKL and OpenMP thread. Use a fresh result path, or the existing
directory to verify and continue its prior receipts. The unchanged original
ordinary label jobs must publish their respective terminal receipts before
the direction worker uses the training sites. Only the first eight
training IDs are inspected for readiness.

```powershell
$env:PJRT_NPROC='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$compact='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/compact_20261219'
$directions='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/shared_20261219/directions'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.panel_directions --root 'E:/ORCHIDEE-MAN-JAX' --compact $compact --output $directions --cache "$directions/.compile-cache" --cpu 6 --wait-seconds 30
```
