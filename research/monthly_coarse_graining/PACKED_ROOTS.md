# Packed exact-support daily root uptake

`packed_roots.uptake(entering, wet, amount)` has the same five outputs as
`rooted_boundary.uptake`: final root weights, 48 half-hour mean
transpiration/photosynthesis water stresses, 48 growth-stress values,
48 maximum entering-support logits, and the `(48, 11)` moisture diagnostic
profile. It implements the same warm USDA2 PFT14 source reduction in
[`ROOT_REPLAY.md`](ROOT_REPLAY.md). The caller still owns the annual root
reset and step-entry shift. The kernel is usable directly as the lookup
in the rooted decoder, including under JAX differentiation.

## Equivalence of the support calculation

The Fortran branch is
`fortran_source/ORCHIDEE/src_sechiba/hydrol.f90::hydrol_soil` 6584–6629
and 6641–6673, with the source growth calculation at 6680–6688. The
corresponding existing JAX recurrence is `root_replay._step`. It uses
`profile[t,j] = where(wet[t,j] > 0, amount[t,j], 0)`,
`s[t,j] = clip(profile[t,j]/PCENT, 0, 1)` with `PCENT=0.8`, and sets
`s[t,0]=0`. With support `E` at the beginning of a half-hour, the candidate
is `s[t]` on `E`. If its sum is positive, normalize by that sum. Otherwise
retain the entering vector. The source phenology factor uses
`sum(roots*profile)`; the transpiration factor uses `sum(roots*s)`.

Interpret the 48 flags `s[t,j] > 0` as the fixed-length binary code of each
layer, with the first half-hour at bit 47 and the last at bit 0. Signed
64-bit storage can represent the largest 48-bit code, `2^48-1`. Consider
only layers with nonzero entering root weights.

Initially every eligible layer matches the empty prefix. Assume that
after `t` intervals the surviving layers match the largest `t`-bit
prefix among the initially eligible layers. If any of these survivors
has positive stress in the next interval, the largest prefix's next bit
is 1 and precisely those wet survivors remain. If they are all dry, the
next bit is 0 and the complete previous support remains. This is the
source's candidate-positive/zero-sum rule, so induction gives the complete
support prefix sequence. A lexicographically maximal full code has the
maximal prefix at every length. A direct bitwise right shift and equality
comparison against that winning code supplies the support both before and
after any half-hour, including ties. The original `roots != 0` mask
restricts all prefix matches; if there are no entering roots, they remain
zero and the original gate is `-inf`.

The positive stress flags are constructed from the actually clipped
stress. A positive decoder wet logit with an exactly zero amount does
not mark a positive root candidate; the top layer can never contribute
positive stress. The gate is the maximum original logit over the
*entering* support, including ties. Growth is computed with the original
profile and selected roots, including the mathematical zero-candidate
retention behavior when a top root is supplied outside the admitted
physical PFT14 domain.

The selected support before each row determines its candidate and exact
source normalization. The most recent successful row index is obtained
without a recurrence from the prefix's least significant set bit,
`prefix & -prefix`, and integer count-leading-zeros. Each row selects the
normalized vector from that earlier positive update, or the original
entering vector for an all-zero prefix. Importantly the normalization
uses the *before-row* support, including a candidate whose current stress
is exactly zero. This preserves the JAX clip-boundary derivative of a
weight lost at that row and the retained derivative on later dry rows.
The support predicates remain nondifferentiable in the same way as the
source `roots != 0` condition.

## Numerical guard

The discrete proof requires any positive stress that participates in a
normalization to remain nonzero after its quotient. The implementation
checks positive binary64 bit patterns near the subnormal boundary because
a floating comparison can flush a denormal to zero. A candidate near
that boundary can underflow even when its pre-normalization stress is
positive. Positive raw profiles below 16 times the smallest normal
binary64 value therefore use the original ordered `_step` scan.

An additional arithmetic-order guard selects the original scan on any
positive clipped stress below `2^-20`. It does not change the native
stress, activity, total-sum or root-support thresholds. The guard avoids
amplified rounding in normalization derivatives where a tiny positive
denominator causes subtraction of terms of order `1/stress`.

The original first implementation passed all physical forward checks but
its six-year JVP at 109 day 64, final rooted layer 8, had a `5.186e-10`
absolute discrepancy. The source primal weight is exactly one there;
the actual last wet interval is 19, with moisture
`2.7840231178994455e-9` and direction `-0.00904877292741797`. The source
quotient-rule tangent is `2.3135021586388164e-10`, and the initial packed
arithmetic gave `-2.872505679020128e-10`. The whole root tangent relative
L2 discrepancy was `1.480e-15`, and the original physical outputs remained
at double-precision accuracy. A single-root, single-wet-interval regression
reproduced the same failed absolute comparison. In the guarded version
the exact source scan executes on that day. The guard was tested with the
original absolute `1e-10` tolerance on three six-year JVP and VJP
directions. For 109, 359 and 021.0-111.0 annual base inputs the conservative
positive-small-stress guard has 311, 0 and 15 affected days out of 2,190.
It is an execution guard for marginal arithmetic, not a new modeled
physical threshold or a guarantee of bitwise-equivalent arbitrary AD
direction magnitudes. Nonfinite stress and non-binary64 or other day
shapes also execute the original ordered scan. The fallback calls
`root_replay._step` independently of the decoder dispatch, so substituting
the packed function at the decoder entry cannot recursively invoke itself.

## Forward and derivative validation

We use five original, nonmixed physical arms (`base`, `vc90`, `vc110`,
`slow_minus`, `slow_plus`) at the two development sites and the seven
admitted sites in the fixed training prefix of eight. The upstream failed
site 219.0-109.0 remains recorded. The existing label source, matching
case/arm digests and USDA2 initial roots are checked. No validation, test
or mixed-direction trajectories are involved. The physical post-HYDROL
`shumdiag` is the exact amount; synthetic signed logits are positive
where this profile is positive, negative elsewhere, with deterministic
layer-specific magnitude. The physical truth does not contain decoder
logits. Gate equivalence is therefore a comparison of the two functions
on identical synthetic logits.

All 45 six-year trajectories (98,550 days, 4,730,400 half-hours) pass
the existing root replay `1e-10` absolute gate and every discrete gate.
There are 98,027 all-zero observed half-hour profiles. Both the complete
outer day recurrence with source annual resets and the conditional day
replay on the exact previous-day physical roots are evaluated. Packed
versus ordinary rooted scan results are elementwise exact in both cases,
including the synthetic maximum logits and the conditional output profile.
Across the packed comparisons with the original physical labels, maximum
absolute discrepancies are `3.33e-16` root weights, `7.77e-16` humrel,
`7.77e-16` growth, `6.66e-16` end us. The physical support, zero stress,
`humrel > 1e-8` and growth-zero decisions have zero mismatches.

Adversarial deterministic cases independently verify wet-logit ties,
alternating/dry profiles, positive-logit zero amounts, absent roots,
top-layer retention, late wet intervals and tiny positive support.
One-day JVP/VJP as well as both complete six-year AD workloads are
compared against the original scan with fixed random directions and
cotangents on 109, 359 and 021.0-111.0 base profiles. The maximum six-year
JVP and VJP discrepancies are `4.18e-12` and `1.46e-11` respectively,
both smaller than `1e-10`; the maximum relative L2 discrepancies are
`2.74e-15` and `3.56e-16`. The six-year AD outputs are all finite. The
absent-root adversarial case retains the source's `-inf` logits, including
the primal component of JVP evaluation; the native and packed nonfinite
masks are identical. The tests also directly compare the full derivative
outputs for random sparse input masks.

## Paired CPU costs

JAX 0.10.1 CPU x64, ORCJAX Python 3.11, CPU 22, `PJRT_NPROC=1`, and one
BLAS/MKL/OpenMP thread. All compiles and initial synchronization are
excluded from the timing. The day benchmark uses five alternating
repeats of 1,000 individually synchronized JIT calls (including Python
call overhead). The six-year benchmark uses five alternating repeats of
the complete 2,190-day `lax.scan`, with the day's operation checkpointed
as in long rooted differentiation. These outputs contain recurrent roots,
stress and gates; the single-day call additionally returns the emitted
profile. All calls are synchronized before timing stops.

| Site | Day forward old → packed (µs) | Day JVP old → packed (µs) | Day VJP old → packed (µs) |
| --- | ---: | ---: | ---: |
| 109 | 155.69 → 136.64 | 230.87 → 217.78 | 377.51 → 167.22 |
| 359 | 148.75 → 131.31 | 227.89 → 191.58 | 387.27 → 154.64 |
| 021.0-111.0 | 152.76 → 131.85 | 255.74 → 194.78 | 393.39 → 160.11 |

| Site | Six-year forward old → packed (ms, speedup) | Six-year JVP old → packed (ms, speedup) | Six-year VJP old → packed (ms, speedup) |
| --- | ---: | ---: | ---: |
| 109 | 146.63 → 68.84, 2.13× | 258.31 → 146.40, 1.76× | 445.85 → 221.28, 2.01× |
| 359 | 149.54 → 51.41, 2.91× | 269.96 → 124.43, 2.17× | 435.50 → 136.67, 3.19× |
| 021.0-111.0 | 173.24 → 66.81, 2.59× | 243.13 → 133.59, 1.82× | 442.82 → 147.85, 3.00× |

The six-year forward per-day amortized cost is 66.95–79.10 µs for the
source scan and 23.48–31.44 µs for the guarded packed calculation. These
are the root recurrence costs in isolation on prescribed profiles. They
do not measure whole rooted-model training time. The audit's peak working
set was 539.94 MiB and its total wall time was 128.25 s.

## Reproduction and deliverables

Run from the research checkout with CPU 22 and a fresh output directory.

```powershell
$env:PJRT_NPROC='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$base='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.packed_roots --root 'E:/ORCHIDEE-MAN-JAX' --compact "$base/compact_20261219" --output "$base/shared_20261219/packed_roots/recheck" --cpu 22
```

The final evidence is `shared_20261219/packed_roots/final/run.json` with
SHA-256 `cfc912138609a16ca6c0e097a9f4b9784db0c96cbb65cccf1975dbeb569ca66c`.
It retains each physical label digest and case, admission roster, original
source digests, per-field and per-arm numerical gates, AD edge checks,
paired timing samples, compilation details and memory. The source
checkout HEAD during the final run was
`2eb43a8638c09fd87e02e832811e69720a788863`; the physical source tree was
`6219279e75803ed1d36847771e56e18689a55001`.
`packed_roots.py` SHA-256 is
`e3f2d00bbcdc37c41ba41ef0afacddc59711bb203c153e7bf82dd1d87949b44d`.
The initial forward audit `packed_roots/run.json` (SHA-256
`c944a0afdd02e789a4f514a14296c18434b619761dafe51304850ec46cbe901a`)
and the exact isolated initial AD discrepancy `packed_roots/initial_ad_failure.json`
(SHA-256 `e8f3c5712efdce1e7840335dd7eb917f2e8cff3f21176009f7a70c62310905fa`)
are retained alongside it. Six targeted tests passed in 26.98 s on CPU22
(peak 368.27 MiB); Ruff check and formatting passed.
