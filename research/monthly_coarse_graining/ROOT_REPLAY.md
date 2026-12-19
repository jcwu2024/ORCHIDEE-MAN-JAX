# Replay of the warm PFT14 dynamic roots from `shumdiag`

`root_replay.day(roots, shumdiag)` advances the 11 entering root weights
over the 48 post-HYDROL moisture diagnostic profiles of a day. The input
shapes are `(11,)` and `(48, 11)`. It returns the end root vector `(11,)`
and the post-HYDROL `humrel` and `vegstress` (growth) series, each `(48,)`.
It can be called under `jax.jit`, `jax.lax.scan` and JAX differentiation.
The first photosynthetic exchange uses the previous half-hour's `humrel`.
To assemble the day's exchange inputs, prepend the entering `humrel` and
use the first 47 values of this function's output. At the beginning of a
source year the caller must substitute `site.initial_roots` as in
`compact_prepare.reset` (208–255, specifically 221–223). The source resets
root weights without changing the previous `humrel`.

## Algebraic source reduction

The admitted case has one full-cover PFT14 tree, the active mineral soil
tile, USDA texture 2, zero ice and legacy water stress. The source
parameters from `fortran_source/ORCHIDEE/src_parameters/constantes_soil_var.f90`
260–294 and `jax_orchidee/sechiba/hydrol.py` 69–82, 107–148, 180 are
`mcr = mcw = 0.057`, `mcf = 0.071`, `mcs = 0.41` and `pcent = 0.8`.

Let \(W_j\) be the integrated liquid water in diagnostic layer \(j\),
and \(W_{w,j},W_{f,j},W_{s,j}\) the integrated wilting, field-capacity and
saturation thresholds. The diagnostic layer integration is the same
positive linear stencil on water and the three constant mineral profiles
(`hydrol.f90::hydrol_soil` 6473–6521, `hydrol.py` 7312–7344). In the warm
mineral branch, the effective and temporary thresholds coincide. The two
source steps give

\[
u_j=\operatorname{clip}_{[0,1]}
\left(\frac{W_j-W_{w,j}}{W_{s,j}-W_{w,j}}\right),\qquad
h_j=\operatorname{clip}_{[0,1]}
\left(u_j\frac{mcs-mcw}{mcf-mcw}\right).
\]

The source `hydrol_soil` wetness calculation is at `hydrol.f90` 6554–6562;
`hydrol_diag_soil` converts it into `shumdiag` at 9254–9270. The matching
JAX routines are `hydrol_soil_layer_diagnostics`, 7440–7464, and
`hydrol_shumdiag`, 7733–7779. The ratio in the second step is greater than
one. The layer stencil implies
\((W_{s,j}-W_{w,j})/(W_{f,j}-W_{w,j})=(mcs-mcw)/(mcf-mcw)\).
Consequently `shumdiag` \(h_j\) is the same clipped wilt-to-field-capacity
factor as the source phenological growth stress (`hydrol_soil` 6680–6688;
`hydrol_water_stress_diagnostics` 7601–7608). The source legacy factor in
the dynamic roots and transpiration/photosynthesis stress is

\[
s_j=\operatorname{clip}_{[0,1]}(h_j/0.8),\qquad s_1=0.
\]

The already-clipped growth factor is sufficient for this expression because
`pcent <= 1`. The top-layer exclusion and positive-only normalization
are the source dynamic-tree path in `hydrol_soil` 6570–6635 and
`hydrol.py` 7515–7597. With entering weights \(r_j\), set
\(c_j=s_j\mathbf 1_{r_j\ne0}\). If \(\sum c_j>0\), the new weights are
\(r'_j=c_j/\sum c_j\). Otherwise retain \(r_j\). No threshold tolerance
is used for root support or the normalization gate. The source outputs are

\[
\mathrm{humrel}=\sum_j r'_j s_j,\qquad
\mathrm{growth}=\sum_j r'_j h_j.
\]

The transpiration sum excludes the top layer through `s[0] = 0`, whereas
the growth sum covers all levels as in `hydrol_soil` 6641–6688. Each valid
source root profile has exactly zero top weight.

## Under-residual branch

The source `is_under_mcr` flag is applied after the roots and growth have
been calculated. It sets `us`, `humrel` and `soil_wet_ns` to zero, while
the already-computed growth and roots remain (Fortran `hydrol_soil`
6699–6725 and JAX `hydrol_water_stress_diagnostics` 7610–7628). An arbitrary
wet input artificially paired with a true mask therefore yields an
all-zero observed profile but can have positive growth and changed roots.
Such arbitrary diagnostic inputs do not have a unique inverse.

In the admitted USDA2 branch the flag is the output of the prognostic
residual smoothing, not an independent mask. This distinction matters.
`hydrol_soil_smooth_under_mcr` in `hydrol.f90` 7664–7744 and
`hydrol.py` 13262–13335 raises every under-residual node to the residual in
the top-to-bottom sweep, propagating its deficit into the next node. Thus
only the bottom node can then have a remaining deficit. The bottom-to-top
sweep tries to obtain the missing water from the preceding layer. If the
remaining deficit reaches the top (`excess_top > min_sechiba`, unchanged
source `1e-8`), the intervening layers could not absorb that deficit and
have all been raised to the residual. The source restores the top to the
residual and subtracts the common positive volumetric deficit
`excess_top * dz[1] / (2 * zmaxh * 1000)` from the entire column. Thus in
real arithmetic every final node is below `mcr`. Here `mcr == mcw` and the
liquid reconstruction is bounded above by total water (`hydrol_mc_to_mcl`,
12244–12265). The positive layer stencil makes all raw layer growth and
transpiration factors zero, and the dynamic-root normalization takes its
zero-sum arm. This physical source route restores the identifiability of
the warm single-mineral USDA2 outputs even when `shumdiag` is masked. The
test exercises the actual smoothing with under-residual profiles and also
demonstrates the distinct unrestricted-mask counterexample.

## Training-label replay audit

Both 109 and 359 were replayed from their actual annual `site.initial_roots`
for seven arms of six years apiece. The first three frozen panel train
sites (021.0-111.0, 189.0-093.0 and 083.0-113.0) supplied six-year base
arms. No validation or test scientific values were read. There are 17
trajectories, 37,230 days, 1,787,040 half-hours and 102 annual root resets.
`root_replay_check.py` verifies each exact case, initial and arm receipt
and source clock. It uses `humrel[:, 1:]` followed by `next_humrel` to
reconstruct the post-HYDROL truth, avoiding an interval shift. The stored
`growth` and `shumdiag` are already post-HYDROL. The label archive contains
daily end `roots` and `us`, and half-hour `humrel` and growth, rather than
the entire true root-vector sequence or an explicit `is_under_mcr` flag.

The continuous root replay consumes only the moisture profiles and its
own prior roots with the source annual reset. A second conditional daily
replay starts each day from the true previous-day roots (or the annual
reset). Both show the same overall maxima and zero exceedances of absolute
`1e-10`.

| Site (arm count) | All-zero half-hours | Fully zero days | End root max abs | Humrel max abs | Growth max abs | End us max abs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 109 (7) | 60,059 | 485 | 2.22e-16 | 6.66e-16 | 6.66e-16 | 5.55e-16 |
| 359 (7) | 0 | 0 | 5.55e-17 | 7.77e-16 | 6.66e-16 | 1.25e-16 |
| 021.0-111.0 (1) | 452 | 4 | 2.22e-16 | 6.66e-16 | 6.66e-16 | 3.33e-16 |
| 189.0-093.0 (1) | 0 | 0 | 5.55e-17 | 6.66e-16 | 6.66e-16 | 8.33e-17 |
| 083.0-113.0 (1) | 2379 | 22 | 2.22e-16 | 5.55e-16 | 5.55e-16 | 3.33e-16 |

In all 62,890 fully zero half-hour profiles the true growth and `humrel`
were zero. In all 511 fully zero days the source daily root vector was
exactly equal to its entering roots. The five discrete checks (end root
support, end uptake support, `humrel == 0`, `humrel > 1e-8` and
`growth == 0`) had zero changes in either replay. The archived labels
cannot distinguish under-masked from ordinarily dry zero profiles. The
source route and these physical conditional replays establish reconstruction
to machine precision on the tested trajectories, rather than a bitwise
identity of the rearranged floating-point operations.

## CPU benchmark and evidence

The whole audit used ORCJAX Python 3.11, JAX 0.10.1 CPU x64 and one logical
CPU (20), using the archived 359 base moisture input for performance tests.
Five synchronized warm repeats of the six-year 2190-day continuous scan
had median wall 0.08182 s (37.4 microseconds per day) and CPU 0.07813 s.
A separately compiled `day` called synchronously 1000 times per repeat
had median 66.0 microseconds wall per day including Python-call overhead
(five repeats). Compile times were 1.690 s for the six-year scan, 0.391 s
for conditional vectorized replay and 0.190 s for the single day. Peak
checker working set was 247 MiB. The four portable tests passed, including
source-branch parity, support loss and zero-candidate retention, actual
under-residual smoothing and the unrestricted-mask counterexample, and a
local JVP versus central finite difference. Ruff passed.

The raw per-arm receipts, timings, element-level maxima, exact counts and
first/worst source clocks are in
`outputs/research/monthly_coarse_graining/shared_20261219/root_replay/final/run.json`.
The original identical-numerics run and source snapshot are preserved in
the parent evidence directory (`run.json` and `root_replay_initial.py`).
The module's final change clarified the docstring to distinguish the
admitted smoothing route from an unconstrained mask and the full numeric
audit was repeated with the final source identity.
