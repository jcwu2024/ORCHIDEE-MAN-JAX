# Following a root-water discrepancy for 50 years

The [PFT14 forward comparison](../validation.md#forward-comparison) used
revision [`6a006d79`](https://github.com/jcwu2024/ORCHIDEE-MAN-JAX/commit/6a006d79808fc4a14f967239fd4938bc7e5ecbfe),
with Git tree `551ac6878b271fa4df1863bf7274e0a889b303d1` for
`jax_orchidee`. **598 of 669 sites passed directly.** The experiments below
investigate the 71 exceptions. A successful intervention leaves the
unmodified result in the original comparison. **Six sites now have
whole-site explanations and 65 remain unresolved.** Four involved
rounding near the wilting point. At `073.0-115.0` and
[`083.0-117.0`](pft14_physical_review.md), the tests identified how
an incoming moisture difference was amplified. Its initial source
remains unknown in both cases.

## What counts as an explanation?

1. Reproduce the discrepancy with the site's actual predecessor, forcing,
   parameter settings and half-hour clock. Compare the unaltered calculation
   with a control that runs the intervention code and writes the original
   value back. Check the observed daily outputs, annual comparisons and
   year-end state.
2. Identify a specific arithmetic or process difference on a matched input.
   Check the actual write and next read. A different water profile can
   produce different root weights with identical process logic.
3. Change the identified quantity once, then carry each year's own state
   forward with no further intervention. Keep the verified pre-event years
   common to both trajectories. Record which original discrepancies
   disappeared, persisted or appeared for the first time.
4. Reapply the [original tests](paper_scientific_acceptance_policy.md) to
   all 200 annual values and the four 1961–2010 series. A local response,
   a good first year or an improvement in the number of passing years
   alone cannot establish a whole-site explanation.

The earlier [three site comparisons](pft14_biomass_balance.md#following-single-interventions-to-2010)
account for the annual discrepancies at `185.0-097.0`, `305.0-073.0` and
`319.0-073.0`. At a different site,
[`083.0-105.0`](pft14_growth_and_supply.md#how-long-did-a-single-root-adjustment-last-at-0830-1050),
the early improvement did not persist.

## What happened when we followed the same intervention rule at more sites?

Of the 68 unresolved sites after the first three explanations, 60 were
available for the initial review. A later physical audit included the
other eight sites and preserved the original tables. We tested one
change to soil water, its dry-state indicator
or the root profile at 38 sites with suitable records. The intervention
step and state differ by site. This was a targeted test of plausible
causes, so the results do not estimate their frequency across all sites.

| Outcome over 1961–2010 | Count |
| --- | ---: |
| Previously outside the annual tolerance, now within | 641 |
| Outside in both runs | 2,323 |
| Previously within, now outside | 484 |
| Within in both runs | 4,152 |
| Complete series passing both tests before → after | 33 → 31 of 152 |

At eight sites the first failing year moved later or disappeared. Seven
of those sites failed again before the end of 2010. At three other sites
the first failure moved earlier. Only `315.0-057.0` met the full criteria
above in this first set of 38 comparisons. A later test at
[`073.0-115.0`](#hydraulic-coefficients-at-0730-1150) found a different
event that explained the annual discrepancies there. The counts and
tables for the initial 38 comparisons retain the original results.
The later [dry soil tests](pft14_physical_review.md) used a different
event selection rule and report their scores separately.

At the seven sites where a one-time correction delayed a discrepancy,
we also tested [one arithmetic rule at every water redistribution](pft14_recurring_water.md).
It resolved all 79 annual discrepancies at the already explained
`315.0-057.0` control, but none of the seven sites passed all four
metrics over the entire period. These trials are scored separately.

The [daily carbon comparisons](pft14_daily_branches.md) follow two
additional changes to arithmetic and test how root water supply,
leaf area and maintenance respiration affect the remaining differences.

### Read and verify the site records

Run `python docs/source_audits/pft14_disposition_check.py` with Python
3.11 or later. The [checker](pft14_disposition_check.py) reads two small
tables without model inputs.

- The [site index](pft14_site_dispositions.csv) gives the first failure,
  changed quantity and half-hour step, annual decisions, control type
  and run-record digests. In each flag string the 50 characters after
  `y` run from 1961 to 2010. A hexadecimal digit adds 1 for AGB, 2 for BGB,
  4 for GPP and 8 for NPP outside tolerance. For example, `c` means
  GPP and NPP. A dash marks an unscored year. A blank trial string
  means no qualifying comparison was included.
- The [series table](pft14_series_scores.csv) gives the signed error
  sum, absolute reference sum and sums of squares. These suffice to
  recompute 240 original and 164 diagnostic series scores. The checker
  also recounts the annual decisions from the flags. Independent
  recalculation of the individual annual errors requires the original
  records, except for the worked example below.

Of the 38 new comparisons, 32 had matching controls (`paired`) and
one continued from a previously verified first year (`prior-control`).
The five root-profile comparisons initially used different program
keys. We repeated the intervention year for both arms with matching
requests and checked the daily values and year-end states against the
respective original runs (`paired-recheck`). The subsequent years use
the archived free continuation of each intervention.

These five sites show why the follow-up matters. At `221.0-073.0`,
all 26 annual discrepancies persisted. At `305.0-079.0` the first
failure moved from 1974 to 1978, with 36 discrepancies removed, 79
retained and 11 new ones. This site is distinct from `305.0-073.0`
in the earlier study.

The other 22 sites include three earlier studies with
platform caveats (`prior-platforms`), a partial test at `085.0-105.0`
covering 2004–2009 and 18 with no qualifying trial score. These 22
sites are excluded from the intervention counts above.

## Why an almost zero root weight mattered at 315.0-057.0

At the 46th half-hour of day 19 in 1991 (source step 526510), the soil
model redistributed water to bring dry nodes up to residual water content.
The two simulations already had slightly different incoming profiles.
Holding the **JAX** inputs fixed isolated an arithmetic choice in the
first transfer to the surface node.

* Rounding the product and subtraction separately gives
  −0.03980510465180283 for the intermediate water content at node 2.
  Rounding their combined result once gives −0.03980510465180282.
  The second evaluation reproduces the observed JAX result on these
  inputs. This identifies a sufficient evaluation order without inferring
  a particular processor instruction.
* For the latter value `q`, the correction `0.045 − q` rounds up by half
  a unit in its last place. Adding the correction to `q` gives one
  representable spacing above the residual value. The difference is
  6.94 × 10⁻¹⁸ m³ m⁻³. After integration, layer 3 lies
  5.55 × 10⁻¹⁷ mm above its wilting point. The separate evaluations
  put it exactly on the threshold.
* Layer 3 consequently receives a root fraction of 6.13 × 10⁻¹⁶ or
  zero. As long as the dynamic update is in effect, the zero-weight
  mask excludes a layer from subsequent normalization. Later wetting can
  amplify a tiny positive fraction. In this case the difference affected
  carbon fluxes even though the two runs agreed on which days had
  positive GPP.

The relevant source is ORCHIDEE `src_sechiba/hydrol.f90`,
`hydrol_soil_smooth_under_mcr` lines 7666–7755 and `hydrol_soil`
lines 6492–6515 and 6585–6601. The calculation below covers the observed
mineral-soil, ice-free PFT14 case. It uses the recorded soil geometry,
capacity thresholds and active layers.

### Paired continuation

Both runs start with the archived 1990 JAX checkpoint. At step 526511 the
test passes the normalized vector obtained by separate rounding on the
same JAX profile. The reference profile and the other state variables
are left untouched. The first large responses in the archived comparison
occur in supply at step 526511, GPP at 526512 and transpiration at 526513.
The thresholds used to order these events are 10⁻⁸ for the dimensionless
supply factor, 10⁻⁸ g C m⁻² per half-hour for GPP and 10⁻⁶ mm per
half-hour for transpiration. They play no role in annual acceptance.

The first control used a one-year request, and the intervention used a
multi-year request. Their program cache keys differed. We repeated the
first year using identical multi-year requests, stopping both after
writing and reading back the 1991 checkpoint. The repeated runs matched
each other's compiled program key and intermediate representation.
Each reproduced its own earlier 8,760 daily values, 28 annual comparisons
and year-end signature over 369 numerical arrays. The unaltered result
also matched the archived JAX endpoint. The 1992–2010 continuation uses
the original uninterrupted intervention run.

| Quantity | Original annual misses | After one change | Original normalized RMSE | After one change |
| --- | ---: | ---: | ---: | ---: |
| AGB | 20 | 0 | 0.01320 | 7.71 × 10⁻⁸ |
| BGB | 20 | 0 | 0.01939 | 5.36 × 10⁻⁸ |
| GPP | 19 | 0 | 0.15601 | 2.80 × 10⁻⁸ |
| NPP | 20 | 0 | 0.30813 | 2.72 × 10⁻⁸ |

All 79 annual discrepancies disappear and the other 121 values remain
within tolerance. All four series pass both normalized tests. The
separate numerical diagnostic count increases from 891 to 1,400 of
1,400. This explains the observed annual discrepancies at this site.
The experiment leaves the source of earlier small differences in the
input profiles open.

## Reproduce the arithmetic and scores

Run this from the repository root with Python 3.11 or later.

```sh
python docs/source_audits/pft14_315_check.py
```

The [checker](pft14_315_check.py) uses only the standard library. It
recomputes the two evaluations from the [event record](pft14_315_event.json),
checks the root vector and the adjacent supply reads, and scores the
[200 annual contrasts](pft14_315_deltas.csv). The residuals are JAX
minus Fortran. The annual limits encode the magnitudes of the references.
The checker validates their sums and sums of squares against the
recorded normalizers. Bias is the signed sum of differences divided by
the sum of absolute references. Normalized RMSE is
`sqrt(sum(error²) / sum(reference²))`.

The event record includes digests and per-year diagnostic counts.
Reproducing the model runs, their signatures or each of the 1,400 field
comparisons separately requires the corresponding input and run archives.
The public check verifies the reported arithmetic and decisions from
the supplied data.

## Hydraulic coefficients at 073.0-115.0

At this site the first annual failures occurred in 1970. The decisive
event was five years earlier. At half-hour 21 of day 193 in 1965
(step 79317), the two simulations entered the soil-water calculation
on opposite sides of a lookup boundary at 0.134 m³ m⁻³. The active
mineral column had no ice or root uptake at that step.

| Input to the soil solve | Water content at node 7 (m³ m⁻³) | Row | Solved node 7 (m³ m⁻³) |
| --- | ---: | ---: | ---: |
| Fortran | 0.13399999645255647 | 10 | 0.13382765016856035 |
| Unchanged JAX | 0.13400000778145060 | 11 | 0.13377020206455106 |
| JAX with the one-node change | 0.13399999645255647 | 10 | 0.13382765031843122 |

The Fortran row is inferred from the recorded moisture, effective
coefficient and matrix entries. JAX recorded the index directly.
The two implementations select the same row when given the same water
profile. On the original JAX input, changing just the coefficient row
changes the solved water content by 5.746 × 10⁻⁵ m³ m⁻³. Changing just
the input moisture while holding the row fixed changes it by
1.113 × 10⁻⁸ m³ m⁻³. These two comparisons are local replays.

The full model test changed only the water at node 7 of tile 4 at
step 79317. Total and liquid water were equal and were updated together.
The column lost 1.063 × 10⁻⁶ mm. The water supply factor changed at
that step, the canopy read the new value at 79318, and GPP and
transpiration first responded at 79322 and 79324. The two simulations
carried their own states through 2010 without further interventions.

The two 46-year runs used the same program key, host, 1964 checkpoint,
forcing and configuration. The eight-day pilot had a different key.
The comparison uses the paired long runs. The unchanged control
reproduced the archived signatures of 369 arrays at all 46 year ends
and all 1,288 annual field comparisons. In 1965 it also matched an
independent capture of 8,760 daily values and 375 sampled half-hours.
Both runs shared the original 1961–1964 results.

| Metric | Annual misses before → after | Normalized RMSE before → after |
| --- | ---: | ---: |
| AGB | 39 → 0 | 0.02391 → 6.19 × 10⁻⁸ |
| BGB | 36 → 0 | 0.01854 → 4.84 × 10⁻⁸ |
| GPP | 33 → 0 | 0.07366 → 3.17 × 10⁻⁸ |
| NPP | 38 → 0 | 0.10561 → 3.90 × 10⁻⁸ |

The other 54 annual values stayed within tolerance. All four series
passed both tests. The separate numerical diagnostics improved from
267 to 1,400 passes out of 1,400. In contrast, the earlier change at
step 75505 left all 146 discrepancies in place. The later experiment
establishes that the lookup threshold amplified a pre-existing
difference enough to explain the observed failures on this trajectory.
The first paired record of 1965 already shows differences in liquid
water and root fractions. Their origin remains open.

Run `python docs/source_audits/pft14_073_check.py` from the repository
root. The [checker](pft14_073_check.py) reads the
[event](pft14_073_event.json) and [annual differences](pft14_073_deltas.csv).
It recomputes the row selection, the right-hand side, the tridiagonal
solution and the bottom-node water correction for each of three input
profiles with each row. It checks the recorded supply handoff and
rescoring of all annual values and series. The coefficient bands and
the model readings are inputs to this check. Verifying the full
executions requires the original archives.

The relevant source is `src_sechiba/hydrol.f90`, `hydrol_soil_coef`
lines 8248–8281, `hydrol_soil_setup` lines 8480–8568, `hydrol_soil`
lines 5953–5991, `hydrol_soil_tridiag` lines 8147–8198 and
`hydrol_soil_smooth_under_mcr` lines 7666–7755.
