# Why can a short photosynthesis event change annual carbon uptake?

A day with very little photosynthesis can still change which carbon
pools pay for maintenance respiration. A different number of illuminated
leaf layers can also change uptake while root water supply agrees. These
effects are measurable in the archived PFT14 runs. Neither explains a
new site over all 50 years under the [whole-site criteria](pft14_whole_site.md).

## What persisted for decades?

We compared the original [C108 calculation](https://github.com/jcwu2024/ORCHIDEE-MAN-JAX/commit/6a006d79808fc4a14f967239fd4938bc7e5ecbfe)
and each trial with the paper's Fortran results. Each trial began in
1961 and inherited its own state. We retained the
[annual and series tolerances](paper_scientific_acceptance_policy.md).
Each annual value is one site, year and variable. Biomass is an annual
mean in Mg dry matter per hectare. GPP and NPP are annual mean daily
fluxes in g C m⁻² d⁻¹. All signed differences are JAX minus Fortran.

| Site | Arithmetic tested | Last year | Restored | Still outside | Newly outside | Complete series passing, original → trial |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 287.0-099.0 | Solar time | 2010 | 82 | 3 | 0 | 0 → 4 |
| 139.0-087.0 | Solar time | 2010 | 62 | 18 | 0 | 0 → 3 |
| 225.0-069.0 | Soil moisture grid | 2006 | 1 | 7 | 4 | Incomplete |
| 243.0-115.0 | Soil moisture grid | 2006 | 123 | 20 | 4 | Incomplete |

For solar geometry, the trial computed the half-hour midpoint as
`(365 × year + t) − 365 × year` in binary64, with `t` in elapsed days.
Rounding changed 11,680 of the 17,520 midpoint values per year.
Both sites passed all 200 annual biomass comparisons combined. The
remaining 21 discrepancies involved carbon fluxes. For the moisture
grid the trial rounded each numerator before dividing by 50 and then
adding residual moisture. Both trajectories stopped at the 2006
checkpoint to preserve progress before the time limit. Completing
2007–2010 could not undo earlier failures. Neither test injected
reference state values. Unchanged runs matched the original annual
comparisons and year-end state signatures through 1962. Later years
use the archived C108 baseline.

### A two-step pulse at 287.0-099.0

In the solar-time trial the first 1990 daily NPP difference exceeding
0.001 g C m⁻² occurred on day 92, when both runs had positive GPP. On
day 93 Fortran recorded two half-hours of positive GPP, totalling
0.260635 g C m⁻². The trial recorded zero for the day. Net maintenance
respiration fell by 3.610548 g C m⁻² and NPP rose by 3.364509 g C m⁻².

The other 364 days contributed **−0.923024** g C m⁻², leaving a net
annual difference of **+2.441485** g C m⁻² in the daily records. Even
the opposite-signed remainder exceeds the annual allowance of about
0.7874 g C m⁻². The annual comparison includes the small rounding
offset between the daily average and the archived annual sample.
End-of-year aboveground biomass differed by +0.03593 Mg dry matter
per hectare in 1990 and +0.06073 in 1991 despite passing both annual
mean tests. The trial lacks matching half-hour records of the upstream
water and canopy inputs at the pulse.

At `139.0-087.0` in 1986 the NPP difference first exceeded the same
daily threshold on day 289. The first disagreement on whether GPP
was positive came eight days later. Holding the other daily inputs
fixed and subtracting the effects of five such disagreements reduces
the annual mean NPP difference from +0.001872 to +0.000476 g C m⁻² d⁻¹.
The latter is within the 0.000863 allowance. The freely evolving
trial still exceeds it.

## What changes at the first detectable daily discrepancy?

The [daily table](pft14_daily_branches.csv) covers 57 selected site-years
at 37 unresolved sites. Both the daily outputs and year-end array
signatures matched the uninstrumented C108 comparison. JAX half-hour
records cover days 2–365. For each year we selected the first absolute
daily NPP difference above 0.001 g C m⁻². This diagnostic threshold
does not enter the acceptance tests.

| Timing of the first such day | Site-years |
| --- | ---: |
| First day on which the two runs disagree on whether daily GPP is positive | 10 |
| Before that first disagreement | 23 |
| Daily GPP stays on the same side of zero all year | 11 |
| No daily NPP difference above the diagnostic threshold | 13 |

On the 34 earlier or same-side days both GPP values were positive.
GPP was the largest term in the daily NPP difference on 33 days.
For 27 of the 34 even the individual half-hours agreed on whether
GPP was positive. Checking only when photosynthesis switches on or
off would miss these differences in magnitude.

### Why the maintenance response matters

With positive daily GPP the model can draw carbon from several
tissues to meet maintenance demand. With nonpositive GPP it charges
the reserve. Correcting negative pools then reduces reported net
maintenance respiration. We replayed the recorded Fortran carbon
inputs with only GPP changed to the corresponding JAX value.

A separate CPU x64 test of the C108 PFT14 kernel reproduced NPP
and both respiration fluxes for 6,510 recorded Fortran input sets.
With a JAX daily GPP value substituted, all 17,386 evaluations of
these three fluxes matched an independent calculation using the
Fortran formulas. Some individual carbon pools differed in their
last digits. The test covers the daily carbon calculation once its
inputs are known. It leaves open how the GPP differences first arose.

Across 358 days with different daily GPP branches, all 970 half-hours
with different GPP signs also crossed the water supply threshold
of 10⁻⁸. The sum of absolute daily NPP differences fell from 171.346
to 0.499 g C m⁻² after subtracting the fixed-input response. Subtracting
the signed contributions from annual means still left 27 of 36 NPP
discrepancies outside tolerance and moved one previously passing value
outside it. This calculation holds the rest of each day and all other
days fixed. Feedback can change both the amount and the sign.

At seven sites where a [one-time change delayed the first discrepancy](pft14_recurring_water.md),
we compared that trajectory (I) with repeated water redistribution
arithmetic (R) in the year the discrepancy returned. Both differed
from Fortran on the daily GPP branch on 32 common days. On 16 of them
I and R agreed on NPP within 0.001 g C m⁻² while each differed from
Fortran by more than that amount.

## Can leaf area explain a difference when water supply agrees?

For PFT14 the observed end-of-day leaf area index (LAI) equals leaf
carbon times 0.0153. A canopy layer contributes its full width once
LAI reaches its lower boundary. Layer `j + 1` starts at
`12 × (exp(0.15 × j) − 1) / (exp(3) − 1)` for `j = 0,…,19`.
The Fortran records contain the actual LAI read at each step. We
projected the preceding JAX day-end LAI into the next day's canopy
calculation. The JAX layer count is inferred.

We replayed the C3 calculation at the observed Fortran inputs,
changing the root water supply factor, LAI or both. We compared the
resulting change with the measured JAX–Fortran GPP difference by
summing absolute residuals over 48 half-hours per day. On the 34
[first days](pft14_canopy_pairs.csv), supply alone left at most 10%
of the original discrepancy on 26 days. Selecting the largest absolute
daily NPP discrepancy in each of those years gave 32 other dates.
Supply alone met this screen on 27 of 32, and supply plus LAI on 31.
At `081.0-113.0` in 1972, day 209, the residual persisted even after
adding shortwave radiation and projected photosynthetic capacity.

A separate selection required exactly equal water supply factors for
all 48 steps and at least one jointly positive GPP step. We paired
each day with different projected layer counts with the nearest unused
day in the same site-year with equal counts, in date order, breaking
ties toward earlier dates. We selected dates without filtering on the
size of the discrepancy. The two selections overlap.

| [Equal-supply days](pft14_equal_supply.csv) | Days | Sum of absolute step differences | Remaining after LAI substitution |
| --- | ---: | ---: | ---: |
| Different layer counts, 14 sites | 94 | 48.9438 | 1.3663 |
| Same layer count, matched days | 94 | 0.8507 | 0.8507 |

The table uses g C m⁻² summed across the selected dates. The LAI
response had the observed direction on all 94 crossing days and left
at most 10% of the discrepancy on 88. One site, `183.0-097.0`, supplied
48 days. Excluding that site and the four sites with a layer change at
the separately selected NPP peaks left 39 of 40 days meeting the screen.
Propagating only the estimated GPP response through the fixed daily
carbon inputs reduced the sum of absolute NPP residuals from 32.740
to 2.550 g C m⁻². Nine of the 14 annual NPP differences still exceeded
tolerance after this subtraction. Water supply can differ earlier in
the year and affect leaf carbon. This test isolates a downstream
amplifier and leaves the origin of the leaf difference open.

## Reproduce the checks

Run `python docs/source_audits/pft14_daily_check.py` with Python 3.11+
and the standard library. The [checker](pft14_daily_check.py) verifies
file digests, scores the [paired annual errors](pft14_clock_grid.csv),
recomputes the layer counts and residual summaries, and evaluates
[three carbon budgets and a root-pool correction](pft14_daily_branches.json).
It uses recorded component responses for the wider panels. Repeating
the simulation or measuring the C3 responses requires the original
drivers, states and process records.

- In the daily table, day 0 means no event. `MR` and `GR` are the
  contributions of maintenance and growth respiration **after**
  reversing their signs. `humid` denotes the root water supply factor
  (`humrel`). The column and old-root substitutions use the archived
  moisture profiles and root fractions. The JAX dry indicator is
  reconstructed. `all_four` adds shortwave radiation and projected
  photosynthetic capacity to supply and LAI.
- The canopy replay uses the archived single-precision salinity and
  inundation controls and reconstructed saturation humidity. All
  9,024 steps in the equal-supply comparison reproduced the native
  GPP sign and met the screening allowance for control rounding plus
  10⁻¹⁰ g C m⁻² per step. This is a check on the sampled operands.
- In `fortran_source/ORCHIDEE`, see `src_sechiba/diffuco.f90`,
  `diffuco_trans_co2` lines 2214–2234, 2503–2558 and 2820–2841,
  `src_stomate/stomate_npp.f90`, `npp_calc` lines 294–386 and
  448–530, and `src_sechiba/hydrol.f90`, `hydrol_var_init` lines
  4183–4188. C108 uses `sechiba/diffuco.py` lines 2424–2452 and
  2809–2975, `sechiba/slowproc.py` lines 1287–1308 and
  `stomate/integration.py` lines 5240–5243 in `jax_orchidee`.
