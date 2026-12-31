# Can a difference in dry soil water explain later carbon fluxes?

At `083.0-117.0`, replacing one dry soil profile with the measured
Fortran profile in 2008 resolved seven discrepancies through 2010.
The same test at `317.0-077.0` left all three original discrepancies
and introduced a fourth. Both trials passed all four 50-year series
tests. Annual tests distinguished the two outcomes.

This adds **one** [whole-site explanation](pft14_whole_site.md) to the
historical comparison at [C108](https://github.com/jcwu2024/ORCHIDEE-MAN-JAX/commit/6a006d79808fc4a14f967239fd4938bc7e5ecbfe).
Of 669 sites, 598 passed directly, six have an explanation and 65
remain unresolved. A controlled run cannot change a direct result.
At `083.0-117.0` the evidence identifies the amplification of an existing
moisture difference. Its initial cause is unknown.

## How the two tests were selected

We paired 22 sites under investigation with their corresponding
Fortran runs and included two previously explained controls. For each
site we checked the unaltered JAX run against the instrumented run
over one year. All 24 daily fields, 52 seven-day blocks and 369
year-end state arrays matched at every site. Half-hour comparisons
cover days 2–365. Day 1 follows the separate annual initialization path.

The [screen](pft14_supply_sites.csv) uses the first half-hour when GPP
was positive in both runs and the absolute differences in both GPP and
the water supply factor exceeded 10⁻⁸. GPP here is in gC m⁻² per
half-hour. Write D for JAX minus Fortran column water in mm.
This had to occur by the first step with `|D_out − D_in|` > 10⁻⁵ mm.
These thresholds select windows only. We kept the latest earlier seven-day boundary
where both profiles were dry, uniform and unfrozen, total water equaled
liquid water, the incoming root fractions and uptake weights matched
and the supply factor was zero. The absolute difference in water had
to be positive and at most 10⁻⁵ mm. Previously tested cuts were excluded.

We developed the rule after inspecting four sites. Two qualified.
Applying the fixed rule to 18 additional cases found one more eligible
profile. Neither previously explained control qualified. The tests
below concern the first two sites. This selection cannot estimate how
often dry soil explains a discrepancy across the full sample.

## One change followed by free evolution

Both arms started with the site's original C108 year-end state and
used the same forcing, effective parameters, source clock and seven-day
blocks. At the specified step, one arm wrote back the original values.
In the other we replaced total and liquid water at the 11 nodes of
soil tile 4 with the same uniform value observed in Fortran. Both
continued with their own states to the end of 2010. The pre-event
years are common to each pair. No later reference states were supplied.

The write-back controls matched the previously recorded 86 fields at
all 17,472 half-hours, all daily values in the event year and the typed
states at every subsequent year-end through 2010. Before the cut the
two arms matched for 155 and 253 days respectively. They ran on
separate CPU cores. These comparisons establish numerical agreement
at the recorded interfaces. They do not compare machine instructions.

| Measurement | 083.0-117.0 | 317.0-077.0 |
| --- | ---: | ---: |
| Year, day, source step | 2008, 156, 830881 | 2006, 254, 800545 |
| Fortran minus C108 column water at the cut (mm) | −6.7434 × 10⁻⁹ | −1.2351 × 10⁻¹² |
| Half-hours on different sides of the supply threshold, original → trial | 107 → 0 | 63 → 66 |
| Half-hours with positive GPP on only one side | 39 → 0 | 25 → 27 |
| Sum of absolute daily NPP differences in the event year (gC m⁻²) | 3.13095 → 0.0000178 | 3.15937 → 3.25201 |
| Annual discrepancies resolved / persistent / new | 7 / 0 / 0 | 0 / 3 / 1 |
| Annual values within tolerance | 193 → 200 of 200 | 197 → 196 of 200 |
| Series passing both tests | 3 → 4 of 4 | 4 → 4 of 4 |
| Separate diagnostics within limit | 1,324 → 1,400 of 1,400 | 1,276 → 1,276 of 1,400 |

### Water supply after rewetting at 083.0-117.0

The incoming water profiles already differed before the cut. At
step 830894 the redistribution of water concentrated the difference in
the top node. This node contributes to the integrated water content of
the second layer, which contained all active roots. The measured supply
difference was read one step later. Gross photosynthesis differed even
while both runs were photosynthesizing. Root extraction at step 831674
reversed the sign of the column difference.

At step 831690, water in layer 2 was 2.66 × 10⁻⁷ mm above the wilting
threshold in C108 and 9.49 × 10⁻⁷ mm below it in Fortran. Substituting
the measured water and dry flag in either direction reproduced the
other supply decision. The next step read a water supply factor of
2.635 × 10⁻⁵ in C108 and zero in Fortran. C108 took up 0.04244 mm of
water. The trial and Fortran took up none. The active root layer was
the same in all three runs.

The seven annual discrepancies affected GPP and NPP in 2008–2010 and
mean aboveground biomass in 2010. The distinction between annual
means and growth matters here. From year-end 2007 to year-end 2010,
belowground biomass increased by 0.01633 Mg dry matter ha⁻¹ in Fortran,
0.00251 in C108 and 0.01633 in the trial. The corresponding aboveground
changes were 0.58910, 0.55730 and 0.58910. These compare two models.
No field observations enter the test.

### Re-entry of a difference at 317.0-077.0

The replacement matched soil water at step 800545. Surface water
input already differed by 1.84 × 10⁻¹⁴ mm at this step. The recorded
cover fractions and independently reconstructed rain reproduce this
difference under the observed conditions. The snow and storage records
support the assumptions of no melt and no canopy overflow. Melt flux
and storage before clipping were unavailable. This calculation alone
cannot explain the full annual discrepancy.

The 2006–2008 NPP discrepancies persisted. In 2009 the annual NPP
error changed from +0.000196 to −0.002207 gC m⁻² day⁻¹, outside a
limit of 0.001358. The 50-year normalized RMSE for NPP declined from
0.000690 to 0.000594 while the absolute normalized bias increased from
0.000162 to 0.000188. Both series statistics remained within the
original limits. Fortran year-end stocks were
unavailable for 2007 and 2008. We left those entries empty.

### An independent short check at 181.0-097.0

The rule selected one site among the 18 additional cases. We tested
days 1–57 of 1983, before the first annual discrepancy in 1984.
The control reproduced all 24 daily fields and all 86 measurements
at each of the 2,688 recorded half-hours. Both runs reproduced the
same first 36 days. At step 387169 we changed the incoming column
once by −5.18 × 10⁻¹⁰ mm. All five differences in water availability
and in the presence of photosynthesis on day 52 disappeared.

The [daily carbon budget](pft14_supply_short.csv) shows why this
result is insufficient for attribution. The NPP error on day 51
changed from −0.00762 to −0.00292 gC m⁻² and on day 52 from +0.01303
to +0.00843. Over 57 days the sum of absolute daily errors fell from
0.02147 to 0.01163 gC m⁻², but the signed total rose from +0.00475 to
+0.00529 as the daily errors cancelled less. The test ends on day 57.
It provides no score for a complete year.

## Where the arithmetic test stops

At all 22 sites under investigation the incoming profiles already
differed at the start of day 2. At 21, the first inferred difference
in hydraulic table rows came after the first large change in column
water difference. At the other site we found no row split. Row indices
were reconstructed from measured water and frozen fractions.

Applying the [separate-rounding rule](pft14_recurring_water.md)
to the actual incoming JAX profiles changed one or more node values
at 16,227 of 384,384 half-hours. The 12 changes across the wilting
threshold all occurred in layers without previous root support.
None changed the supply decision at that step. Earlier accumulation
remains possible. At step 445953 in a dry column, rounding the final
debit separately from the subtraction reproduced the measured profile.
A fused final subtraction did not. This limits the scope of an
arithmetic reconstruction based on other profiles.

At 20 of the 22 sites, the supply decision differed between runs.
Of the 19 with an earlier step where `|D_out| − |D_in|` > 10⁻⁵ mm,
root extraction dominated the most recent such step at
11, evaporation at six and neither at two. Dominance requires at least
80% of the sum of the absolute contributions. At [six sign reversals](pft14_supply_path.csv)
dominated by root uptake, both runs still supplied water. Exchanging
the supply factor alone in a local replay in both directions reproduced
the GPP difference to within 1% at five. At `225.0-065.0`, adding surface
specific humidity met that criterion. These are local substitutions.
They cannot establish whole-site causation.

### Why can wetter root layers supply less water?

At `251.0-111.0` in 1992 and `237.0-117.0` in 1981, we checked the
separate first-day calculation. The unaltered and instrumented runs
gave identical daily outputs and day-end states. Both implementations
rebuilt the root distribution at the year boundary. The water profiles
already differed at entry.

For the observed tree and mineral-soil settings, each eligible layer
has a moisture factor `q` between zero and one. With a positive sum
and no dry override, the new root fraction is `q / sum(q)`, so total
supply is `h = sum(q²) / sum(q)`. If only one layer changes from
`x` to `y`, the sign of the change in supply is the sign of
`(y − x)(x + y − h_old)`. A small rise in a relatively dry layer
can draw root weight away from wetter layers and lower the total.

At step 350401 at `237.0-117.0`, only layer 7 differed in effective
moisture. Its factor was 0.16829 in Fortran and 0.16931 in C108.
At that same step, total supply was 0.97292 in Fortran and 0.97279 in
C108. The next half-hour received the corresponding values. In a
within-Fortran comparison at
steps 350412 and 350413, both the sum of the factors and total supply
rose. The [measurements](pft14_supply_profiles.json) include both
directions. The checker evaluates the formula using exact rational
arithmetic on the recorded inputs. It excludes layer 1 and layers
without previous root support. In these examples the original and
adjusted water thresholds coincide, so `q` is the layer water above
wilting divided by `0.8 × (capacity − wilt)`, clipped to [0, 1].

We then checked days 2–365 at the other 22 sites, including both
previously explained controls. We required the same
eligible layers and the same positive moisture support in both runs,
at least two active layers, no dry override, and all factors on one
side at least as high as on the other, with at least one strictly
higher. Twenty sites had comparable steps. At 11 sites the run with
higher factors supplied less water by more than 10⁻⁸ at some point
(9,733 of 44,695 comparable steps). All these writes preceded the
first observed supply switch or occurred in years without a switch
in this window. The corresponding next steps contained just **0.030%**
of the summed absolute GPP differences over all next steps at the
22 sites. Neither model switched photosynthesis on or off relative to
the other at these next steps. This measures coincidence at a one-step
lag. It leaves longer feedbacks unresolved.

## Would counting photosynthesis switches have caught the discrepancies?

In 20 of the 24 paired years, **more than half of the absolute GPP
difference occurred while both models were photosynthesizing**.
We summed absolute differences at each of 419,328 matched half-hours
across days 2–365. The [GPP budgets](pft14_supply_gpp.csv) include
both previously explained controls. Each site contributes one year.

We then summed only the differences at switches (C108 minus Fortran).
We compared the absolute value of that sum with the original annual
GPP tolerance multiplied by 365 and used its sign to test direction.
Of the 24 annual GPP values, 13 exceeded the limit. The counts below
classify those 13. Adding back the first day and the difference between
the annual archive and the sum of the daily records gave the same counts.

| Definition of a switch | Half-hours across 24 years | Missed annual discrepancies | Exceeded limit in the wrong direction | Exceeded limit in the observed direction |
| --- | ---: | ---: | ---: | ---: |
| Zero versus nonzero | 1,691 | 9 | 2 | 2 |
| Positive versus nonpositive | 1,715 | 10 | 1 | 2 |

All 1,691 zero/nonzero switches occurred on opposite sides of the
water supply threshold (10⁻⁸). The additional 24 switches involved
opposite GPP signs with both water supply factors on the same side.
We retained negative values. This is a decomposition of recorded fluxes.
Changing the flux in a simulation could also change subsequent states.

We split the remaining measurements into positive values at different
canopy layer counts (`cross`), positive values at the same layer count
with both supply factors exactly one (`wet`) or otherwise (`mod`), and
all other cases (`else`). Layer counts were inferred from the measured
leaf area index (LAI) using the source thresholds. Each group reports
its count, signed sum and sum of absolute differences in gC m⁻².
The `pos` columns are an alternative switch definition, outside this
five-way partition.

For selected groups we exchanged one input or a specified set of
inputs in both directions with the other inputs fixed. We counted a match only if
the observed absolute difference exceeded 10⁻⁶ gC m⁻² per half-hour,
the two reconstructions reproduced the observed difference within
1%, and both exchanges reproduced the reconstructed difference within
1%. Blank exchange fields in the GPP table mark cases outside the
original sample for that exchange.

* In six years with a large `mod` contribution, exchanging the supply
  factor alone matched 3,045 of 21,489 steps. These accounted for
  83.55% of the group's absolute difference, falling to 63.30% without
  the largest contributor, `305.0-079.0`. The `water_joint_hits` column
  also exchanges surface specific humidity and carboxylation capacity.
* In seven years where `cross` contributed the largest absolute sum,
  exchanging LAI alone matched 1,069 of 3,041 steps, covering 33.78%
  of that group's absolute difference. At 308 steps both exchanges
  predicted a change in the opposite direction.

### How well did these explanations transfer?

We applied the same exchange tests to the [remaining site-years](pft14_supply_transfer.csv)
in this set of 24. The groups for the two tests overlap. The table
also includes all cases with full water supply.

* **Canopy depth.** In the remaining 17 site-years, only five had any
  positive GPP at different layer counts. Exchanging LAI matched 45 of
  662 such steps, covering 5.26% of the absolute difference. Both
  directions gave the opposite sign at 58 steps. The `extra` columns
  distinguish these 17 cases from the initial seven.
* **Partial water supply.** For `mod` steps after the first zero versus
  nonzero GPP difference, exchanging supply (H), surface specific
  humidity (Q) and carboxylation capacity (V) together matched all
  6,399 differences above the cutoff in the initial six site-years.
  The same test missed 1,913 of 13,749 in the remaining 18, including
  1,894 at `083.0-105.0` in 1991. Three years had no such switch and
  have blank `post` columns.
* **Full water supply.** In the `wet` group, exchanging Q and V together
  matched 29,796 of 33,000 differences above the cutoff, accounting for
  99.14% of their absolute sum. This reproduces the immediate response.
  Earlier differences in soil water can still affect both inputs.

Adding the inundation multiplier (I) to the joint exchanges matched all
of these above-cutoff steps at the stored precision. The Fortran
multipliers are stored as binary32. To assess their **direct** effect
on annual GPP, we held day 1 and all subsequent feedback fixed. We
rescaled days 2–365 of JAX GPP (`j2`) by the two ratios of Fortran to
JAX multipliers for salinity (`s`) and inundation (`i`). Assuming each
archived Fortran value was rounded to the nearest binary32 number, we
checked both endpoints of each rounding interval. The largest change
across all 24 cases was 1.484% of the annual tolerance, rounded up.
No GPP decision changed. This bound applies to that scaling calculation
only. Individual half-hour matches can depend on rounding.

These comparisons identify useful inputs for a replay. They do not
measure each input's causal share of annual or long-term errors.
See ORCHIDEE `src_sechiba/diffuco.f90`, `diffuco_trans_co2` lines
2214–2246, 2346–2366, 2524–2558, 2820–2841 and 2897.

## How often did an improvement introduce a discrepancy elsewhere?

We compared [56 complete sets of annual decisions](pft14_supply_trials.csv)
at 42 sites with the [original decisions](pft14_site_dispositions.csv).
The original table is a 60-site snapshot from an earlier review.
Its `open` status for `083.0-117.0` predates the dry profile test.

Fourteen trials brought all four measurements within tolerance in the
first year that originally failed. **Thirteen of those 14 failed
again**, after 1–32 years (median 7). Nine first failed again on NPP
alone and four on both GPP and NPP. Ten of the 13 also put 54 previously
passing values outside their limits. Across the other 42 trials,
37 first failed in the original year and five failed earlier. Checking
each year as it finishes can rule out an explanation early. A
successful test still needs the whole record.

The three trials at `083.0-117.0` include the successful test above.
For the other 41 sites in this comparison, 27 of 53 trials had fewer annual errors
outside the limits, nine had the same count and 17 had more.
**33 trials at 28 sites resolved at least one original discrepancy
and created at least one new one.** Five trials at three sites passed
all four series tests but still failed individual years. For example,
changing the solar time calculation in 1982 at `287.0-099.0` resolved
83 of 85 discrepancies. GPP and NPP in 1991 remained outside the limits.

These counts describe available experiments. Several use the same
site or share a verified prefix. The other 24 unresolved sites lack
a comparable complete trial in this collection. Results from different
trials are never combined to score a site.

The `family` column distinguishes one change to the water or root
state (`I`), a dry profile at the start of day 2 (`D`) or at a
later block boundary (`A03`), repeated changes to arithmetic in water
redistribution (`R`) or the soil solver (`K`), and the solar clock
for one year (`Y`) or all years (`T`). Each mask has a leading `y`
and one hexadecimal digit per year from 1961 to 2010. Bits with
values 1, 2, 4 and 8 mark failures of AGB, BGB, GPP and NPP.

### When can a trial stop early?

If the question is whether one fixed intervention explains **all**
discrepancies at a site, a single verified annual failure rules it out.
We tested this stopping rule retrospectively. Count each trial from
the first year the intervention was applied. Check all four metrics
each year, including years before the original failure. Stop at the
first failed year or continue to 2010 and check all four series.

Across the 56 trials this required 377 of 1,898 simulated years after
excluding shared prefixes. In 26 trials the intervention year itself
failed. These are counts of simulated years. Actual runtime also
depends on compilation, storage and scheduling. The omitted years
contained 3,868 annual failures, including 669 newly failing values
across trials. To measure long-term consequences we need those years.

## Verify the comparison

Run the [checker](pft14_supply_check.py) from the repository root with
Python 3.11 or later.

```sh
python docs/source_audits/pft14_supply_check.py
```

The checker scores the [annual values](pft14_supply_pair.csv) and
all series with the [original criteria](paper_scientific_acceptance_policy.md).
It checks the archived baseline decisions, computes growth using
observed endpoints and replays the [selected operations](pft14_supply_events.json).
It also checks the daily carbon budgets, closes the 24 annual
GPP budgets from the grouped sums, recomputes the transfer summaries
and direct scaling bound, and recounts which
annual decisions changed in all 56 trials. The short table records
counts of half-hours with different water availability (`H`) and
positive GPP in just one simulation (`G`). Day 1 has no such counts.
Series counts outside the two complete paired tests are archived summaries.
The screen, daily residuals, control matches, state signatures and
diagnostic counts summarize measurements. Checking every half-hour,
recomputing state signatures or running the simulations requires the
original inputs and archives.

The [daily differences](pft14_supply_response.csv) for the two complete
pairs cover their event years. Each flux column gives the named arm
minus the same daily Fortran record in gC m⁻² day⁻¹. Subtract both
respiration differences from the GPP difference to obtain the NPP
difference. The hexadecimal `H` and `G` fields mark half-hours when
the two sides disagreed on supply above 10⁻⁸ or GPP above zero,
respectively. The lowest bit marks the first half-hour. Day 1 is
blank for these fields. A `day_switch` of 1 means that daily total
GPP was positive in exactly one of the two runs.
The [control records](pft14_supply_controls.json) contain historical
year-end state signatures from the event year onward and 50 annual
diagnostic masks per arm in order from 1961 through 2010. Each set
bit marks an absolute error above
`2e-6 + 1e-7 × abs(F)`. The lowest bit corresponds to the first of
the 28 listed fields. These separate diagnostics do not change the
annual criteria.

The process references are ORCHIDEE `src_sechiba/hydrol.f90`,
`hydrol_soil` lines 6492–6534, 6585–6601 and 6638–6714,
`hydrol_soil_smooth_under_mcr` lines 7666–7755 and
`hydrol_canop` lines 5048–5112. For rain timing see
`dim2_driver.f90` lines 650–674 and 1073. The corresponding C108
[water routines](https://github.com/jcwu2024/ORCHIDEE-MAN-JAX/blob/6a006d79808fc4a14f967239fd4938bc7e5ecbfe/jax_orchidee/sechiba/hydrol.py)
are at lines 7287–7317, 7467–7628, 8787–8840 and 13223–13337.
