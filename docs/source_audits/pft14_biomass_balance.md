# Long-term biomass and heartwood balance

The [forward comparison](../validation.md#forward-comparison) covers 669
PFT14 sites over 1961–2010 at JAX revision `6a006d79`. Biomass is a stock.
Even a small difference in the carbon entering long-lived pools can persist
after the fluxes converge. This check asks whether the recorded stocks are
consistent with the prescribed conversion and mortality rates.

## Where the differences occur

For each site and year, subtract the archived Fortran annual mean from the
JAX annual mean. Square the differences and sum over years for each site.
The six largest sums come from the same sites for aboveground biomass
(AGB) and belowground biomass (BGB). Their shares of the 669-site sums are
75.6% and 67.6%, respectively. This is a comparison across the benchmark
sites, with no weighting by mangrove area.

| Site | Peak AGB year | AGB difference | Peak BGB year | BGB difference |
| --- | ---: | ---: | ---: | ---: |
| `077.0-107.0` | 2007 | −6.311 | 2010 | −1.563 |
| `083.0-105.0` | 2003 | −8.932 | 2004 | −2.991 |
| `089.0-111.0` | 1999 | −6.645 | 1999 | −2.466 |
| `193.0-081.0` | 1999 | +5.448 | 2006 | +1.864 |
| `263.0-107.0` | 2002 | +5.578 | 2002 | +2.088 |
| `273.0-101.0` | 2010 | −17.491 | 2010 | −3.555 |

Peaks use the largest absolute annual difference per quantity. Entries
retain the sign in Mg dry matter ha⁻¹. At each peak, the heartwood
contribution exceeded both the sapwood contribution and the leaf (AGB)
or root (BGB) contribution in absolute value. For this decomposition, sum
the annual component differences within each group in double precision,
then multiply by 0.02 to convert g C m⁻² of PFT area to dry biomass.

## An independent stock calculation

Use the annual means of four sapwood and heartwood pairs in g C m⁻² of
PFT area. For AGB, add the first three pairs and `LEAF_M`. For BGB, add
the last pair and `ROOT_M`. The comparison of annual means is separate
from the year-end check against the restart state.

| Pair | Sapwood | Heartwood | Initial heartwood |
| --- | --- | --- | ---: |
| Aboveground wood | `SAP_M_AB` | `HEART_M_AB` | 98.37148885662347 |
| Stilt roots | `AGR_SAP_ST_M` | `AGR_HRT_ST_M` | 0 |
| Pneumatophores | `AGR_SAP_PN_M` | `AGR_HRT_PN_M` | 0 |
| Belowground wood | `SAP_M_BE` | `HEART_M_BE` | 98.37148885662347 |

These initial values follow from the sapling mass and crown area in the
prescribed-tree cold start. The calculation assumes a natural tree with
constant mortality, no dynamic vegetation, no herbivory or fire, and 365
daily updates per year. Check these settings and the site-specific
`RESIDENCE_TIME__00014` before applying the calculation to other runs.

Let `m = 1 / (365 × RESIDENCE_TIME)` and `T = TAU_SAP = 730` days. On day
`t`, the tree loses a fraction `m` of its heartwood. A fraction `1/T` of
the sapwood present before conversion moves to heartwood. The recorded
end-of-day sapwood `S[t]` is the **remaining** fraction, so the transfer
is `S[t] / (T − 1)`. With `H[t]` the end-of-day heartwood, this gives

```text
H[t] = (1 − m) × H[t−1] + S[t] / (T − 1)
```

Sum over the year. The previous-day stocks in the mortality term include
the opening stock and exclude the closing stock. Accounting for this
shift gives the following recurrence for each pair, using that simulation's
own annual means.

```python
def closing_heartwood(opening, mean_sapwood, mean_heartwood, residence_years):
    m = 1.0 / (365.0 * residence_years)
    net = mean_sapwood / 729.0 - m * mean_heartwood
    return opening + 365.0 * net / (1.0 - m)
```

Start from the prescribed values in the table and carry each computed
closing value into the next year. Compare it with the recorded end state
where available. Never reset the calculated series to that end state.
For the table below, we accumulated the annual changes in double
precision and added the initial stock once. Updating the stock directly
with the function above gave a maximum JAX residual of 2.11 × 10⁻¹⁰.

| Source | End years checked | Comparisons | Largest absolute residual (g C m⁻²) |
| --- | --- | ---: | ---: |
| JAX annual means and checkpoints | 1961–2010 | 133,800 | 2.15 × 10⁻¹⁰ |
| Fortran annual means and restart files | 2009 and 2010 | 5,352 | 1.56 × 10⁻⁴ |

The archived Fortran means are single precision. For each year, use half
the spacing of adjacent single-precision numbers at each stored mean as
its rounding allowance, `uS` or `uH`. Accumulate
`365 × (uS / 729 + m × uH) / (1 − m)` through each checked year, and allow
an additional 10⁻⁹ g C m⁻² for arithmetic. Every original endpoint falls
within its own bound. As a sensitivity check, omitting the annual
`1 / (1 − m)` factor produced a maximum JAX residual of 2.47 g C m⁻².

The test constrains missing transfers, unintended resets and changes to
the effective mortality rate. It cannot establish that photosynthesis,
respiration or allocation supplied the correct input to each pool. The
original annual acceptance criteria and site classifications still apply.

## Whole-plant carbon across years

For a second check, include all twelve live pools in the Fortran
restart, including fruit and carbohydrate reserves. Under the prescribed
evergreen configuration, the cold start contains 366.40865460923266 g C
m⁻² of PFT area. In addition to the heartwood above, the initial stocks
are 50.92442002811588 in leaves, 49.185744428311736 in each of the two
ordinary sapwood pools, 0.1 times leaf carbon in roots and 0.3 times leaf
carbon in fruit. The remaining pools start empty.

For each year, use the PFT14 means in g C m⁻² d⁻¹ from the original
annual history. Accumulate in double precision, with no reset at year
boundaries.

```text
change = 365 × (NPP − TOTAL_BM_LITTER
                − LEAF_TURN − SAP_AB_TURN − ROOT_TURN − FRUIT_TURN)
closing = opening + change
```

This calculation assumes fixed land cover, no age-class redistribution
and no additional removals. Conversion between sapwood and heartwood is
internal. For each of the six stored fluxes, multiply half the spacing
at the absolute single-precision mean by 365. Sum these allowances over
the fields and all years through the comparison date.

All **1,338** available original year-end totals (669 sites in 2009 and
2010) were within their individual rounding allowances. The largest
absolute residual was 0.000857 g C m⁻². Omitting `TOTAL_BM_LITTER`
failed the 2010 comparison at every site.

To check earlier years, we ran the Fortran model from the 1961 cold
start at `263.0-107.0` through 1965 and at `083.0-105.0` through 1976.
Both runs reproduced all four archived annual indicators at the
precision of the files. The 21 new year-end totals were within their
rounding allowances, with a maximum absolute residual of
4.59 × 10⁻⁵ g C m⁻². Other early stock reconstructions remain
conditional on the same balance.

For the archived JAX checkpoints, subtracting the change in total stock
from NPP gives an implied loss. This calculation cannot independently
verify the mortality and turnover terms.

### When did the stock difference grow?

For each of the 69 sites unresolved at the time of this analysis,
select the first year in which any of the four annual values
exceeded its original tolerance. The selection uses annual means,
even though the decomposition below uses
year-end stocks. Write Δ for JAX minus Fortran and use g C m⁻² of PFT
area throughout.

```text
Δclosing = Δopening + Δannual_change
Δannual_change = 365 × Δmean_NPP − Δannual_loss
```

Use the previous year's closing stock for the opening stock, or the
common initial stock for 1961. Compare the absolute values of the two
terms in each sum. For the opening stock, accumulate the Fortran
rounding allowances above through the previous year and add 5 × 10⁻⁷
per year for arithmetic. For the annual NPP and loss terms, use just the
current year's field allowances and add 5 × 10⁻⁷ to each term. For the
annual change, add the two allowances. Count a larger term only when its
minimum absolute magnitude exceeds the maximum of the other.

At 32 sites, the opening stock difference exceeded its allowance. At
**all 69 sites**, the difference in the year's change was larger in
magnitude than the opening stock difference. The corresponding median
magnitudes were 0.6294 and 0.000060 g C m⁻². The NPP difference was
larger than the implied loss difference at 68 sites. The exception,
`233.0-115.0`, first exceeded the GPP tolerance in 1963.

This comparison measures the change in the year of first exceedance.
Selection on the four outputs favors years with divergent production.
Similar opening totals can also conceal differences in
individual carbon pools, soil moisture, root distribution or temperature.
The calculation cannot establish the origin of those differences.

### Testing a root distribution change at 277.0-105.0

Compare the 1995 trajectories of two simulations initialized in 1961
with the site's calibrated PFT14 parameters and CRUNCEP forcing. Use
the prescribed annual CO₂ series (359.52 ppm in 1995) and 48 steps per
day. The Fortran reconstruction reproduced all four archived annual
means through 1995. Its restart files give the 1994 and 1995 closing
stocks independently of the flux calculation. The JAX comparison used
the full CPU model at `44701c19`, double precision and seven-day blocks.

At each step, compare the incoming and outgoing root fractions and the
water stress factor read by photosynthesis at the next step. For days
2–85, we also recorded layer water and wilting thresholds inside the
compiled JAX blocks. At step 597667 (day 42), water in layer 8 was exactly
at the wilting point in Fortran and 9.85 × 10⁻¹¹ mm above it in JAX.
The tree root update excludes layers with zero previous root fraction.
When no eligible layer has available water, it retains the previous
distribution. At step 599709 (day 84), both trajectories had water above
the wilting point in layer 8 and none above it in layers 9–11. Only JAX
retained roots in layer 8.
Replaying the root update on identical inputs reproduced the same sets
of active layers in both implementations.

Start two JAX runs from the same state at the end of day 1. In one,
replace the incoming PFT14 root fractions at step 597668 once with the
vector read by Fortran. Allow all subsequent steps to evolve freely.
The unchanged control reproduced all 24 daily fields and 52 block
boundary states of the original JAX run. The substitution eliminated
all 26 disagreements about whether daily GPP was positive and brought
all four annual means within their original tolerances.

| Stock in Mg dry matter ha⁻¹ | Fortran reconstruction | JAX control | JAX with one substitution |
| --- | ---: | ---: | ---: |
| Closing AGB | 41.239523 | 39.075185 | 41.239522 |
| AGB change since 1994 year end | 3.434713 | 1.270376 | 3.434713 |
| Closing BGB | 26.342592 | 25.300190 | 26.342592 |
| BGB change since 1994 year end | 1.332543 | 0.290142 | 1.332543 |

The intervention isolates a mechanism that explains the 1995 discrepancy.
It leaves the origin of the earlier soil moisture difference unresolved.
Only unmodified trajectories count toward benchmark acceptance.

### Rounding at the wilting point (319.0-073.0)

The checks at 319 and 255 used the same full model source at
`539c8051` and `be2f2a26`, JAX 0.10.1 on CPU in double precision
and the calibrated PFT14 inputs. Both natural runs started in 1961
and carried their own state across years. For `319.0-073.0`,
we took the 1966 closing state from a JAX run that used the same model
source with 28-day blocks. Using seven-day blocks for 1967 reproduced
the six shared daily series and all 369 closing state arrays exactly.

A new Fortran run reproduced all 28 archived annual values through
1967. Adding observations in 1966 and 1967 preserved the daily output,
annual history and three restart files at the precision of their
defined values.

Inspect soil tile 4 at half-hour 109679 (day 95 of 1967, step 47).
After residual water redistribution, the volumetric water content at
node 3 was `0.05700000000000001` in Fortran and `0.057` in JAX. Layer 3
was one double-precision spacing (5.55 × 10⁻¹⁷ mm) above the wilting
point in Fortran and exactly on it in JAX. Replaying the redistribution
in rational arithmetic on **each run's own incoming profile** placed
both on the threshold. Before redistribution, water content at node 3
already differed by 1.32 × 10⁻¹¹ m³ m⁻³. The test does not identify
which earlier calculation created that difference.

The Fortran root fraction in that layer fell to 3.32 × 10⁻¹⁵. After
rewetting it reached 14.0% at the first step of day 96. In JAX it fell
to zero and the update excluded the layer when water returned. The sets
of layers with positive root fractions differed for 94 consecutive steps.

From the same JAX state after day 1, run an unchanged control and two
independent tests. In one, replace node 3 water immediately after
redistribution at step 109679 with the Fortran value. In the other,
replace the incoming root fractions at step 109680 with the vector
Fortran recorded at the preceding step. Make each substitution once
and advance to year end. The control reproduced all 24 daily fields and
52 block boundary states. Each substitution reduced the absolute
difference in cumulative NPP from 0.02042 to below 3.4 × 10⁻⁸ g C m⁻²
and both closing biomass differences to below 10⁻⁹ Mg dry matter ha⁻¹.
All four unmodified 1967 annual means already met their tolerances.

To test persistence, restore the three closing states separately. Check
the clock at step 122640, the values and types of all 369 arrays and
the incoming soil water and carbon pools. Use the usual annual root
initialization, which gave the same starting root fractions in all
three runs. Advance each run on its own through 1971 without further
substitutions. Each year the unchanged run exactly reproduced the
six daily series and 369 closing arrays of the earlier 28-day-block run.

The control met 6 of the 16 annual tolerances and 12 of the 112
tighter diagnostic tolerances. Each intervention met all 16 and
all 112, respectively. The control first exceeded the flux tolerances
in 1968 and the biomass tolerances in 1971. Its annual means differed
from the earlier C108 benchmark by at most 7.50 × 10⁻¹² in the
respective units. The table gives signed differences from the archived
Fortran means. Both interventions give the same results at the
precision shown.

| Annual mean | Control minus Fortran | Intervention minus Fortran |
| --- | ---: | ---: |
| 1968 GPP (g C m⁻² d⁻¹) | −0.00155657 | +4.48 × 10⁻⁸ |
| 1968 NPP (g C m⁻² d⁻¹) | −0.00084649 | +1.37 × 10⁻⁸ |
| 1971 AGB (Mg dry matter ha⁻¹) | +0.047486 | −7.44 × 10⁻⁷ |
| 1971 BGB (Mg dry matter ha⁻¹) | +0.049373 | +6.38 × 10⁻⁷ |

Relative to the control, each intervention reduced 1971 AGB and BGB
growth by 0.3850 and 0.3895 Mg dry matter ha⁻¹. Days 274–365 accounted
for 38.48 of the 39.70 g C m⁻² reduction in cumulative NPP. These are
comparisons between JAX trajectories. The Fortran reference for
1968–1971 provides annual means only. The result links the rounding
event to those first exceedances, with no change to the unmodified
50-year benchmark.

### Comparing annual means and growth at 255.0-101.0

For each stock, calculate annual growth from consecutive year-end
values. In a continuous 1961–2010 JAX run with seven-day blocks,
the 1990 mean AGB and BGB differed from the archive by +0.01142
and −0.01709 Mg dry matter ha⁻¹, respectively.
Both met the annual tolerances, but cumulative NPP was higher by
49.14 g C m⁻² that year.

The original annual archive lacks direct 1989 and 1990 closing
stocks. Under the fixed-cover assumptions above, calculate a lower
bound on annual AGB growth. Let `litter` sum the seven aboveground
biomass litter fluxes [listed below](#checking-inventories-against-fluxes),
excluding fruit.
At this site reserve allocation is zero. Use the annual means per day
and convert the result to Mg dry matter ha⁻¹.

```text
L = 7.3 × (NPP_ABOVE − BM_ALLOC_FRUIT − litter − LEAF_TURN − SAP_AB_TURN)
    − rounding allowance
```

The expression can overcharge the seven pools for maintenance paid
from fruit and reserves. Transfers from reserves and corrections to
negative stocks can also increase the closing stock. For the allowance,
sum half a single-precision spacing for each stored mean, multiply by
7.3 and add 10⁻⁸ Mg dry matter ha⁻¹. Accumulate `L` forward from the
initial AGB of 3.969633066261022 to bound each closing stock from below.
Subtract subsequent bounds through 2009 from the measured 2009 closing
AGB of 161.63109084340238 to bound it from above.

Subtracting opposite ends of the 1989 and 1990 stock intervals gives
a conservative 1990 growth range of 4.689–4.706, compared with 5.507
in JAX. The range is conditional on the carbon balance. For 2010, both
endpoints are available directly. AGB growth was 7.761 in Fortran and
7.759 in JAX, yet closing JAX AGB was still 1.169 Mg dry matter ha⁻¹
higher. Growth and standing stock therefore need separate checks.

### Testing the 1990 discrepancy at 255.0-101.0

An independent Fortran reconstruction reproduced all 120 archived
annual values for 1961–1990. The uninstrumented and observed 1990 runs
both started from the reconstructed 1989 restart files. All 45,069
defined output values and the masks agreed across five files. The
following endpoints come from that reconstruction. The mean rows use
the original paper archive. All entries are Mg dry matter ha⁻¹.

| Quantity | Fortran | Continuous JAX | JAX minus Fortran |
| --- | ---: | ---: | ---: |
| Mean AGB | 81.691910 | 81.703330 | +0.011420 |
| Closing AGB | 84.639404 | 85.448710 | +0.809306 |
| AGB growth | 4.697450 | 5.506734 | +0.809284 |
| Mean BGB | 46.690979 | 46.673887 | −0.017092 |
| Closing BGB | 47.585681 | 47.730878 | +0.145196 |
| BGB growth | 1.500245 | 1.645437 | +0.145192 |

Daily stock differences partly cancelled. JAX AGB was 0.1611 lower
on day 246 and moved above the reconstruction on day 279. December
alone accounted for 0.6262 of the growth difference. The cumulative
NPP difference of +49.135 g C m⁻² comprised +65.876 from GPP, +2.097
from lower maintenance respiration and −18.838 from higher growth
respiration. December accounted for +40.015 g C m⁻².

**Opening state.** Use the same JAX file entry, forcing, parameters
and half-hour clock (508081–525600) for both restart sources. With
the three reconstructed files, JAX met 4/4 annual and 28/28 diagnostic
tolerances. With its own 1989 state written to the same file layout,
it reproduced the two flux exceedances. Exchanging the active soil
water profile with its matching totals, or the leaf carbon pool with
its derived area and cover, left the four annual decisions unchanged
in either direction.

Exchange the four PFT14 leaf ages, their four fractions and the
corresponding stored photosynthetic capacity as one coherent state.
The age-weighted Fortran equation recovers the stored capacity
of each distribution (Fortran 44.36587679, JAX 44.36584514). Their
absolute difference rose from 5.67 × 10⁻¹⁰ at the end of 1988 to
3.17 × 10⁻⁵ at the end of 1989. This exchange preserves leaf mass,
area and soil water. In the JAX background the
AGB growth error fell to −0.000004 and the four annual means passed.
In the reconstructed background the reverse exchange produced an
AGB growth error of +0.809060 and both fluxes exceeded tolerance.
This test identifies a sufficient carry-over mechanism. It does not
isolate an individual age class or date the original perturbation.

**Within-year amplification.** To locate sustained differences,
find the first seven consecutive days with absolute daily differences
above 10⁻⁵ g C m⁻² d⁻¹. This interval started on day 121 for NPP and
day 123 for GPP. We used this criterion only to locate the window.
The half-hour records from days 2–155 revealed an earlier change
in the set of layers with positive root fractions.

At step 511315 on day 68, filling
shallower water deficits left node 9 above the residual threshold by
1.66 × 10⁻¹¹ m³ m⁻³ in Fortran and below it by 9.09 × 10⁻¹² before
clipping in JAX. Exact rational replay on the two incoming profiles
preserved the opposite signs. The resulting layer 8 root fraction
was 0.09513 in Fortran and zero in JAX. The latter stayed zero on
rewetting. The two age exchanges reversed this decision at the
same half-hour. The layer 8 fractions were 0.07014 in the JAX
background with Fortran leaf ages and zero in the reverse case.
The next step read each of these values. For each exchange the
observed run matched its uninstrumented counterpart at the end of day 1
and the next ten seven-day blocks. All 24 daily fields matched on days 2–71.

On 30 matched input combinations the two root calculations selected
the same active layers. In a separate full-year replay, feeding
JIT-computed layer water to the root calculation left eight root
fractions outside the component tolerance at two steps. The maximum
absolute difference was 1.27 × 10⁻⁸. Active layers and water
availability decisions still agreed. Unlike the case at 319, the
profiles here already implied different decisions before rounding
in the redistribution calculation.

Restart the comparison from the saved day 64 state. The unchanged
instrumented run reproduced all 24 daily fields through day 365
and all 369 closing arrays. In separate trials, substitute either
the observed node 9 value after redistribution at step 511315 or
the observed root fractions at the next read, once. Each trial
recovered all four annual means and reduced the absolute AGB and
BGB growth errors below 0.000055 and 0.000007, respectively. Each
met 14/28 tighter diagnostics. These tests establish the response
to the 1990 threshold crossing. The preceding growing season
provides a way to trace the age differences further upstream.

### How the 1989 leaf-age difference developed at 255.0-101.0

Compare the four leaf ages, their fractions and the resulting
photosynthetic capacity (`VCMAX`) at each December boundary.
The largest absolute capacity difference in 1961–1988 was
2.32 × 10⁻⁹. By the end of 1989 it was 3.17 × 10⁻⁵.
The active soil column already differed by 8.40 × 10⁻⁹ mm
at the end of 1988.

Start the uninstrumented and instrumented Fortran reconstructions
from the same 1988 files. All 45,069 defined values and the masks
matched across five files. Compare the continuous JAX run with the
instrumented reconstruction from day 2, the first day with half-hour
data on both sides. The instrumented JAX replay matched the saved
JAX trajectory for all 24 daily fields and the 369 state arrays at
each of 52 seven-day boundaries.

**Soil water.** On day 67, step 493741, redistribution after
rewetting concentrated 7.15 × 10⁻⁹ mm of excess column water
almost entirely in node 2. Repeating redistribution with exact
rational arithmetic on the two incoming profiles reproduced the
node difference of 2.44 × 10⁻⁹ m³ m⁻³ within 1.50 × 10⁻¹⁵.
At the next step, JAX read a water availability factor higher by
1.63 × 10⁻⁷ and transpired 4.11 × 10⁻⁸ mm more.
The sign of the column difference reversed. Over the 17,472 paired
steps, layer wetness differed in sign at 12 steps. Both models
still selected the same set of layers with positive root fractions
and agreed on when water supply and photosynthesis were positive.

**Maintenance and leaf age.** On day 105, GPP was 0.164902 in
Fortran and 0.167368 in JAX (g C m⁻² d⁻¹). Replaying the canopy
calculation on the Fortran inputs and replacing only water
availability with its JAX value explained 99.73% of this gap.
The active rule allows up to 80% of GPP to pay for maintenance.
Higher GPP reduced the
withdrawal from existing leaves by 0.001065 g C m⁻² of PFT area.
If the remaining leaf carbon is `L`, its youngest fraction is `f`
and new leaf carbon is `N`, the youngest class now holds
`Y = fL + N`. For positive `N` and `Y`, its mean age before
turnover becomes `age × (Y − N) / Y`. This is how withdrawal
from existing leaves affects age even with fixed new allocation.

Replay allocation to the youngest class, turnover and transfer
between classes in source order. On 729 observed inputs, the
Fortran slices and both eager and compiled JAX agreed to within
2.28 × 10⁻¹³ across 22 outputs per input. Starting on day 2 with
JAX ages and fractions but Fortran daily leaf mass changed closing
capacity by only 4.06 × 10⁻¹¹. The converse exchange reproduced
the JAX capacity within 4.07 × 10⁻¹¹. Exchanging the leaf carbon
inputs one day at a time gave the largest closing effect on day
105 in both directions. These calculations hold subsequent
carbon flows fixed.

**Coupled test.** At the end of day 64 (step 493632), replace the
total and liquid water at the 11 ice-free nodes on tile 4 in the
continuous JAX run with their observed Fortran counterparts. The
largest change was 3.57 × 10⁻¹² m³ m⁻³. This reduced the absolute
closing capacity difference by 99.86%. Exchanging only the previous root
fractions left all daily values and closing arrays unchanged.
For a reverse test start JAX from the three Fortran files for the
end of 1988. Introducing the continuous JAX water profile on day 64
recovered 99.98% of the original signed capacity difference.
Both interventions used JAX as the receiving model.

**Growth in 1990.** Continue the control and the forward water
exchange from their respective 1989 closing states. The control
reproduced all 8,760 daily outputs and 369 closing arrays of the
continuous run. With the single water exchange
on day 64 of 1989, the 1990 annual means passed 4/4 tolerances
and the diagnostics passed 28/28, up from 2/4 and 2/28. Against
the daily Fortran reconstruction, the largest absolute GPP and NPP
differences were 1.82 × 10⁻⁸ and 1.27 × 10⁻⁸ g C m⁻² d⁻¹.

| 1990 quantity | Fortran | Control error | Error after water exchange |
| --- | ---: | ---: | ---: |
| Mean AGB | 81.691910 | +0.011420 | −3.36 × 10⁻⁶ |
| Mean BGB | 46.690979 | −0.017092 | +1.86 × 10⁻⁶ |
| Closing AGB | 84.639404 | +0.809306 | +1.91 × 10⁻⁸ |
| Closing BGB | 47.585681 | +0.145196 | −1.63 × 10⁻⁹ |
| AGB increment | 4.697450 | +0.809284 | −1.48 × 10⁻⁸ |
| BGB increment | 1.500245 | +0.145192 | −8.36 × 10⁻⁹ |

All entries are in Mg dry matter ha⁻¹. Use the archived annual
means for the first two rows and the reconstructed restart stocks
for the rest. Compute each increment from its own two endpoints.
The water exchange changed 121 of the 369 arrays entering 1990.
The separate leaf-age exchanges establish a sufficient route for
amplification. Other changes may contribute. The first operation
that generated the small water difference remains unidentified.

### Following single interventions to 2010

We tested whether a single early event could account for all annual
discrepancies at each site. We resumed the original
`6a006d79` run from the December checkpoint preceding each event.
The Linux CPU runs used double precision, seven-day blocks, the site's
calibrated parameters, the same forcing and the same source clock.
For each control we left the observed values unchanged and checked
every subsequent year against the original run. In all 103 control
years, the 28 annual comparisons, daily summary statistics for 15 fields
and all 369 year-end arrays matched. We checked field names, shapes,
data types and values. The four starts covered 44 years at 319, 22
and 21 years at 255 and 16 years at 277. The two starts at 255 overlap.

In each test we used the Fortran reconstruction to replace the indicated
input once, then let the model evolve freely. For the 1990 leaf test we
used the four age classes, their fractions and the corresponding
photosynthetic capacity at entry. We retained the original years before
the intervention. Each row compares 200 annual values and four 50-year
series with the archived Fortran reference.

A restored value was outside tolerance in the original run and within
tolerance in the test. A new exceedance changed in the opposite direction.
Rows at the same site are independent experiments.

| Site | Input replaced once | Restored | Still outside | New | Annual values within tolerance | Series within tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `319.0-073.0` | 1967, node 3 water at step 109679 | 148 | 0 | 0 | 200/200 | 4/4 |
| `319.0-073.0` | 1967, root fractions at step 109680 | 148 | 0 | 0 | 200/200 | 4/4 |
| `255.0-101.0` | 1989, tile 4 water profile at the end of day 64 | 67 | 9 | 3 | 188/200 | 2/4 |
| `255.0-101.0` | 1990, leaf ages, fractions and photosynthetic capacity at entry | 20 | 56 | 2 | 142/200 | 0/4 |
| `277.0-105.0` | 1995, root fractions at step 597668 | 55 | 7 | 0 | 193/200 | 1/4 |

**319.** In 1967 the control reproduced all 24 daily fields and the
closing state of an uninstrumented run. The three processes recorded
different compilation cache keys. We therefore checked the block-end
states before the event and the 11 incoming node values at the event.
Both interventions first changed daily outputs on day 95.

Replaying redistribution in exact arithmetic on each measured incoming
profile placed layer 3 on the wilting threshold. In double precision,
only the Fortran result exceeded that threshold, by one representable
step. On matched inputs the two root updates selected the same active
layers. Both substitutions resolved all 148 annual exceedances,
supporting attribution to the rounding-sensitive root response.
Each intervention preserved all 52 original passes. Annual root
initialization still ran, with water, temperature and carbon stores
carrying the effects across years. The 2010 closing AGB and BGB errors
fell from +0.838 and +0.338 to less than 2 × 10⁻⁸ Mg dry matter ha⁻¹ in
absolute value. The first operation that made the incoming water profiles
differ remains unknown.

**255.** Both interventions restored all four 1990 annual means. After the
leaf-age and capacity exchange, GPP and NPP exceeded tolerance again in
1991. After the water exchange, two sapwood components exceeded the
diagnostic limits in 1995. In 1996 mean daily NPP was lower by
0.002237 g C m⁻² d⁻¹ against a tolerance of 0.001080.
Compared with the Fortran reconstruction, the 1990 AGB increment
error fell from +0.8093 to below 2 × 10⁻⁸ Mg dry matter ha⁻¹ in absolute
value after the water exchange. By 2010, closing AGB was again high
by 0.105 Mg dry matter ha⁻¹.

**277.** After the root exchange, 26 of the 28 diagnostics exceeded their
tighter limits in 2002, although all four annual means met their
tolerances. Mean daily NPP shifted from 0.001700 below the reference
in 2002 to 0.003333 above it in 2003, outside the 2003 tolerance of
0.001875 g C m⁻² d⁻¹. The other six annual exceedances were GPP and
NPP in 2009 and all four metrics in 2010. Continuing
the earlier Windows experiment on Linux at revision `a57fcb5a` left
20 of the original 62 exceedances, compared with seven in the matched
benchmark replay. These tests differ in code, platform and state history.

In the matched replay, the 1995 intervention increased the 2010 closing
AGB error from +1.676 to +5.767 Mg dry matter ha⁻¹. It also reversed
the sign of the 2010 changes in both stocks. We calculated each change
from the observed December 2009 and December 2010 stocks of that run.

| 2010 change in Mg dry matter ha⁻¹ | Archived Fortran | Original JAX | JAX after one root exchange in 1995 |
| --- | ---: | ---: | ---: |
| AGB | −1.7866 | −1.3128 | +3.8956 |
| BGB | −0.7713 | −0.2492 | +0.6918 |

To test the effect of the preceding year, we ran 2010 again through
the same restart-file interface with three different sets of December
2009 files. The original Fortran files led to four annual values within
tolerance, with only 5 of 28 tighter diagnostics passing. Files written
from either JAX state reproduced that run's four annual means within
10⁻⁹ in their respective units. All four values in both runs remained
outside the annual tolerances. Mean daily NPP errors were +0.000048
with the Fortran state, +0.167733 with the original JAX state and
+1.027055 after the 1995 root intervention, in g C m⁻² d⁻¹. The 2010
outcome depends on the incoming state. This test does not isolate
a particular state variable or the first
calculation that produced its discrepancy.

The unmodified benchmark classifications remain unchanged. At 255 and
277 the early growth responses do not establish a single cause for
the subsequent discrepancies.

### Screening annual archives for growth risk

Using the original 69-site screening set from `6a006d79`, set aside
`255.0-101.0` and `319.0-073.0` as examples. For the other 67,
find the first year outside any of the four annual tolerances.
Two sites first exceeded in 1961. Of the 65 with a preceding year,
25 exceeded the tighter annual diagnostic tolerances for both
`LEAF_M` and `VCMAX` in that year. Another seven exceeded for
`LEAF_M` alone among these two variables. In 48 matched pairs
with a preceding year, the joint signal occurred in 20 cases and
none of the comparison sites in the corresponding year. Three
of the 50 comparison sites showed it in other years. Among 25 sites
with peak annual biomass discrepancies over 1 Mg dry matter ha⁻¹,
11 passed all diagnostics in the year before first exceedance.
Use both absolute stock differences and the preceding diagnostic
signals to select cases. Neither establishes the cause.

Six sites shared a more specific sequence with `255.0-101.0` and
`319.0-073.0`. Two years before the first exceedance, leaf carbon,
photosynthetic capacity, leaf area index, maintenance respiration,
GPP and NPP all met the diagnostic tolerances. The next year both
leaf carbon and capacity exceeded them. In the first year outside
the annual tolerances, only GPP and NPP exceeded them.

Let the Fortran closing stock at each boundary lie in [L, U].
Subtract the previous upper bound from the current lower bound
for the smallest possible increment, and the previous lower
bound from the current upper bound for the largest. Compare JAX
growth with this interval, using the direct stock where available.
Use 0.1 Mg dry matter ha⁻¹ only to rank discrepancies.

Across 3,283 site-years with consecutive endpoints or bounds,
484 had a growth discrepancy above 0.1 even at the nearest end
of the interval. Of 2,056 site-years meeting both mean biomass
tolerances, seven at six sites still had a growth discrepancy
above that threshold. All seven exceeded
both productivity tolerances. Only `313.0-077.0` showed this
pattern in its first exceedance year. In 1996 its AGB and BGB
growth differences were between −0.321 and −0.260 and between
−0.212 and −0.210 Mg dry matter ha⁻¹, respectively. These bounds
depend on the carbon balance assumptions. The comparisons do
not change the site classifications.

### Testing for growth differences at three sites

We tested the first year outside any of the four annual tolerances
at three sites. In the preceding year, leaf carbon and photosynthetic
capacity both exceeded diagnostic tolerances at `313.0-077.0` and
`077.0-107.0`. All 28 diagnostics passed at `075.0-113.0`.

We ran Fortran from 1961 through each site's first exceedance,
passing all three restart files between years. The four annual
indicators matched the paper archive at file precision in all 97
site-years. All 194 closing stocks and 188 differences in growth
fell within the bounds above. The table compares the original
Linux benchmark (`6a006d79`) with the paper means and reconstructed
December stocks. Growth is the change between successive December
stocks. Entries are JAX minus Fortran in Mg dry matter ha⁻¹.

| Site | Year | Pool | Annual mean | Closing stock | Growth |
| --- | ---: | --- | ---: | ---: | ---: |
| `313.0-077.0` | 1996 | AGB | −0.00536 | −0.29716 | −0.29135 |
| | | BGB | −0.00702 | −0.21082 | −0.21107 |
| `077.0-107.0` | 1995 | AGB | −0.04594 | −0.05745 | −0.05169 |
| | | BGB | −0.00427 | −0.01097 | −0.00975 |
| `075.0-113.0` | 1986 | AGB | +0.00271 | +0.00585 | +0.00585 |
| | | BGB | +0.00136 | +0.00247 | +0.00247 |

All six biomass means passed. At `313.0-077.0`, belowground growth
was 0.06751 in JAX and 0.27858 in Fortran. At `075.0-113.0` both
models lost aboveground and belowground mass.

We recorded Fortran processes for 1995–1996 at `313.0-077.0`,
1994–1995 at `077.0-107.0` and 1986 at `075.0-113.0`. Each run
started from the preceding December restart. In each site-year
all 45,069 defined values across five output files matched the
uninstrumented run. For the local tests we used the full JAX model
at `e9b97c8d` on Windows with JAX 0.10.1 in double precision on one
CPU core. Day 1 ran separately, followed by 52 seven-day blocks.
Unchanged controls reproduced the 24 daily series and all 369
state arrays at each observed block boundary.

**Leaf state at `313.0-077.0`.** At the end of 1995, JAX leaf carbon
was lower by 0.04096 g C m⁻² and mean leaf age was lower by
0.07071 days. All four age classes occupied the same segments of
the photosynthetic efficiency curve in both models.

Starting with the 1995 benchmark restart, we replaced either the
total and liquid water profiles on soil tile 4 or the four leaf
ages, their fractions and the corresponding photosynthetic capacity
with the Fortran values. We held initial leaf carbon fixed and ran
1996 without further intervention. Writing back the original values
reproduced all 53 boundary states. Differences from Fortran are in
g C m⁻² d⁻¹ for productivity and Mg dry matter ha⁻¹ for growth.

| 1995 closing fields replaced | Mean GPP | Mean NPP | AGB growth | BGB growth |
| --- | ---: | ---: | ---: | ---: |
| None | −0.127684 | −0.069656 | −0.291875 | −0.211400 |
| Soil water | −0.129180 | −0.074629 | −0.317535 | −0.218855 |
| Leaf ages, fractions and capacity | +0.000012 | −0.000159 | −0.000510 | −0.000563 |

At step 621133 on day 166, only layer 5 had active roots in Fortran.
Layers 2, 5 and 8 were active in the control. Substituting the leaf
state restored the choice of layer 5. GPP in the next half-hour
was 0.001286 g C m⁻², compared with zero in the control and 0.001567
in Fortran. Over days 163–169 the number of half-hours with different
active root layers fell from 180 to zero. Over the year, days with
positive GPP in only one model fell from 18 to zero. The sum of
absolute daily NPP differences fell from 93.00 to 0.059 g C m⁻².
All four annual means passed, but only two of 28 tighter diagnostics
passed.

This experiment extends the leaf-state test at `255.0-101.0`.
It cannot separate the three leaf fields. Replacing water alone
after day 162 of 1996 also brought all four means within tolerance.
In a separate continuation from the 1994 benchmark, two annual
values exceeded tolerance in 1995 on Windows, whereas all four
passed on Linux. Replacing water after day 267 restored the 1995
means but left GPP and NPP outside tolerance in 1996.

**Maintenance respiration at `077.0-107.0`.** We continued from the
1993 benchmark through 1995. The cumulative NPP difference in 1995
was −3.736 g C m⁻². Fourteen days with positive GPP in only one
model contributed −2.427. The model with positive GPP drew carbon
from existing tissues for maintenance. Four other days contributed
−1.126. On those days both models assimilated carbon, but leaf area
index (LAI) fell on opposite sides of the threshold for canopy
layer 15.

Replacing the tile 4 water profiles once after day 141 of 1994
changed both water contents by −2.26 × 10⁻¹² m³ m⁻³ at each of 11
nodes. With no further changes, mean NPP in 1995 went from
0.010236 below the reference to 0.000098 g C m⁻² d⁻¹ above it.
Twelve days still differed in whether GPP was positive. The six
days in each direction contributed −3.633 and +3.632 g C m⁻² to
the NPP difference. Cancellation helped the mean pass. Only four
of 28 tighter diagnostics passed.

The Linux benchmark reached its largest AGB discrepancy in 2007.
Heartwood accounted for −4.23 of −6.31 Mg dry matter ha⁻¹.
Cumulative NPP over 1995–2007 was lower by 186.12 g C m⁻², although
in 2007 alone it was higher by 104.16 g C m⁻². The 1995 comparison
cannot attribute the later peak to one event.

**Canopy layers at `075.0-113.0`.** Starting from the 1985 benchmark,
both models agreed on which days had positive GPP in 1986. On day
245, Fortran LAI was 1.796565 and JAX LAI was 1.796877. The lower
edge of layer 10 was 1.796602. In a replay with Fortran inputs,
substituting JAX LAI alone increased daily GPP by 0.628 g C m⁻².
The observed difference was +0.592. The NPP difference that day
was +0.426 g C m⁻², greater than the annual sum of +0.375.

Replacing the tile 4 water profiles after day 99 changed the values
by at most 1.15 × 10⁻¹¹ m³ m⁻³. Both models then used nine layers
on day 245. The GPP difference that day fell to +0.00034 g C m⁻².
Mean GPP passed, while the mean NPP difference of −0.000217
g C m⁻² d⁻¹ still exceeded the tolerance of 0.000035. Waiting
until day 239 to exchange water left ten layers in JAX.

Starting JAX from the same three Fortran files for 1985 also
produced ten layers on day 245. Soil water matched on entry to the
first step. At its end the largest difference was 1.11 × 10⁻¹⁶ m³ m⁻³.
Replacing the whole profile after day 1 or only the first node
after day 99 left ten layers on day 245 and both annual productivity
means outside tolerance.

**Choosing days to inspect.** Align full-precision daily results
by source clock on days 2–365. Flag days when only one model has
positive GPP. When both do, also flag these two cases.

- Only one model has daily maintenance respiration below 80% of
  GPP. Confirm with the recorded demand before pool corrections.
- The layer counts differ. Count lower edges at or below the
  previous closing LAI. For these configurations the edges are
  `12 × (exp(0.15 i) − 1) / (exp(3) − 1)` for `i = 0, …, 19`.
  Check for simultaneous photosynthesis in the half-hour records.

The daily screen and the detailed checks selected the same 60 of
1,820 days in the five site-years used to develop the screen.
At `313.0-077.0` in 1996, 18 days with positive GPP in only one model
contributed +7.13 g C m⁻² to the NPP difference. On ten other days
both models had positive GPP but differed in how they met maintenance
demand. Those days contributed −15.21. These sums include every
process affecting NPP on the selected days.

Group flagged dates by their preceding seven-day checkpoint. In
each site-year also inspect the remaining block with the largest
sum of absolute daily NPP differences. This selected 32 blocks
from the dates and five more from the residuals, out of 260.
The selected blocks contained 43–93% of the annual sum of absolute
daily NPP differences across the five comparisons. Earlier changes
may still need tracing, as on day 166 at `313.0-077.0`.

**Limits.** On matched inputs, tests of root fractions, water
stress, maintenance, carbon transfers in the NPP routine and
changes in leaf age and capacity met their tolerances. In C3
replays on Fortran inputs, 36 of 4,128 GPP comparisons exceeded the
component tolerance of `1e-14 + 1e-12 × |Fortran GPP|` in
g C m⁻² per half-hour. The maximum absolute difference was
6.83 × 10⁻¹⁴ in these units. None changed whether GPP was positive.
The count includes 384 steps repeated with the second starting
state at `075.0-113.0`. These tests demonstrate amplification of
small state differences. The first operation responsible for each
difference and the causes of later discrepancies remain open.
No translation error was established. The original classifications
stand.

### Testing the daily screen on three additional site-years

We fixed the rule above before reading the new daily comparisons.
We chose the first year outside the paper tolerance at one site
with a preceding leaf carbon warning, one with warnings for both
leaf carbon and photosynthetic capacity, and one with neither.
The sample tests the method across these settings. It cannot
estimate the frequency of discrepancies across the 669 sites.

For each site, the full CPU JAX model in double precision started
from its archived Linux checkpoint at the preceding year-end.
The Fortran reference followed its own annual restarts from 1961.
Each instrumented Fortran year reproduced the uninstrumented
daily and annual files and three closing restarts in all defined
values and masks. We saved the selected blocks before examining
any half-hourly events. We then replayed the remaining blocks
from the same year's saved JAX states. The unchanged replay
matched all 24 daily fields and 369 state arrays at block ends.

| Site | Year | Selected blocks | Daily NPP difference covered | Largest ten days captured | Half-hour GPP switches captured |
| --- | ---: | ---: | ---: | ---: | ---: |
| `287.0-099.0` | 1983 | 4/52 | 63.6% | 7 | 16/37 |
| `073.0-113.0` | 1967 | 3/52 | 80.2% | 6 | 16/57 |
| `139.0-087.0` | 1986 | 6/52 | 83.7% | 9 | 65/127 |

Coverage divides the sum of absolute daily NPP differences in
selected blocks by the same sum over all 365 days. Each day
contributing at least 5% was selected. At the same block counts,
ranking blocks by this sum alone chose the same sets. The branch
flags help interpret the peaks. They add no coverage over that
ranking here. All three screens missed the first half-hour when
only one model had positive GPP. In the observed interval from
day 2 through day 365, these events occurred on days 72, 141 and
283, respectively. On day 82 at `287.0-099.0`, the layer counts
differed but no half-hour had positive GPP in both models.
None of the three comparisons showed a disagreement about
the maintenance cap when both daily GPP values were positive.

On 31 selected and comparison days, 14 of 1,488 C3 replays
on recorded Fortran inputs exceeded the original component
tolerance. All 14 occurred at `287.0-099.0`. The largest absolute
difference was 1.00 × 10⁻¹³ g C m⁻² per half-hour. None changed
whether GPP was positive. At `139.0-087.0`, the archived Linux
and current Windows runs from the same checkpoint gave different
annual mean NPP errors (+0.004529 and +0.005022 g C m⁻² d⁻¹).
Both exceeded the paper tolerance. The coverage figures refer
only to the Windows replays.

Once the observer was loaded, replaying the selected blocks took
8–15 seconds per site. The remaining blocks took another 99–122
seconds. Relative to the measured sum of generating the JAX
daily table, preparing the observer and replaying all blocks,
omitting the remaining blocks saved 9–14% on this Windows CPU.
This comparison excludes deliberate waits for memory, Fortran
reconstruction and subsequent causal tests.

At `287.0-099.0` on day 81, Fortran had one positive half-hour of
GPP and JAX had none. The preceding water supply differed while
both models used root layer 2. JAX charged 3.339 g C m⁻² less
maintenance respiration that day. Daily NPP differed by +3.223
g C m⁻², exceeding the signed annual sum of +2.650. Swapping
the daily GPP inputs between the two recorded NPP calculations
reversed the maintenance decision. In a separate run, replacing
only tile 4 total and liquid water with the measured Fortran
profiles at the end of day 71 changed annual mean NPP error
from +0.007259 to −0.0000035 g C m⁻² d⁻¹. The error in net
aboveground biomass growth fell from +0.03550 to −0.000014
Mg dry matter ha⁻¹. The same replacement on day 29 left the
annual discrepancy essentially unchanged.

We also started both models from the three Fortran restart
files for the end of 1981. JAX met all four paper tolerances
in 1982. The largest node difference in liquid water at year-end
was 3.56 × 10⁻⁹ m³ m⁻³. We checked the water and leaf states at
the handoff and let JAX continue with its own state. The day 81
NPP discrepancy recurred in 1983 and the annual mean error
was +0.007270 g C m⁻² d⁻¹. Starting JAX from the Fortran files
for the end of 1982 instead gave +2.01 × 10⁻⁸ and all four
annual values passed. A year of separate evolution sufficed
to reproduce the failure.

#### Distinguishing solar time rounding from a shift in forcing

At the first half-hour of 1982, the two models read the same
forcing interval. Fortran forms its midpoint on an absolute
calendar and then subtracts the first day of the year. JAX uses
the offset within the year directly. For a no-leap calendar,
let `x` be the midpoint in days since January 1 and `D = 365 × year`.
Evaluating `(D + x) − D` in binary64 instead of using `x` changed
the first offset by about 3.35 microseconds. In a replay with the
same math library, the reconstructed shortwave series matched the
JAX series when both used the relative offset. Using the absolute
date in JAX reduced the largest shortwave difference from the
recorded Fortran inputs over 35,040 steps to 4.55 × 10⁻¹³ W m⁻².

We varied only this calculation for all solar angles in 1982,
recomputing shortwave from the original meteorology. Each run
continued from its own state. Both used standard JAX forcing
throughout 1983, with identical shortwave at all 17,520 steps.
The control reproduced both uninstrumented years, including
all 24 daily fields and 369 state arrays at each saved boundary.
Starting from the same 1981 Fortran files, the largest difference
in soil liquid water at the end of 1982 fell from 3.56 × 10⁻⁹ to
4.42 × 10⁻¹¹ m³ m⁻³. The 1983 day 81 NPP difference fell from
+3.223 to +0.000012 g C m⁻². The annual mean NPP error changed
from +0.007270 to −6.68 × 10⁻⁸ g C m⁻² d⁻¹, within the original
limit of 0.002100. All four paper metrics and 28 numerical
diagnostics passed for 1983. The error in net aboveground
biomass growth fell from +0.03555 to −0.00000053 Mg dry matter
ha⁻¹. The comparison identifies a source of roundoff that can
change the following year's result without moving a forcing
record or changing a physical threshold.

We repeated the comparison starting from the archived full
JAX state at the end of 1981. With no substitutions in 1983,
the annual mean NPP error changed from +0.007259 to
+3.10 × 10⁻⁷ g C m⁻² d⁻¹. The errors in net growth above and
below ground changed from +0.03550 and +0.003924 to +1.16 × 10⁻⁶
and +7.25 × 10⁻⁸ Mg dry matter ha⁻¹. All four paper metrics
passed, as did 26 of 28 numerical diagnostics. Using the mean
of the original daily stocks before single-precision storage
reduced the AGB discrepancy from 2.18 × 10⁻⁵ to 1.81 × 10⁻⁶
Mg dry matter ha⁻¹. The leaf carbon discrepancy persisted at
6.56 × 10⁻⁵ g C m⁻² of PFT area. We retained both diagnostic
exceedances against the archived reference.

To check the link to soil water, we replayed days 65–85 from
the saved state of each of these four runs. The three blocks
matched each run's original daily values and ending states.
Each control differed from Fortran at 18 half-hours in dry
soil status, 18 in water supply above the photosynthesis
threshold and eight in whether GPP was positive. The two
runs with the 1982 time change had no such branch disagreements
in those 1,008 half-hours. All four runs used the same active
root layers. At step 388741 the water content of the second
root layer was below the wilting point in both controls and
above it in Fortran. The first GPP switch followed at step
388863. Water availability written at step 389280 determined
whether the sole photosynthesis pulse on day 81 occurred.
We excluded this targeted replay from the
screening statistics and time savings.

This intervention changes the arithmetic at every solar angle
evaluation in one year. It cannot isolate a single causal
half-hour or attribute all discrepancies in the original 50-year
Linux trajectory. No additional site received a formal attribution.

#### Does solar time rounding explain other first exceedances?

We tested whether the effect at `287.0-099.0` also explained the
first annual discrepancies at three other sites. Each pair used
the same restart, entry point, meteorology, precision, effective
configuration and model clock. We changed only the order of
arithmetic for solar time in the indicated year. Each run
continued from its own state. The controls below are Windows
CPU replays in double precision with JAX 0.10.1 at commit
`7ff5585e` (model tree `6219279e`). A JAX start uses a Linux
checkpoint from `6a006d79`. A Fortran start uses three files
from a reconstruction that reproduced the paper annual data.
Changing the source of the restart changes both the state and
the initialization path.

| Site and first exceedance | Initial state at year-end | Year of time change | Control NPP error | Alternative NPP error | Original tolerance |
| --- | --- | ---: | ---: | ---: | ---: |
| `139.0-087.0`, 1986 | JAX 1985 | 1986 | +0.005022 | +0.000222 | 0.000863 |
| | Fortran 1985 | 1986 | +0.000337 | +0.001872 | 0.000863 |
| | JAX 1984 | 1985 | +0.001536 | +0.001692 | 0.000863 |
| `073.0-113.0`, 1967 | JAX 1966 | 1967 | −0.0006745 | −0.0006745 | 0.0001070 |
| | JAX 1965 | 1966 | −0.0006745 | −0.0006745 | 0.0001070 |
| | Fortran 1965 | 1966 | −2.70 × 10⁻⁹ | −2.62 × 10⁻⁹ | 0.0001070 |
| `249.0-111.0`, 1967 | JAX 1966 | 1967 | +0.0002564 | +0.0002626 | 0.0000327 |

Annual mean errors are JAX minus the paper reference in
g C m⁻² d⁻¹. With the JAX 1985 checkpoint at `139.0-087.0`,
the number of half-hours with positive GPP in only one model
fell from 127 to 70 over days 2–365. Of the original disagreements,
85 disappeared and 42 persisted. Another 28 appeared. All 113
changed events followed a change in water supply across the
photosynthesis threshold. Replaying the source with the measured
soil water and dry flag reproduced these shifts. The annual sum
of GPP rose by 0.071 g C m⁻² but maintenance respiration rose
by 1.812 g C m⁻². The error in net aboveground biomass growth
fell from +0.01928 to +0.00103 Mg dry matter ha⁻¹. With the
Fortran 1985 files, the control met all four paper tolerances
and the same change moved annual NPP outside tolerance.
Changing only the previous year also failed to recover annual NPP when
starting from the JAX checkpoint for the end of 1984.

At `073.0-113.0`, the historical restart already differed in
soil water, leaf carbon and photosynthetic capacity. At the first
step of 1967, matching the shortwave input still left a GPP
difference of −2.11 × 10⁻⁵ g C m⁻². All 57 half-hours with
positive GPP in only one model persisted. Starting from the
Fortran files for the end of 1965, both runs met all four paper
tolerances in both years. This comparison does not isolate a
single restart variable.

On days 180 and 181 at `073.0-113.0`, the two models placed
small positive GPP pulses on different days. Together the two
days contributed 0.41533 g C m⁻² to the sum of absolute NPP
differences, but just +0.00111 to the signed sum of −0.24619.
Day 254 alone contributed −0.14959. Both models had full water
supply throughout the day. Replacing only Fortran LAI (0.516995)
with the JAX value (0.516517) in a canopy replay reduced the
active layer count from five to four at all 24 positive steps.
The daily GPP change of −0.20189 g C m⁻² reproduced 97% of the
observed difference of −0.20791. This local calculation leaves
the earlier source of the difference in leaf area unresolved.

At `249.0-111.0`, the first half-hour with positive GPP in only
one model occurred on day 42 in the observed interval. Both
models had positive daily GPP that day. On day 73 the single
Fortran pulse of 3.38 × 10⁻¹⁰ g C m⁻² triggered maintenance
respiration that JAX did not charge. The daily NPP difference
was +0.11639 g C m⁻². Five days accounted for 92.1% of the sum
of absolute daily NPP differences. On each, only one model had
positive GPP. Changing the time calculation in 1967 removed the
disagreement on day 129 and introduced one on day 141. The
error in annual mean NPP grew slightly. The
error in net aboveground growth changed from +0.000470 to
+0.000471 Mg dry matter ha⁻¹.

For the four pairs with the time change in the first year
outside tolerance, the largest shortwave discrepancies fell
from 2.12–2.69 × 10⁻⁷ to below 6 × 10⁻¹³ W m⁻². Neither the
forcing index nor the half-hours with positive shortwave changed.
For these four pairs, we checked all 52 seven-day blocks after
day 1 against their corresponding full runs. Replaying recorded
inputs reproduced the branch decisions for root water supply
and the daily NPP response. Seven of 139,776 soil water excess
values exceeded the component tolerance by small margins.
Changing the grouping of products and quotients reproduced
the differences of 1.07 × 10⁻¹⁴ without changing the dry-soil
flag. The first source of soil water divergence and the effects
over 50 years remain unresolved. We retained the production
calculation and all original classifications.

### Reusing the checks

1. Screen existing annual records for the first failed metric, signed
   persistence and absolute size. Compare consecutive closing stocks
   separately from annual means. Label flux-based growth intervals
   as conditional whenever direct endpoints are missing.
2. Match forcing, effective configuration, precision, site, PFT and
   source clock. Compare a model's own restart written to files with
   its in-memory continuation before interpreting a restart swap.
   Compare signed sums and sums of absolute daily differences
   separately for days with positive GPP in only one run, both
   runs or neither. Check the first half-hour with different
   photosynthesis decisions, even if daily totals nearly agree.
   Align half-hour writes with their first consumers. Neither a
   small denominator nor a nearby site's result establishes cause.
3. Replay the source calculation and the port on identical operands.
   At a threshold, check the signed margin before clipping and use
   higher precision to distinguish local rounding from an incoming
   state difference. Track the active root layers as well as weights.
4. Require a zero-change run to recover the saved trajectory. Change
   one observed quantity or a physically linked group, then advance
   freely. Report both the treatment effect and the remaining error
   against Fortran. Keep the unmodified benchmark and its thresholds
   intact. Bound the conclusion by the measured sites and years.

## Standing biomass and productivity

Compare the annual GPP values with zero in each archive, using the stored
values directly. In 2010, **41 sites had zero reported annual GPP in both
simulations and positive year-end AGB**. At 40 of them, both annual series
were zero throughout 1996–2010. At all 41 sites, heartwood accounted for
more than 99.98% of year-end AGB in both simulations. Compute this share
by dividing the sum of the three aboveground heartwood pools by the sum
of all seven aboveground pools in the same year's final state.

Under the constant mortality assumption above, the contribution from
initial aboveground heartwood alone is
`0.02 × H[0] × (1 − m) ** (50 × 365)` Mg dry matter ha⁻¹ in 2010.
It accounts for a median of 63.5% of year-end AGB across those 41 sites
in each simulation. The remainder includes later sapwood conversion.
Positive biomass alone therefore provides limited evidence of continuing
production. Evaluate the flux history alongside the stock.

Two sites differed on whether annual GPP was zero. At `235.0-115.0`,
Fortran reported zero and JAX positive GPP in 2004–2010. At
`243.0-115.0`, JAX reported zero and Fortran positive GPP in 2002–2010.
Both sites remain unresolved. The annual values alone cannot identify
the half-hourly branch decisions or establish vegetation survival.

## Root allocation and belowground production

In the historical Fortran files, 325 sites had at least one year with
a negative mean `BM_ALLOC_ROOT`. The same 325 sites did so in JAX.
The annual signs disagreed in 21 of 33,450 site-years at 11 sites.
Every disagreement occurred **after** the site's first annual
exceedance. A negative value alone is therefore a poor way to screen
for translation errors.

The prescribed-tree allocation routine first computes a provisional root
share. It then bounds the leaf share and recomputes the root share as
`1 − leaf − sapwood`. This residual can be negative. Only positive
allocations incur growth respiration. If adding the signed allocation
would take a pool below zero, the model restores a small positive stock
and reduces total maintenance respiration by the amount added per day.
The partitioned NPP fields use the allocation before this last adjustment.
The nonpositive-GPP path also debits the reserve outside the partitioned
calculation. The difference between total NPP and the sum of its two
parts does not uniquely measure the root adjustment.

### When the root share changes sign

For the active evergreen branch with `S0 = 0.35` and a minimum leaf share
of 0.2, let `L` be the light factor and `R` the lesser of the water and
nitrogen factors. The provisional sapwood share is
`1.05 × R / (2 × L + R)`. Since the provisional root share is at least
0.15, the residual root share is negative exactly when the sapwood
share exceeds 0.8, or **`R > 6.4 × L`** in real arithmetic. Reassigning
excess foliage to sapwood leaves this residual unchanged. Check the
actual operands near the boundary. A negative fraction gives a negative
root flux only when there is carbon available for allocation.

As a process check, we recorded the daily inputs of `alloc` and
`npp_calc` at `277.0-105.0` in 2000, following a 1961 cold start with
revision `cf4a431e` on CPU in double precision. The recorded run matched
all 24 daily output series and all 369 state arrays at each of 53 block
boundaries in the unmodified run. Replaying the original Fortran routines
on each day's inputs reproduced all 25,550 PFT14 output elements within
`1e-14 + 1e-12 × |Fortran|`. Both implementations recorded 188 days of
negative root allocation. In the JAX run the root stock would have become
negative on days 288–308. Restoring it to the lower limit reduced reported
maintenance respiration by a total of 6.8574 g C m⁻² across those 21 days.
This comparison tests the two routines on shared inputs. It does not
establish which daily inputs occurred in the historical Fortran run.

### Checking inventories against fluxes

To check the archived budgets, select PFT14 and use only matching
365-day windows with unit maximum cover and zero `BM_ALLOC_RES`.
For each of the 33,450 original years, compare `NPP` with
`NPP_ABOVE + NPP_BELOW`. Allow half a single-precision spacing per
mean and 10⁻⁸ g C m⁻² d⁻¹ for arithmetic. In 3,944 site-years at
259 sites the total exceeded the sum by more than this allowance.
In 3,862 of those site-years the mean root allocation was negative.
The largest gap was 0.7032 g C m⁻² d⁻¹ at `281.0-095.0` in 2009.
Use carbon units from the producer for `NPP_ABOVE` despite the
temperature unit in the file metadata.

An independent check uses the two archived year-end inventories.
Take 2010 minus 2009 for each site. Compare these stock changes with
the following sums of daily fluxes, computed as 365 times their 2010
means. Keep all terms in carbon units until converting to dry biomass.

| Stock change | Net daily input |
| --- | --- |
| AGB plus fruit | `NPP_ABOVE` minus aboveground litter and turnover, including fruit |
| BGB | `NPP_BELOW` minus belowground litter and root turnover |
| AGB plus fruit and BGB | `NPP` minus all the losses used in the first two rows |

Use the `*_BM_LITTER` fields for each listed pool, with prefixes
`LEAF`, `SAP_AB`, `HEART_AB`, `AGR_SAP_ST`, `AGR_HRT_ST`,
`AGR_SAP_PN`, `AGR_HRT_PN` and `FRUIT` above ground, and `ROOT`,
`SAP_BE` and `HEART_BE` below ground. The turnover terms are
`LEAF_TURN`, `SAP_AB_TURN`, `FRUIT_TURN` and `ROOT_TURN`.
For each separate balance, propagate the half-spacing uncertainties
of the annual means and add 10⁻⁸ Mg dry matter ha⁻¹. For the combined
check use the sum of those allowances plus the rounding allowance on
total NPP. These are accounting checks, separate from the scientific
acceptance criteria.

The aboveground balance closed at all 669 sites. The belowground
balance using `NPP_BELOW` alone missed at 219 sites, by as much as
5.061 Mg dry matter ha⁻¹. The combined balance using total NPP closed
at every site, with a maximum residual of 1.53 × 10⁻⁶ Mg dry matter
ha⁻¹. Use measured pool changes when evaluating belowground growth.
Treat the signed allocation, the change in root stock and belowground
NPP as distinct quantities when designing a training target or a
carbon constraint.

## Fortran source

Paths are relative to the [external ORCHIDEE source tree](../data-layout.md).

| Calculation | Routine | Lines |
| --- | --- | --- |
| Midpoint time and shortwave redistribution | `src_driver/readdim2.f90`, `forcing_read_interpol` | 1528–1536, 1592, 1599–1609 |
| Solar angle and time zone | `src_global/solar.f90`, `solarang`, `time_zone` | 55–181, 201–268 |
| Initial root fractions and water stores | `src_sechiba/hydrol.f90`, `hydrol_var_init`, `hydrol_alma` | 4097–4143, 9506–9575 |
| Residual water redistribution | `src_sechiba/hydrol.f90`, `hydrol_soil_smooth_under_mcr` | 7666–7755 |
| Layer water, dynamic root fractions and water stress | `src_sechiba/hydrol.f90`, `hydrol_soil` | 6473–6546, 6584–6727 |
| Salinity, flooding, water availability, canopy layers and photosynthesis | `src_sechiba/diffuco.f90`, `diffuco_main`, `diffuco_trans_co2` | 445–623, 2214–2234, 2358–2400, 2409, 2524, 2821–2827, 2865–2867, 2897, 2919 |
| Leaf area and cover | `src_stomate/stomate_lai.f90`, `setlai` and `src_sechiba/slowproc.f90`, `slowproc_veget` | 80–86, 2895 |
| Leaf-age transfer and weighting of photosynthetic capacity | `src_stomate/stomate_vmax.f90`, `vmax` | 186–363 |
| Read and update photosynthetic capacity | `src_stomate/stomate_io.f90`, `readstart` and `src_stomate/stomate.f90`, `stomate_main` | 1737–1743, 4567–4570 |
| Initialize empty pools | `src_parameters/pft_parameters.f90`, `pft_parameters_init` | 519–521 |
| Sapling mass and maximum diameter | `src_stomate/stomate_data.f90`, `data` | 254–291, 334–347, 381–402 |
| Initial plant density and stock | `src_stomate/stomate_prescribe.f90`, `prescribe` | 139–285 |
| Constant mortality | `src_stomate/lpj_gap.f90`, `gap` | 177–238, 277–285 |
| Live pools, litter and annual-history inputs | `src_stomate/stomate_lpj.f90`, `StomateLpj` | 1616–1635, 1677, 1701–1711 |
| Leaf fractions, resource and leaf limits, residual root allocation | `src_stomate/stomate_alloc.f90`, `alloc` | 563–600, 654–750, 800–816 |
| Maintenance, allocation, correction of negative pools and new leaf fractions | `src_stomate/stomate_npp.f90`, `npp_calc` | 280–294, 314–387, 447–530, 545–592 |
| Allocation and NPP partition outputs | `src_stomate/stomate_npp.f90`, `npp_calc` | 681–695 |
| Leaf, root and fruit losses | `src_stomate/stomate_turnover.f90`, `turn` | 480–543, 569–665, 712–720 |
| Sapwood conversion | `src_stomate/stomate_turnover.f90`, `turn` | 841–925 |
