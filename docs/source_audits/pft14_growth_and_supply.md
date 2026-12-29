# Annual biomass, growth and water supply

[Validation overview](../validation.md) · [Derived data](pft14_forward_screen.json) · [Recalculation](pft14_forward_screen.py)

A close match in annual mean biomass can coexist with a different change in
stock during the year. This audit uses the 1961–2010 CPU comparison at
[`6a006d79`](https://github.com/jcwu2024/ORCHIDEE-MAN-JAX/commit/6a006d79808fc4a14f967239fd4938bc7e5ecbfe).
It keeps the [original criteria](paper_scientific_acceptance_policy.md)
and classifies sites using the unmodified runs. Of 669 sites, 598 passed
directly. The initial review traced [three of the 71 exceptions](pft14_biomass_balance.md#following-single-interventions-to-2010)
to amplification near the wilting point. This screen retains its original
**68-site cohort** selected for disagreement. It includes `315.0-057.0`,
which a [subsequent controlled experiment](pft14_whole_site.md) explained.

## Growth from year-end stocks

For each pool, let `e(t)` be the difference between JAX and Fortran
**year-end** dry biomass at year `t`. The difference in net growth from
one year-end to the next is `e(t) − e(t−1)`. AGB and BGB are in Mg dry
matter ha⁻¹. The annual acceptance checks use the means of daily stocks.

Both models have year-end records for 2009 and 2010 at all 68 sites.
In 2010, **7 of 68** showed opposing signs of net growth in at least one
pool. In six of the seven, the same pool differed by more than 0.1.
In all, 24 of 68 exceeded that magnitude in at least one pool.
For comparison, none of 456 directly passing sites with eligible
records showed an opposing sign. Their largest absolute differences
were 7.85 × 10⁻⁷ for AGB and 3.14 × 10⁻⁷ for BGB. These groups are
conditional on the original results and data availability.

The 0.1 cutoff prioritizes review. It has no role in acceptance.
Across the 68 sites, 57 first exceeded an annual limit on a flux alone
or on both fluxes. Three examples below have both year-end records
and meet **both annual biomass limits** in the indicated year. At least
one flux exceeded its limit in each case. All differences are JAX minus
Fortran. The mean columns divide the signed difference by the original
annual allowance, so a magnitude under one passes.

| Site and year | AGB mean / limit | BGB mean / limit | AGB growth difference | BGB growth difference |
| --- | ---: | ---: | ---: | ---: |
| 085.0-105.0, 2008 | +0.216 | +0.913 | −1.38559 | −0.32177 |
| 255.0-101.0, 1990 | +0.140 | −0.366 | +0.80928 | +0.14520 |
| 313.0-077.0, 1996 | −0.077 | −0.213 | −0.29135 | −0.21082 |

### Coverage in the initial screen

The counts in this section and the next use the original set of available
endpoints, before the additional native runs described below.
There are 3,332 consecutive year-end pairs for 1962–2010. Of these, 351
have both reference endpoints, including endpoints from native reruns
checked against the published annual histories. The other 2,981 use
**conditional intervals**. Where a native year-end was unavailable, we
used the archived plant carbon balance and preserved uncertainty in
allocation, storage and the precision of the annual files.

* For aboveground biomass, bound annual additions by aboveground NPP
  less half the reserve allocation, fruit allocation, recorded aboveground
  litter losses and leaf and sapwood turnover. Convert mean daily carbon
  to dry biomass by multiplying by 365 × 0.02. Allow for rounding of
  each stored float32 mean. Where the unassigned balance is nonnegative,
  propagate lower limits forward and upper limits backward between
  measured stocks through 2009.
* For belowground biomass, subtract aboveground carbon including fruit
  and the range of possible reserve carbon from total live plant carbon.
  Bound changes over the interval itself to avoid counting uncertainty
  before its start twice. Intersect this range with the one from the
  endpoint bounds. Belowground NPP alone does not determine BGB growth.
* A difference is above the screen if the entire interval for either pool
  lies outside ±0.1. Both ranges must lie inside to count as within.
  Overlapping, unresolved cases are reported separately.

| Consecutive years of growth, grouped by the later year | Above | Within | Uncertain |
| --- | ---: | ---: | ---: |
| All four annual checks passed | 0 | 1,670 | 34 |
| Annual biomass passed, at least one flux outside | 9 | 364 | 8 |
| At least one annual biomass value outside | 495 | 719 | 33 |

Of the nine in the middle row, three are the measured examples above.
Six depend on the balance assumptions. Across all rows, 504 site-years
at 46 sites were flagged, including 29 with both reference endpoints.
These intervals serve to prioritize further measurements. They cannot
establish the cause of a disagreement.

### Does the growth difference persist over longer intervals?

For windows ending in 2010, divide the stock change difference by the
number of years before applying the 0.1 screen in Mg dry matter ha⁻¹ yr⁻¹.
This measures the average signed effect over the window. Individual years
can offset one another.

| Interval | Sites above | Within | Uncertain | Sites with both reference endpoints |
| --- | ---: | ---: | ---: | ---: |
| End of 2009 to end of 2010 | 24 | 44 | 0 | 68 |
| End of 2005 to end of 2010 | 15 | 52 | 1 | 1 |
| End of 1995 to end of 2010 | 10 | 58 | 0 | 2 |

Only two of the ten 15-year flags use measured endpoints. At 277.0-105.0
the 15-year cumulative AGB growth difference was +3.8403 Mg dry matter ha⁻¹.
At 313.0-077.0 it was −1.7047. The other eight flags depend on the
carbon balance assumptions above.

## Which signals distinguish sites?

We paired unresolved sites with directly passing sites using soil,
climate, productivity and calibration information. Each control was
evaluated in its partner's first year outside tolerance or the year
before. The paired results below require available records on both
sides. Matching is descriptive and does not estimate an error rate.

| Indicator | Unresolved | Direct | Three attributed cases |
| --- | ---: | ---: | ---: |
| Previous annual leaf carbon outside its diagnostic limit | 21/36 | 0/36 | 2/3 |
| A layer near wilting at the end of the first affected year | 9/37 | 11/37 | 2/3 |
| Different layers contributing positive water supply at either 2009 or 2010 year-end | 18/37 | 0/37 | 1/3 |
| Liquid water column differs by >0.001 mm at either year-end | 34/37 | 0/37 | 3/3 |

Proximity means a JAX layer (2–11) within 10⁻⁸ of wilting as a fraction
of available water between wilting and field capacity. The comparison
of contributing layers uses positive components of the supply factor
(`us`). Those components describe availability, not actual withdrawal.
The last two rows are **retrospective**. An endpoint difference could
be a consequence of earlier carbon or water differences. Neither row
locates the first divergent update.

## Checking individual transitions

We applied a previously fixed rule to seven first-exceedance years.
Compare daily GPP positivity. On days with positive GPP in both models,
also compare maintenance respiration against `TAX_MAX × GPP` and
canopy layer counts inferred from the preceding closing LAI. The
respiration test is a proxy because the daily output includes later
adjustments. Select every seven-day block containing a disagreement
and the remaining block with the largest sum of absolute daily NPP
differences. Day 1 counts in the full-year denominator and is outside
the blocks.

This selected **34 of 364 blocks** and captured 94.97% of pooled absolute
daily NPP differences. Mean coverage by site was 83.48%, ranging from
9.32% at 071.0-117.0 to nearly 100%. The rule found all seven peak
days and all 31 zero-versus-positive GPP days. It caught the first
daily GPP or NPP difference above 10⁻⁸ g C m⁻² of PFT area at just
three sites. This saves detailed inspection after the daily tables
exist. It does not reduce the work needed to generate those tables.

Six sites also have matched half-hour observations on days 2–365.
For these six, adding the recorder left all 24 daily fields and 369
year-end state arrays unchanged relative to the uninstrumented JAX
runs. Of 104,832 half-hours, 687 fell on different sides of the water
supply threshold (`humrel > 1e-8`). All 371 changes in GPP positivity
occurred in this subset. The layers with positive root weights agreed
throughout these windows. Only 145 of the 371 half-hour transitions fell
in the selected blocks. The evidence points to differences in water
availability even with the same set of rooted layers.

For the **23 days** with different GPP positivity at these six sites,
we replayed the native inputs, substituting the JAX supply factor at
the 78 half-hours where the water test differed. We summed GPP and
replayed the daily NPP calculation, holding the other native inputs
fixed. All 78 matched-input controls met the component tolerance.
In each case the reserve replenishment branch changed. Across the
23 days the sum of absolute NPP differences fell from **8.2110 to
0.00960 g C m⁻² of PFT area**. The calculation resets each day. It
demonstrates a local response and cannot establish why the soil profiles
first separated or how an altered trajectory would evolve over 50 years.
The eight remaining days belong to 231.0-115.0, which lacked matched
half-hour observations. Across the wider set of 779 C3 checks, 18
exceeded the component tolerance of `1e-14 + 1e-12 × abs(F)` (maximum absolute difference
2.80 × 10⁻¹⁴ g C m⁻² per half-hour). Those discrepancies remain recorded.

**How much of the annual difference is left?** Sum the local NPP changes
on the 23 days per site, divide each sum by 365 and subtract it from
the original signed annual gap. Keep all other days fixed. The remaining
gap has the opposite sign at all five affected sites. It is smaller
than the annual allowance at only two sites (223.0-069.0 and
227.0-075.0). Other days therefore offset part of the local response.
This arithmetic check cannot predict an annual rerun with feedback.
The data report the two terms in units of each site's allowance,
rounded to six decimal places.

The relevant native routines are `hydrol_soil` (hydrol.f90, lines
6473–6546 and 6584–6727), `diffuco_trans_co2` (diffuco.f90,
2353–2364 and 2621–2783) and `npp_calc` (stomate_npp.f90,
318–389 and 447–531). See the corresponding JAX implementations in
[HYDROL](../../jax_orchidee/sechiba/hydrol.py),
[DIFFUCO](../../jax_orchidee/sechiba/diffuco.py) and the
[carbon kernels](../../jax_orchidee/stomate/carbon_kernels.py).

## How long did a single root adjustment last at 083.0-105.0?

In 1975, JAX and Fortran first differed in which layers had positive root
weights on day 138 (half-hour step 251877). In the Fortran run, layers
8–11 were at the wilting point and retained their previous weights.
In JAX, water in layers 9–11 was just above this threshold, leaving
layer 8 with zero weight. On day 153, both profiles had water available
in layer 8. Only the Fortran run passed a positive water supply factor
to photosynthesis at step 252619. Given the same recorded inputs, both
root routines selected the same active layers and agreed on the supply
threshold at all 17,520 steps of 1975. In the replay, 80 individual
weights differed from the native record by more than the component
tolerance. These differences were consistent with the precision of the
text inputs. The first arithmetic cause of the water difference remains
unknown.

Both JAX runs started from the same historical state at the end of 1974.
At the end of day 141 of 1975 (step 252048), we replaced four root
weights in one run with the simultaneous Fortran values. Each run then
carried its own state forward without further adjustments. We used the
same [JAX source tree](https://github.com/jcwu2024/ORCHIDEE-MAN-JAX/tree/a944bcf6c8d677bf47e7bc95792ad61b48978304/jax_orchidee)
on Windows for 1975–1976 and on Linux from 1977, with CPU float64
and seven-day blocks. The control reproduced all 68 historical annual
decisions through 1991. Its largest absolute difference from the
historical annual values was below 8.3 × 10⁻¹¹ in the respective units.
At the end of 1991, 144 of 369 state arrays in the control differed from
the historical JAX record. The maximum liquid water difference in the
active soil column was 6.56 × 10⁻¹⁴ m³ m⁻³.

**All 46 annual discrepancies in 1975–1990 fell within tolerance after
the adjustment.** The other 18 values remained within tolerance.
Both fluxes exceeded their limits in 1991. We extended the comparison
from each run's own 1991 checkpoint through 2010. The control and
historical run gave the same 200 annual decisions, with some numerical
differences. The adjustment brought 47 of 119 historical exceptions
within tolerance, left 72 outside and introduced one additional exception
(1992 GPP). All four 50-year series still exceeded their limits.

The [initial comparison](pft14_083_root_pair.csv) used carbon-balance
intervals after 1976. A native continuation from the end of 1976 has
since reproduced all 16 available annual history fields for each year
through 2010. Both biomass stocks in 2009 and 2010 matched the archived
Fortran restarts. We can therefore use measured endpoints for the
[extended comparison](pft14_083_annual.csv). The adjustment reduced
the absolute growth error for both pools in every year from 1975
through 1990. In 1991 both growth errors increased, even though the
two mean biomass values remained within tolerance.

| Net change between year-ends (Mg dry matter ha⁻¹) | Fortran | Historical JAX | Control | Adjusted |
| --- | ---: | ---: | ---: | ---: |
| AGB, 1990–1991 | +1.49728 | +1.49098 | +1.49098 | +1.45734 |
| BGB, 1990–1991 | +0.36100 | +0.35903 | +0.35903 | +0.34781 |
| AGB, 1995–2010 | +56.90953 | +54.17889 | +54.20450 | +54.27752 |
| BGB, 1995–2010 | +17.38428 | +15.65716 | +15.66116 | +15.68093 |
| AGB, 2009–2010 | +4.73558 | −0.52192 | −0.49813 | −0.47408 |
| BGB, 2009–2010 | +1.02274 | −0.21461 | −0.21225 | −0.21776 |

### Why did the apparent recovery end?

For all 5,110 days from 1977 through 1990, adjusted JAX and the native
replay agreed on whether daily GPP was positive. At the end of 1990,
the adjusted run had 0.0000381 mm more liquid water in the active soil
column. The first disagreement after 1976 occurred on day 84 of 1991.
Six days differed that year.
The NPP effects largely cancelled on days 84 and 99 and again on days
108 and 109.

On **days 114–115**, the native run and the control both had zero GPP
and agreed on GPP, NPP and both respiration terms. Adjusted JAX had
positive GPP totalling only 1.21 × 10⁻⁷ g C m⁻² of PFT area. It charged
2.153 g C m⁻² more maintenance respiration. These two days account for
68% of the adjusted run's cumulative 1991 NPP difference of −3.168 g C m⁻²
relative to the native daily record. In an offline calculation, replacing
only daily GPP in the native NPP inputs changed NPP by −2.155 g C m⁻² on
these days. The calculation with unmodified inputs reproduced all 14,965
recorded NPP component values over the year.

This identifies the local respiration response. It leaves the upstream
cause of the second divergence open. In 2010 the adjusted run still
lost biomass in both pools while Fortran gained biomass. Its combined
growth difference was −6.45 Mg dry matter ha⁻¹. The NPP difference
alone was equivalent to −6.85 Mg dry matter ha⁻¹ before accounting for
changes in other pools and losses. The site remains unresolved.

## Recalculate the summaries

Run the following from the repository root with Python 3.11 or later.

```sh
python docs/source_audits/pft14_forward_screen.py
python docs/source_audits/pft14_083_check.py
```

The first script uses the original [screen data](pft14_forward_screen.json)
with counts, signed endpoint and growth differences,
seven annual summaries and 23 daily contrasts. For each day the residual
is the JAX minus Fortran NPP difference less the change in GPP and
the two signed respiration contributions. The script validates keys,
coverage and controls and recomputes the summaries from these derived
data. Regenerating the paired observations requires the original forcing,
parameters, restart files and process traces. Those archives are external
to the repository.

The second script checks 083 using the [annual differences](pft14_083_annual.csv),
[1991 carbon contrasts](pft14_083_windows.csv) and [normalizing sums and growth](pft14_083_summary.json).
`C`, `L` and `R` denote historical JAX, the linked unmodified control and the
single root adjustment. `ratio` divides an annual error by the original
allowance. `delta` and `end_delta` are annual mean and year-end errors.
The 1991 windows use double-precision process logs. Longer daily comparisons
use single-precision native output. Growth is the difference of two stocks,
without division by the number of years in the table above.
