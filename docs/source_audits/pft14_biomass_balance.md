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

For each of the 69 unresolved sites, select the first year in which
any of the four annual values exceeded its original tolerance. The
selection uses annual means, even though the decomposition below uses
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
| Layer water, dynamic root fractions and water stress | `src_sechiba/hydrol.f90`, `hydrol_soil` | 6473–6521, 6584–6712 |
| Water availability for photosynthesis | `src_sechiba/diffuco.f90`, `diffuco_trans_co2` | 2358–2365 |
| Initialize empty pools | `src_parameters/pft_parameters.f90`, `pft_parameters_init` | 519–521 |
| Sapling mass and maximum diameter | `src_stomate/stomate_data.f90`, `data` | 254–291, 334–347, 381–402 |
| Initial plant density and stock | `src_stomate/stomate_prescribe.f90`, `prescribe` | 139–285 |
| Constant mortality | `src_stomate/lpj_gap.f90`, `gap` | 177–238, 277–285 |
| Live pools, litter and annual-history inputs | `src_stomate/stomate_lpj.f90`, `StomateLpj` | 1616–1635, 1677, 1701–1711 |
| Resource and leaf limits, residual root allocation | `src_stomate/stomate_alloc.f90`, `alloc` | 654–750, 800–816 |
| Maintenance, allocation and correction of negative pools | `src_stomate/stomate_npp.f90`, `npp_calc` | 280–294, 343–386, 448–530 |
| Allocation and NPP partition outputs | `src_stomate/stomate_npp.f90`, `npp_calc` | 681–695 |
| Leaf, root and fruit losses | `src_stomate/stomate_turnover.f90`, `turn` | 480–543, 600–627, 712–720 |
| Sapwood conversion | `src_stomate/stomate_turnover.f90`, `turn` | 841–925 |
