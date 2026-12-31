# Validation of the PFT14 mangrove model

The forward comparison asks whether the JAX port reproduces the Fortran
simulation. The derivative checks ask how accurately the port propagates
a change in a parameter. Both use 64-bit arithmetic on CPUs. Evaluating
predictions against field observations is a separate question.

## Forward comparison

At revision [`6a006d79`](https://github.com/jcwu2024/ORCHIDEE-MAN-JAX/commit/6a006d79808fc4a14f967239fd4938bc7e5ecbfe),
each [site](../manifests/landpoints_669.json) started from the paper's cold
initialization in 1961 and carried its own model state through 2010.
Annual PFT14 outputs were compared with the corresponding archived
Fortran history files. The comparison covers 33,450 site-years and
133,800 annual values.

| Quantity | Annual statistic | Unit |
| --- | --- | --- |
| Gross and net primary productivity (GPP, NPP) | Mean daily carbon flux | g C m⁻² d⁻¹ of PFT area |
| Aboveground and belowground biomass (AGB, BGB) | Mean daily dry biomass | Mg dry matter ha⁻¹ |

For an annual Fortran value `F`, the allowed absolute difference is
`1e-5 + 1e-3 × abs(F)` in the units above. For each of the four 50-year
series, absolute normalized bias and normalized RMSE must each be at most
`1e-3`. All years and variables must meet the criteria for a site to pass.

**598 of 669 sites passed directly.** Controlled comparisons traced the
discrepancies at three of the 71 sites outside tolerance (`185.0-097.0`,
`305.0-073.0` and `319.0-073.0`) to floating-point differences near the
wilting threshold. These changed which soil layers could supply water to
roots and affected later carbon fluxes. At each site, restoring the
measured root fractions once and letting the model evolve freely brought
all affected annual values within tolerance. At 319, an independent
[test of the preceding water update](source_audits/pft14_biomass_balance.md#following-single-interventions-to-2010)
gave the same result. A [fourth test at 315.0-057.0](source_audits/pft14_whole_site.md)
recomputed the root fractions on the same JAX water profile using
separate rounding. Applying that vector once in 1991 resolved all 79
annual discrepancies through 2010.

At [073.0-115.0](source_audits/pft14_whole_site.md#hydraulic-coefficients-at-0730-1150),
the models selected adjacent rows of a hydraulic lookup table. A single
change to the incoming soil moisture in 1965 resolved all 146 annual
discrepancies through 2010. The experiment identified how the table
amplified a small difference. The origin of that incoming difference
remains unknown.

At [083.0-117.0](source_audits/pft14_physical_review.md), restoring a
measured dry soil profile once in 2008 resolved all seven annual
discrepancies through 2010. The incoming moisture difference affected
water supply after rewetting. Its origin is also unknown. The same
test at 317.0-077.0 introduced a new annual discrepancy.
These six explanations leave **65 sites unresolved**. The original
598 direct passes remain unchanged.

The finer diagnostic limit, `2e-6 + 1e-7 × abs(F)`, highlights differences in
individual fields for investigation. A diagnostic exceedance alone does not
change the scientific result. A separate strict-mode rerun can help isolate
a difference between execution modes. See the [criteria](source_audits/paper_scientific_acceptance_policy.md)
and [validation commands](running.md#validate-landpoints).

### Long-term biomass

Across the 33,450 site-years, the mean absolute difference in annual
biomass was **0.0310 Mg dry matter ha⁻¹ for AGB** and **0.0113 Mg dry
matter ha⁻¹ for BGB**. The same six sites accounted for 75.6% of the
squared AGB differences and 67.6% of the squared BGB differences. Each
site-year carries equal weight in these statistics. Local differences can
be much larger than the mean.

At all six sites, heartwood was the largest contributor at the peak
annual biomass discrepancy. A [separate stock balance](source_audits/pft14_biomass_balance.md)
checks whether sapwood conversion, mortality and year-to-year carry
account for the reported heartwood stocks. It closes within the numerical
precision of the archived data. The supply of carbon to sapwood can still
differ between the simulations.

**Annual mean biomass and net growth answer different questions.** At
255.0-101.0 in 1990, both annual biomass means met their limits, yet
the increase in aboveground biomass between successive year-ends was
0.809 Mg dry matter ha⁻¹ greater in JAX. Among the 68 sites under review
before the fourth attribution, seven had opposite signs for AGB or BGB
growth in 2010. None of the 456
directly passing sites with eligible endpoint records showed that pattern
in 2010. The [growth and water supply audit](source_audits/pft14_growth_and_supply.md)
separates measured endpoints, conditional bounds and short process tests.

At [083.0-105.0](source_audits/pft14_growth_and_supply.md#how-long-did-a-single-root-adjustment-last-at-0830-1050),
restoring the Fortran root weights once in 1975 brought all four annual
indicators within tolerance through 1990. GPP and NPP diverged again
in 1991. Continuing to 2010 recovered 47 of 119 annual exceptions and
introduced one new exception. Both biomass pools still decreased in 2010
while the Fortran reference increased. The site remains unresolved.

## Derivative checks

The derivative experiments used a later revision,
[`29a2b316`](https://github.com/jcwu2024/ORCHIDEE-MAN-JAX/commit/29a2b31647623cdfbad0cc15b16e6e4370aed0d5),
with JAX and jaxlib 0.10.1. The full 669-site comparison has not been
repeated on that revision.

- **Annual derivatives.** At `359.0-071.0`, the 1963 simulation started from
  a fixed end-of-1962 state. Forward-mode differentiation gave 16 sensitivities
  of the four annual outputs to `vcmax25`, `maint_resp_slope_c`, `alloc_min`
  and `residence_time`. Same-revision central differences were computed
  for `vcmax25` (±0.01%) and `alloc_min` (±0.05%). Relative differences for
  `vcmax25` ranged from 0.267% to 0.517%. The maximum absolute difference for
  `alloc_min` was 6.43 × 10⁻¹¹ in the corresponding derivative units.
- **Reverse mode.** Short windows tested carbon fluxes across a year boundary
  and biomass over two days. Year-long reverse-mode gradients and derivatives
  across all sites remain untested.
- **Synthetic update.** At sites 359, 109 and 185, a single update of four
  shared parameters reduced a two-day synthetic loss by 58.57%. The targets
  were generated by the model. The experiment measures local optimization
  behaviour on these windows.

### Recalculate the tables

From the repository root, run the following with Python 3.10 or later.

```bash
python -B docs/source_audits/pft14_gradient_cpu_readback.py
```

The [script](source_audits/pft14_gradient_cpu_readback.py) uses the
[CPU results](source_audits/pft14_gradient_cpu_pairs.json) and
[earlier finite-difference experiments](source_audits/pft14_gradient_annual_pairs.json).
It recomputes slopes, discrepancies and losses from the stored values.
The [detailed methods in Chinese](source_audits/pft14_gradient_validation.md)
give the parameter scales, perturbations and version of each experiment.
Reproducing the underlying trajectories requires the [external inputs](data-layout.md)
and matching initial states.

## Process-level evidence

The [source audits](source_audits/README.md) describe which Fortran routines,
states and conditions were checked. A match on annual summaries establishes
agreement only for the tested outputs and forcing histories.
