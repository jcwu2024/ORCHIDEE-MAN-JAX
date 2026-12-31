# Does the same change to soil water arithmetic work across sites?

**None of the seven sites passed the complete 50-year comparison.**
Each had previously responded to a one-time change that delayed its
first annual discrepancy. We tested whether changing how water is
redistributed at every eligible half-hour would sustain the improvement.
The experiment also recovered every annual value at a previously
explained site, `315.0-057.0`. This control adds no new site to the
[whole-site count](pft14_whole_site.md).

## Fifty years without reference inputs

The baseline was the published comparison at
[`6a006d79`](https://github.com/jcwu2024/ORCHIDEE-MAN-JAX/commit/6a006d79808fc4a14f967239fd4938bc7e5ecbfe)
(C108). The trial started in 1961 with no restart files and used its
own state through 2010. We changed the arithmetic of water transfers
between mineral soil nodes on tile 4. The same rule applied even when
the two runs would already agree. It used only the current simulated
profile and geometry. Reference values were used for evaluation.

All eight two-year unmodified controls matched the 28 annual fields and
the signatures of the 369 year-end arrays in both 1961 and 1962. The
eight-day checks at `249.0-111.0` and a directly passing site,
`031.0-073.0`, included an uninstrumented run and a no-change run.
The annual comparison uses the archived baseline beyond the two-year
checks. All scores use the [original tolerances](paper_scientific_acceptance_policy.md).

| Site | First failing year, baseline → trial | Restored | Still outside | Newly outside | Series passing, baseline → trial |
| --- | --- | ---: | ---: | ---: | ---: |
| 237.0-117.0 | 1981 → 1980 | 9 | 66 | 11 | 0 → 0 |
| 247.0-113.0 | 1964 → 1964 | 0 | 173 | 1 | 0 → 0 |
| 249.0-111.0 | 1967 → 1967 | 3 | 153 | 12 | 0 → 0 |
| 251.0-111.0 | 1992 → 1992 | 0 | 69 | 0 | 0 → 0 |
| 303.0-071.0 | 2007 → 1974 | 0 | 7 | 125 | 2 → 0 |
| 305.0-079.0 | 1974 → 1974 | 17 | 98 | 15 | 0 → 0 |
| 329.0-067.0 | 1990 → 1990 | 0 | 6 | 0 | 4 → 4 |
| **Seven sites** | | **29** | **572** | **164** | **6 → 4 of 28** |
| 315.0-057.0 (control) | 1991 → none | 79 | 0 | 0 | 0 → 4 |

Each site contributes 200 annual values and four complete series. A
further 635 values at the seven sites stayed within tolerance. The
separate numerical checks passed in 4,727 of 9,800 cases at baseline and
3,873 in the trial. The degradation was concentrated at `303.0-071.0`.
There the **end-of-2010** aboveground biomass error rose from +0.00171
to +0.27277 Mg dry matter per hectare. The table uses annual averages,
which measure a different quantity.

Daily records qualify the annual results. For example, at
`237.0-117.0` in 1990 the trial passed the annual NPP criterion, but
eight days differed in whether GPP was positive. Positive and negative
daily NPP differences summed to +0.31228 and −0.30427 g C m⁻². At
`315.0-057.0` the sum of absolute daily NPP differences in 1991 fell
from 3.216 to 1.58 × 10⁻⁸ g C m⁻². We had daily Fortran results for
102 site-years, including 12 with matching baseline daily records.
Those samples cannot establish agreement on every day.

## Where the difference enters

For each site we paired a native Fortran window with a C108 window at
the same half-hours. The windows cover 4,032 steps per implementation,
including 1,008 at the control site. Each observed JAX window matched
its unobserved daily values and final state and the 15 or 18 available
half-hour arrays from the earlier run. We retained the two sets of
inputs separately, including the masks, prior roots, moisture and ice
profiles, wilting thresholds and clock.

We used a wider set of 385,440 native half-hours to identify sensitive
steps. Exchanging multiplication and division changed at least one
node at 6,703 steps. Evaluating the compiled arithmetic below on those
same inputs changed a node at 13,471 steps. Both counts describe
projections from Fortran inputs. Only the paired windows allowed us to
check the calculation against both implementations' actual inputs.

For a deficit `u` and two cell widths `a` and `b`, let `R` denote
binary64 rounding to nearest with ties to even. We evaluated both
rules on each implementation's own input, with the same node order
and dry-state comparison.

- **S**, the trial, updates the receiving node `x` with
  `R(x − R(R(u × a) / b))`.
- **C**, the evaluation consistent with the compiled baseline, gives
  `R(x − u × R(a / b))`. The multiplication and subtraction share a
  rounding.

Both passes and the final surface correction are included. For all
8,064 inputs the respective evaluation matched all eleven recorded
node values and the dry flag. Surface excess also matched where
recorded on the JAX side. Fortran did not record this auxiliary.
An independently compiled component supported the evaluation order.
We do not have the instruction trace of the historical binaries.

On the seven sites, write the observed node difference as
`C(J) − S(F) = [C(J) − S(J)] + [S(J) − S(F)]`, where J and F are the
two measured input profiles. Of 29,784 differing node values, 29,336
had zero local contribution and 448 had both contributions. Changing
the arithmetic alone changed one or more nodes at 97 of 3,024 steps
on J and 84 on F. Neither test changed which layers carried roots or
whether supply exceeded 10⁻⁸ **at that step**. Each incoming profile
already differed at the first paired step. Accumulation before and
after these windows remains possible.

Two third-layer root comparisons show why a threshold crossing alone
cannot identify its cause. The table reports whether the normalized
root fraction was positive. The measured output was read back at
the next half-hour in each implementation. In both examples, the
observed moisture margins in layer 3 were zero on one side and one
representable spacing (5.55 × 10⁻¹⁷ mm) on the other.

| Site and source step | F input, S | F input, C | J input, S | J input, C |
| --- | --- | --- | --- | --- |
| 315.0-057.0, 526510 | No | No | No | Yes |
| 303.0-071.0, 789170 | Yes | Yes | No | No |

At 315 the arithmetic on J is sufficient to change whether the layer
can take up water later. At 303 both evaluations retain the split
between incoming profiles. The long-run effect of repeatedly changing
the arithmetic at 303 cannot be attributed to that individual step.

A [wider test on recorded input profiles](pft14_physical_review.md#where-the-arithmetic-test-stops)
found a dry-column case in which the final water deduction matched a
separate product rounding. The arithmetic identified in the paired
examples above has a limited range of application.

## Reproduce the checks

Run `python docs/source_audits/pft14_recurring_check.py` from the
repository root with Python 3.11 or later. The [checker](pft14_recurring_check.py)
uses exact fractions and explicit rounding for the two
[paired events](pft14_recurring_water.json), checks the writes and next
reads, and scores the [signed annual differences](pft14_recurring_water.csv).
The magnitude of each reference follows from its original annual limit.
The JSON also records the window counts and archive digests. Rechecking
the other time steps or running the full model requires the original
inputs and archives.

See ORCHIDEE `src_sechiba/hydrol.f90`, `hydrol_soil_smooth_under_mcr`
lines 7666–7755 and `hydrol_soil` lines 6492–6534, 6585–6601 and
6638–6695. The corresponding C108 code is in
[`jax_orchidee/sechiba/hydrol.py`](https://github.com/jcwu2024/ORCHIDEE-MAN-JAX/blob/6a006d79808fc4a14f967239fd4938bc7e5ecbfe/jax_orchidee/sechiba/hydrol.py),
lines 13248–13337, 7287–7317 and 7467–7628.
