# Following a root-water discrepancy for 50 years

The [PFT14 forward comparison](../validation.md#forward-comparison) used
revision [`6a006d79`](https://github.com/jcwu2024/ORCHIDEE-MAN-JAX/commit/6a006d79808fc4a14f967239fd4938bc7e5ecbfe),
with Git tree `551ac6878b271fa4df1863bf7274e0a889b303d1` for
`jax_orchidee`. **598 of 669 sites passed directly.** The experiments below
investigate the 71 exceptions. A successful intervention leaves the
unmodified result in the original comparison.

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
`319.0-073.0`. The [083 comparison](pft14_growth_and_supply.md#how-long-did-a-single-root-adjustment-last-at-0830-1050)
illustrates a case where the early improvement did not persist.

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
