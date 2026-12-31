# ORCHIDEE-MAN-JAX

[简体中文](README.zh-CN.md) · [Installation](docs/installation.md) · [Data](docs/data-layout.md) · [Running the model](docs/running.md) · [Validation](docs/validation.md)

ORCHIDEE-MAN-JAX is a differentiable implementation of the
[ORCHIDEE-MAN mangrove model](https://doi.org/10.1029/2025MS005185) in JAX.
It simulates how water availability, salinity and tides affect mangrove
photosynthesis, respiration and biomass. You can use it to compare simulations
with the original Fortran model and estimate how carbon fluxes and stocks
respond to model parameters.

The supported configuration is mangrove plant functional type 14 (PFT14).
Each grid cell runs independently. The model advances water and energy in
30-minute steps and updates vegetation carbon daily. It carries the resulting
state into the next year.

## Reproduce a result without model inputs

With Python 3.10 or later, recalculate the gradient
tables and synthetic loss from two small JSON files using the standard library.

```bash
git clone https://github.com/jcwu2024/ORCHIDEE-MAN-JAX.git
cd ORCHIDEE-MAN-JAX
python -B docs/source_audits/pft14_gradient_cpu_readback.py
```

In the output, `shared.total` gives the loss before and after one parameter
update across three sites. It decreases from **13.3155 to 5.5171**. This
calculation uses saved model outputs. Running the simulations requires the
external inputs below.

## Simulate one site

Use Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/). Install the
locked dependencies, then set the [data and output paths](docs/data-layout.md).
You will need the meteorological forcing, static fields and site configuration
listed in the [input manifest](manifests/paper_pft14_data.yaml).

```bash
uv sync --frozen
uv run --frozen orchidee-jax inventory --config configs/orchidee_man_250919.yaml
uv run --frozen orchidee-jax run --landpoint-id 001.0-071.0 \
  --start-year 1961 --years 1 --initial-state cold-start \
  --output "$ORCHIDEE_OUTPUT_ROOT/001.0-071.0-1961.json"
```

See the [run guide](docs/running.md) for checkpoints, multi-year simulations
and comparisons across the [669 sites](manifests/landpoints_669.json).

## Validation scope

| Experiment | Evidence |
| --- | --- |
| [Forward simulation, 1961–2010](docs/source_audits/pft14_whole_site.md) | 598 of 669 sites met the annual and time-series criteria for GPP, NPP and above- and belowground biomass. Separate tests explained the discrepancies at 6 of the remaining 71 sites. Four involved rounding near the wilting point. Two showed how [small differences in soil water](docs/source_audits/pft14_physical_review.md) affected subsequent growth, with the initial source still unknown. **65 sites remain unresolved.** |
| [Year-end biomass and growth](docs/source_audits/pft14_growth_and_supply.md) | In an earlier review of 68 sites with discrepancies, JAX and Fortran gave opposite signs for the 2009–2010 change in aboveground or belowground biomass at 7 sites. This comparison uses stocks at consecutive year-ends. |
| CPU differentiation | Four parameters and four annual outputs at one site, reverse-mode checks over short windows, and a two-day synthetic parameter update across three sites. |

The forward comparison predates the gradient checks. [Methods and limitations](docs/validation.md)
identify the code versions, units and tolerances for each experiment. The results
cover the tested PFT14 configurations and time windows.

## Model reference

Zhao, Z., et al. (2025). *ORCHIDEE-MAN: Incorporating Mangrove Processes in the
Global Vegetation Model of ORCHIDEE.* Journal of Advances in Modeling Earth
Systems, 17, e2025MS005185. [doi:10.1029/2025MS005185](https://doi.org/10.1029/2025MS005185)

The original Fortran source tree and scientific datasets are distributed
separately. This repository does not currently specify a software license.
