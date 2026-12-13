# External Data Layout

The [input manifest](../manifests/paper_pft14_data.yaml) lists the required
files. Obtain the forcing, static data and site definitions separately.
Replace the example paths below with the locations of your datasets.

```bash
export ORCHIDEE_DATA_ROOT=/path/to/orchidee-data
export ORCHIDEE_REFERENCE_ROOT=/path/to/orchidee-reference
export ORCHIDEE_OUTPUT_ROOT="$PWD/outputs"
mkdir -p "$ORCHIDEE_OUTPUT_ROOT"
```

The default roots are `data/`, `reference/` and `outputs/` in the checkout.
Set the output variable explicitly when using it in shell commands.

```text
$ORCHIDEE_DATA_ROOT/
  forcing/
  forcing_VN/
  INPUTDIR_ZZ/
  MICT_BIOE/Input/

$ORCHIDEE_REFERENCE_ROOT/
  OUT/orc_calibrate_250919_sen/arg2_1.0/<landpoint>/...

$ORCHIDEE_OUTPUT_ROOT/
  checkpoints/
  acceptance/
  logs/
  xla_cache/
```

The default runner reads the site's `z1/used_run.def` from the
[reference layout](../reference/README.md). To supply the complete
configuration directly, use `--run-def`. Keep the forcing, effective
configuration and restart data consistent with the selected site.

Run `uv run --frozen orchidee-jax inventory --config configs/orchidee_man_250919.yaml`
to inspect the layout. Full Fortran references
are needed for acceptance, but not for a model run that starts from a supplied
JAX-compatible initial state and does not request reference comparison.
