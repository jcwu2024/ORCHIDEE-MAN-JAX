# Second spatial-confirmation physical inputs

Run from `research/efficient-differentiable-hybrid` in the monthly research
checkout after `confirm_protocol` has sealed the new 16-site `selection.json`.
The preparation command uses the original read-only data root, ORCJAX CPU14,
float64, one PJRT process and single-threaded BLAS.

```powershell
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.confirm_inputs `
  --root E:/ORCHIDEE-MAN-JAX --panel $panel --cache tmp/horizon_20261219/cache --cpu 14
```

`$panel` is the new `shared_20261219/confirmation/panel` output directory.
The exact 16 stations and their order come from `confirm_protocol.read`.
The supervisor checks the selection digest and fixed research source before
processing. It verifies the recorded C108 source manifest and hashes the
original annual forcing and configuration. Each site uses independent child
processes for historical bundle recovery and native input preparation. The
historical stage reuses `compact_archive.archive_records` and `admit`, which
check archive and member SHA-256, source checkpoint identity, the 1961–1962
prehistory, restart cursor, PFT fractions, soil class, and original deck
parameters including ARJV.

The case stage reuses `archive_panel.worker` with group `confirm`. It runs the
existing source-domain checks, six original DIM2 annual clocks for 1963–1968,
effective annual CO2 and forcing field fingerprints, native initialization,
numeric package export, and exact public loader roundtrip. The first prepared
site also repeats the original public `compact_driver` and `compact_package`
commands and the existing `archive_panel.verify_control` exact comparison.
A failed ordinary control prevents publication of the completion marker. If
there are no physically admitted cases, the report records zero admitted and
the absent control explicitly.

The new panel has independent `archive/`, `bundles/`, `bundle-receipts/`,
`weather/`, `cases/` and `receipts/` directories. Every fixed station has a
terminal `receipts/<site>.json`, including historical admission failures.
Partial files are retained and interrupted stations are signed as failed.
Verified terminal stations are reused on reruns. The supervisor holds an OS
lock to prevent concurrent writes and retains `inputs-start.json` to bind the
frozen selection, physics sources, original historical source proof and annual
forcing receipt. Changed inputs or damaged completed artifacts fail closed.
Existing package directories are never overwritten and no new sites are
sampled after rejection.

At completion `inputs.json` binds the ordered receipt digest map for all 16
stations, bundle receipts, counts, source hashes, and recorded CPU, wall and
memory costs. Original native restarts, case and weather metadata, both weather
copies and numeric package hashes are checked again before publishing
`inputs-complete.json` containing the SHA-256 of `inputs.json`. Failed workers
without resource receipts retain their known exit code and elapsed wall time.
Existing signed reports are verified on rerun. This preparation stage produces
physical inputs and does not integrate model trajectories or read labels.
