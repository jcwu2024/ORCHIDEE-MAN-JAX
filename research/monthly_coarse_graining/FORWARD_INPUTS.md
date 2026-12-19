# 48-year confirmation physical inputs

This preparation stage uses the signed second spatial-confirmation panel.
Its selection SHA-256 is
`3ef8b59ee1f550097f663d0090fb8af2c668799e855dd7a62c5f0e23f1aa11b6` and its
input report SHA-256 is
`3fee8dffe27ae9315044a42b0fae5f9a7d1dea7d261e1c8953f237581d9cf9a4`.
All 16 sites retain their exact confirmation order. The new interval is
1963–2010, 17,520 no-leap calendar days and 840,960 half-hours. Each site
begins at its original C108 1962 year-end source clock 35,040 and has a target
end clock of 876,000. The accepted physical source tree is
`6219279e75803ed1d36847771e56e18689a55001`.

## Preparation and independent verification

Each site runs the original public `compact_driver` command with 48 annual
counts of 365 days, followed by the original `compact_package` command. No
physical or learned trajectory is integrated and no label or inverse data
enter these commands. The public driver uses the native DIM2 source and
annual handoff (`jax_orchidee/driver/orchestration.py` 3489–3536 and
11670–11745, as audited in `LONG_PANEL.md`). It reads and hashes every
original annual forcing file and checks the native source timestamps,
first-day forcing and CO2. The original package loader independently checks
the historical packet, physical deck, compiled inputs and numeric roundtrip.

The supervisor compares the entire 1963–1968 weather metadata and every
numeric atmospheric and initial field exactly against the signed six-year
confirmation package. It reapplies `compact_driver.validate` to all 48 years,
including the warm, no-snow domain, checks every annual first-day fingerprint
with `archive_panel.verify_first_fields`, and checks every half-hour source
clock and annual CO2 against the original text source. CO2 provenance is
`jax_orchidee/driver/domain.py` 1266–1286. Initial physical parameters,
independent ARJV, soil texture and original start clock remain fixed.
The original forcing file signatures and configuration/CO2 fingerprints are
bound across preparation and checked again on readback, while the large
forcing SHA-256 values are those computed by each unchanged public driver.

## Reproduction

Run from the research checkout `research/efficient-differentiable-hybrid`
in ORCJAX. `$x` is the existing `shared_20261219` experiment directory.
The two invocations may run concurrently on distinct CPU cores, each with
the same source panel and output directory. All BLAS thread counts and
`PJRT_NPROC` are one, with float64 CPU execution.

```powershell
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.forward_inputs `
  --root E:/ORCHIDEE-MAN-JAX --cache tmp/horizon_20261219/cache `
  --panel "$x/confirmation/panel" --output "$x/forward/inputs" --cpu 2 --shard 0

conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.forward_inputs `
  --root E:/ORCHIDEE-MAN-JAX --cache tmp/horizon_20261219/cache `
  --panel "$x/confirmation/panel" --output "$x/forward/inputs" --cpu 8 --shard 1
```

Each shard processes the eight original indices with `index % 2 == shard`.
To check startup on just the first fixed site of a shard, add
`--stop-after 1` to that invocation. Removing the limit continues the same
fixed order. Existing signed station receipts are verified and reused.
Independent site locks prevent two supervisors from overwriting the same
station. There is no common mutable run report. Each public child waits for
available virtual memory above 9 GiB and is monitored against a 4.5 GiB peak
working-set cap. Child logs, exit status, sampled CPU time, elapsed wall time,
reported CPU cost and peak memory are retained.

## Output and recovery

`$output/cases/<site>` is a standard self-contained compact physical input
package with its exact original `used_run.def`, initial NPZ, case metadata,
export receipt and embedded 48-year weather. The public weather command's
output, original logs and attempt receipts remain in `weather/`, `logs/`
and `attempts/`. Only successful child exits with verified numeric artifacts
can lead to station admission. A pre-existing unfinished attempt is retained
as a failed station if its prior process had been interrupted. A final case
is never created by accepting an unreceipted partial artifact. Fixed sites
are never replaced and the calendar is never shortened.

The atomic terminal file `$output/receipts/<site>.json` records `admitted`,
`excluded` or `failed` and binds the exact signed parent station and original
bundle, fixed target years and clocks, source hashes, attempt hashes and
costs. Admitted receipts also carry the new case, weather, initial, deck
and export SHA-256 values and exact comparison report. A known failure of the
original warm-domain gate is an exclusion. Other failures retain the original
exception and public log. The terminal receipt is required even when no
numeric package was admitted.

For downstream readers, `forward_inputs.read_site(panel, output, site)`
returns the verified terminal receipt and its SHA-256. It is read-only,
rechecks the signed parent input and independent site provenance, verifies
all completed attempt logs and numeric destinations, and repeats the full
weather and initial comparison for admitted cases. An absent terminal
receipt remains pending. Both originally frozen input signatures remain
untouched.
