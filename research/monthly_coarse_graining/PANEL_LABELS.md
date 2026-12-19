# Six-year panel physical labels

`panel_labels` reads the original frozen selection at
`outputs/research/monthly_coarse_graining/compact_20261219/panel/selection.json`
and the corresponding `panel/receipts/<site>.json`. The selection SHA-256 is
`9a10065cc71f78500422e11572a108bab9a6dfd1382f4b4b0d724045e89b3ef1`.
The loader waits for a terminal case receipt. Only a case with `admitted`
status and matching full site ID, group, selection digest, case and forcing
identities can generate labels. A pending case remains pending; an excluded
or failed case's reason is carried into a terminal label receipt.

Each admitted case uses the original `daily_labels.simulate` and
`compact_model.advance` with six full 365-day forcing years, 1963–1968, and
the original 1962-end state at source clock 35040. Train uses the physical
arms `base`, `vc90`, `vc110`, `slow_minus`, `slow_plus`; validation and test
use `base`, `mixed_lo`, `mixed_hi`. Each arm begins from its own copy of
the original admitted case initialization and applies `daily_labels.ARMS`
to its four physical physiological parameters. Each arm independently
passes the original checkify checks, `compact_run.audit` and
`daily_labels.validate`. The same compiled `daily_labels.simulate`
executable is reused while the input array structure, shape, dtype and
weak-type signature agree. The station parameters, state and atmosphere
remain dynamic inputs to that executable.

The per-station `panel/labels/<full-site-id>/run.json` retains the exact
`compact_package.SOURCES` and `compact_run` source digests and the original
`daily_labels` script identity, plus the site admission receipt and arm
plan. Every label NPZ is checked with the existing public `daily_fit.labels`
reader after writing. A station is complete only after all its prescribed
arms pass. `panel/label-receipts/<full-site-id>.json` publishes the terminal
status, label digests, input identity and byte count. The worker emits
station, group, arm and status. Test-group scientific values remain in the
original label archives for the eventual frozen evaluation.

An interrupted arm with a complete digest journal can recover its atomic
publication; previously completed arms are verified through the public
reader before continuing. A terminal station is skipped only after its
admission receipt, complete label metadata and NPZ hashes are checked.
Incomplete byte transactions without a digest journal are recorded as
explicit failures, preserving those bytes. A failed station is recorded
without replacing its site or modifying the physical checks. As further
case receipts arrive, the full-panel command schedules only those admitted
cases, prioritizing the frozen ordering among sites currently ready. The
`--only-site` flag permits execution up to a single complete station and
does not wait for the rest of the panel.

## Completed first station

At the current pause, `021.0-111.0` is the sole completed label station.
Its five train arms each provide 2,190 daily rows and 105,120 half-hour
intervals, so the first label station contains 10,950 arm-days. The other
sites have no label terminal receipts from this run.

Before running the original label generator, the ordinary public
`compact_run` control ran all 2,190 days from the identical case and
parameter packet. The baseline label readout passed `daily_labels.compare_base`
at the original absolute threshold of 1e-8 and exact discrete comparisons.
Every original daily floating field agreed exactly, so the maximum
absolute discrepancy was zero across all of the paired daily fields.
All five label arms passed the native domain and carbon/water/energy
checks and were successfully loaded through `daily_fit.labels`.

| Arm | Synchronized native run wall time (s) |
| --- | ---: |
| base | 21.70 |
| vc90 | 21.22 |
| vc110 | 20.74 |
| slow_minus | 21.28 |
| slow_plus | 19.67 |

The new label runner's measured wall time was 141.66 s, process CPU time
132.42 s, and peak working set 760.29 MiB on CPU 4, local Windows ORCJAX
Python, JAX 0.10.1 x64 with `PJRT_NPROC=1`. These timings include input
loading, compilation, five synchronized runs and publication checks through
the last arm manifest. The separate ordinary baseline completed in 53.40 s
wall, including compilation, with 18.78 s synchronized execution and
724.69 MiB peak working set. Label NPZs total 79,078,970 bytes.

Evidence below is relative to the `panel/` directory on `E:`.

| File | SHA-256 |
| --- | --- |
| `labels/021.0-111.0/run.json` | `124ec678da6a456155261544e18a27af4ea9769b2c0bdf15dd5ace0f57045987` |
| `labels/021.0-111.0/control/run.json` | `7548cf748cb14824b6f201cb37af9e3ecce3fa8ca030b2297a7abd51f34bc330` |
| `label-receipts/021.0-111.0.json` | `74c609e5fbeeecf1b1a755ee631e12084f39b60c0b3a161452192beb83f23f0f` |

The current research checkout HEAD recorded by the label run is
`163b8228471baf2008b63bf24490981c890bb310`; physical source tree
`6219279e75803ed1d36847771e56e18689a55001`. The executed original label
script digest is `b99ecb56770f215912476b99dfacac499ac51a6ab6a85a911e5c285f12ad16ab`,
and the panel wrapper is
`9d736ce2d063b79f4a85987d399e6acca15a2da1b6f8112071de7205d966eea0`.
Exact input digests and per-arm NPZ digests are in `run.json` and its
terminal receipt.

## Resume

From the research checkout, after resuming case preparation:

```powershell
$env:PJRT_NPROC='1'
$panel='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/compact_20261219/panel'
$cache='E:/ORCHIDEE-MAN-JAX/tmp/horizon_20261219/panel-labels'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.panel_labels --root 'E:/ORCHIDEE-MAN-JAX' --cache $cache --panel $panel --cpu 4
```

To continue a specified admitted site alone, append `--only-site` and its
full site identifier. The completed first site's independent ordinary
baseline is preserved under `labels/021.0-111.0/control/`.
Repeating the first station command with `--only-site 021.0-111.0`
was checked to return without re-running any arm, retaining the exact
label manifest digest. The task-specific compilation cache may be reused
on continuation. Three lightweight tests of the frozen arm plan, case
receipt states and transaction recovery passed on CPU 4 in 0.13 s; Ruff
check and format also passed.
