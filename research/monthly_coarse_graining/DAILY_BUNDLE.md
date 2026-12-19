# Independent daily and rooted forecast bundle

`daily_bundle.py` packages one completed shared-model checkpoint and one
independently supplied `compact_package` numerical case. The portable
delivery is made of the original named numerical initial state, original
atmospheric NPZ, original selected weight NPZ, and the metadata needed by
the existing `daily_run` or `rooted_run` entry point. The outputs are
forecasts produced from weather and an initial state. The package does
not require native restart pickles, training examples, site labels,
validation/test references, native forcing files, optimizer state,
training histories, or an expanded training directory.

## Build and check

Run from the research checkout with ORCJAX, JAX x64 and CPU, setting
`PJRT_NPROC`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and
`MKL_NUM_THREADS` to one. For an explicitly unfrozen development bundle:

```text
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.daily_bundle pack \
  --root . --cache <task-cache> --cpu 22 --backend daily \
  --fit <cohort/joint> --case <compact-case> --output <new-delivery>
```

`--backend rooted` selects the native rooted checkpoint loader and
forecast. The packager always takes the last completed training step.
It validates the real training `complete.json`, original report SHA,
selected weight SHA, source decoder versions, training partition and
physical tree. It restores the selected original numeric weights through
the existing backend loader before publishing the bundle. The original
training run and candidate are recorded by their verified receipts.

For a formally frozen candidate, supply `--freeze <frozen.json>`.
The original training receipt, backend, physical tree, current evaluator
source and selection protocol must exactly match the frozen authorization
from `shared_selection`. The package records the authorized candidate
name, decision winner, original freeze SHA, validation-report SHA and
selection source SHA. A registered benchmark can also be packaged when
its exact candidate fingerprint occurs in the authorized list. The
packager reads the freeze registration itself and does not open the
validation reports or scored site data. Without `--freeze` the manifest
explicitly records `development-unfrozen`.

Verify the complete payload and public loader readback independently:

```text
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.daily_bundle verify \
  --root . --cache <task-cache> --cpu 22 --bundle <delivery>
```

When checking a frozen delivery, `--freeze <original-frozen.json>` can be
supplied again to authenticate its original selection receipt against the
same bytes. Without that external file, verification checks the stored
authorization receipt, current source/protocol, complete checksum list
and numeric packets. Record the manifest SHA printed by the packager
separately for later integrity checks.

## Contents and provenance

The complete delivery is exactly:

```text
case/case.json
case/initial.npz
case/weather/run.json
case/weather/atmosphere.npz
fit/run.json
fit/weights.npz
RUN.txt
manifest.json
```

`manifest.json` lists each payload's SHA256 and byte length, the physical
tree, original candidate fingerprint, authorization, source packager,
source-day count and direct CLI commands. The three NPZ files retain
their original bytes. The case/weather JSON files preserve all public
loader inputs while dropping export commands, native historical paths,
unused compact decoder data, and forcing-file paths. Their original and
derived SHA relationships are recorded in `manifest.case`. The
prepublication check loads this shortened case through
`compact_package.load` with the current physical and runtime source
identity, verifying the original weather clock, annual flags, initial
physical parameters, numerical state and forcing receipts.

`fit/run.json` is a derived description of just `completed`, `network`,
required decoder source hashes and the one chosen checkpoint. Both
original and derived receipts (same selected weight SHA and step, separate
report SHAs) are recorded along with the original completion marker SHA.
The output does not contain the original training report, its label paths,
optimizer files or a synthetic training completion marker. The minimal
report deliberately satisfies the existing public prediction loader.

Source cases may contain the original export metadata and the unused
compact package decoder if declared by that package's learned mode.
Only the physical initial state and weather enter the daily bundle. The
packer rejects unexpected case entries, unexpected numeric NPZ members,
duplicate archive names, path traversal, symlinks and Windows junctions.
It uses the source-backed named tuple schema including the three
compact-model dictionaries, and an exact atmospheric field list. A
label file attached to the case or an extra target array in either NPZ
fails admission. Source case metadata and training history are never
copied wholesale. The reconstruction uses the existing numeric-only
loads with `allow_pickle=False`. The delivery manifest is the last member
published in a new directory; a partial directory without the manifest
cannot pass verification.

## Direct forecast and continuation

The generated `RUN.txt` specifies the public entry point and selected
step. For daily forecasts it is equivalent to:

```text
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.daily_run \
  --root . --cache <task-cache> --cpu 22 \
  --case <delivery>/case --fit <delivery>/fit --step <selected-step> \
  --output <new-run> --block 365
```

The rooted delivery instead invokes `research.monthly_coarse_graining.rooted_run`.
An explicit `--days N` limits the run to N source days from the initial
clock. Continue with `--resume <previous-run>` and a new `--output`,
keeping the same delivery, step, parameter scales and block size if
reproducing a matched numerical control. Both existing runners verify
the previous physical/model/weight contract, state schema and exact
source clock before continuing.

For a user-supplied new initial state and weather, prepare a complete
numeric `compact_package` case on the same compatible physical source
tree and rerun the packager with `--case <new-case>`. A formally
authorized weight receipt remains tied to the selected model; an
independently chosen forecast case is not interpreted as a validation
or test cohort. Initial parameters, source clocks, warm-domain forcing
and the weather receipt must pass the physical case loader. The new
delivery has its own case receipt and payload SHA manifest. Do not change
files in a previously sealed delivery or use a different case to resume
its existing numeric state.

## Development delivery and matched six-year zero control

The independent development bundle at
`outputs/research/monthly_coarse_graining/shared_20261219/independent/bundle-joint-021/delivery/`
uses only the base numerical case of admitted training site `021.0-111.0`
and the completed `cohort/joint` last step 730 (seed 17, width 24, memory
48). Its status is `development-unfrozen`. The seven payload files total
3,528,680 bytes, including 44,043 bytes initial state, 3,236,800 bytes
atmosphere and 244,410 bytes weights. The original fit report SHA256 is
`e5c3010314d40471931c695cc99ec049eb97799e6dcdeeb5c89e6aea14876ff1`;
the derived 353-byte report SHA256 is
`341cf5ce6d6b799c4f1c85f7a37bc2ae230cdedc8e4844602dcf77612c206982`.
The unchanged numeric weights SHA256 is
`dfae9df2664c4912e5f566a77704ea83d73c9474bd312b5b6e91dcd7771ba300`.
The package and its separate verification agree on manifest SHA256
`851b5d26440d3120175b7e707309c207fc77aa825cb5b92d13682a3fc26d5c1e`.
The packager source SHA256 is
`b5ea23b3d4a7d3fc169190ab3ea64db44e4cf54a21084f05b97ee6c0f3dd054d`.
Both case JSON files are independently checksummed and the numeric
initial and forcing checksums are unchanged from the source case.

Four separate `daily_run` CLI forecasts use identical block size 365,
base physical parameters and the same selected weight packet. They run
from the research checkout (`--root .`) with ORCJAX on logical CPU 22,
x64 and one PJRT/BLAS thread. `whole`, `part-A`, and `part-B` take their
inputs exclusively from the published delivery. `original` separately
uses the original numerical case and fit directory for the zero-change
repackaging control. No run uses teacher labels or validation/test
scientific data.

| Forecast | Days | Source clocks | Synchronized CPU / wall (s) | Peak working set (MiB) |
| --- | ---: | --- | ---: | ---: |
| `whole` | 2190 | 35040–140160 | 1.1875 / 1.200905 | 455.16 |
| `part-A` | 1095 | 35040–87600 | 0.5 / 0.543873 | 402.98 |
| `part-B` (disk resume) | 1095 | 87600–140160 | 0.59375 / 0.721943 | 397.12 |
| `original` | 2190 | 35040–140160 | 0.984375 / 1.075665 | 410.52 |

The bundle forecast and original forecast match byte for byte in all
27 daily fields (70,080 values) and all 16 final-state fields (103
values). The independently restarted concatenation matches the complete
bundle forecast byte for byte in every daily field and final-state leaf.
All four maximum absolute differences are exactly zero. The restart
preserves the clock at day 1095, immediately before the 1966 opening;
the resumed manifest verifies the first segment's manifest SHA.

The whole forecast has GPP/NPP totals 6482.579763123929 and
3641.12083564934, final AGB/BGB 32.98385270102801 and 26.343892625765108,
and zero exact-zero GPP days. Live-carbon and NPP closure maxima are
`1.686484285556844e-12` and `8.881784197001252e-16` gC.
The pack, independent verification and four forecasts consume
42.765625 total CPU seconds, peaking at 455.16 MiB working set.
Preflight free virtual memory exceeds 9 GiB for each run, with the
minimum 10,108,452 KiB before the original-input run.

All forecast manifests, NPZ receipts, fieldwise comparisons and
preflight/timing records are under `bundle-joint-021/`. The comparison
record `comparison.json` has SHA256
`32ba57c87e5d148f012b4270008f387107355096ccae0076fbd34b290bfa1594`.
The portable tests exercise both actual checkpoint loader formats using
synthetic weights and a mocked case loader, frozen candidate admission,
proof of minimal description, changed weight rejection, label attachment
rejection, checkpoint path traversal and link/reparse metadata rejection.
Seven tests passed and the native symbolic-link test was skipped because
this Windows account could not create that link. Ruff passed. The real development package
and four forecast calls above additionally exercise the native case
loader with authentic numerical initial and weather data.
