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

## 冻结后的独立交付和运行复核

早期开发包如需原样复算，取提交 95a165c1 中的打包程序。其后只调整了源码排版和 RUN.txt 的提示文字。旧版包仍按当时源码校验。以下三个新包使用 daily_bundle.py 的 SHA-256 02ab4ba2f9269c6b00208868ec64d4ebfcc18dd99b2875c16306ff7b4752f595，均核对了[冻结清单](SPATIAL_FREEZE.md)。独立是指运行时只用数值初态、天气、权重及随附清单，仍需要研究分支源码、Git 工作树和 ORCJAX 环境。日预报和[观测入口](HYBRID_OBSERVE.md)均不访问教师轨迹、原训练目录、面板或外部冻结文件。

以下相对目录在 shared_20261219/independent 下。每个包有七个载荷文件及 manifest.json。表中给出七个文件的字节数。全长运行固定 block=365，含天气，每次同步调用两遍，执行核秒不含编译。进程核秒含两遍、加载、编译和写盘。CPU12、4、2 分别为三行逻辑核，不能跨行算加速倍数。

| 目录 | 站点 | 权重 | 日数 | 载荷字节 | 两次执行核秒 | 进程核秒 | 峰值 MiB |
|---|---|---|---:|---:|---|---:|---:|
| rooted-48y | 021 训练站 | roots_joint | 17520 | 26033058 | 3.70 / 3.78 | 12.00 | 572 |
| rooted-6y | 131 测试站 | roots_joint | 2190 | 3521982 | 0.47 / 0.50 | 4.89 | 436 |
| joint-6y | 021 训练站 | joint | 2190 | 3528681 | 0.44 / 0.39 | 8.23 | 459 |

[核验程序](bundle_compare.py)先检查权重、源代码、气象初态清单、原评估或长窗求导报告和文件摘要，再比较逐字段数值、类型和字节。三个包均从中点落盘并启动新进程恢复，源时钟连续，分段拼接后与整段的 27 个日字段逐位一致，终态也逐位一致。两种六年包与原评估 base 全部日表和终态逐位一致。48 年包与 long_gradients/roots_joint-021 保存的日表逐位一致，共 560640 个数。原长窗求导报告没有另存终态文件，故与该报告只比较日表。分段终态仍独立比较了 17 个字段共 114 个值。

| 目录 | manifest.json SHA-256 | checked 下同名 run.json SHA-256 |
|---|---|---|
| rooted-48y | 19813d1c3696712f6d22f81ca55d24ddd7b4d0c3b410feefd3ad34f23c34eacd | d34deb2ad11ccf8dae3e4b6776e7000bc1049267e8e7c25eabaa0d89aede00a0 |
| rooted-6y | aa37710b8431efafafc804d7e886b8dee7d20cb26f3783ea79bf6cc8b3fe0e00 | bd469982f05e5af7c9c7384cd2b389d76719abfe791ae718334a1636858b11fc |
| joint-6y | d857904ba07ea6b2d8b6e01fbc199410fd8675c97471a4c919fe9b7b36d82ecb | 61cda961b366e4428fe38f4decb21dc2c17eaf9b383ae606628be77d38f541b5 |

在研究工作树、单核 ORCJAX x64 下，使用 [SHARED_TRAINING.md](SHARED_TRAINING.md) 的变量。完整复算时为每次另选新输出目录。下列示例仅最后一步证据复核需要原面板预测和冻结文件。

~~~powershell
$s="$x/independent/rooted-48y"
$b="$s/bundle"
$cache="tmp/horizon_20261219/cache"
conda run -n ORCJAX python -B -m "$m.daily_bundle" verify --root . --cache $cache --bundle $b --cpu 12
conda run -n ORCJAX python -B -m "$m.rooted_run" --root . --cache $cache --cpu 12 --case "$b/case" --fit "$b/fit" --step 730 --block 365 --repeats 2 --output "$x/repeat/rooted-48y-full"
conda run -n ORCJAX python -B -m "$m.bundle_compare" --root . --cache $cache --cpu 16 --series $s --reference "$x/long_gradients/roots_joint-021" --freeze "$x/decision/frozen.json" --output "$x/repeat/check48"
~~~

每个系列包含 bundle、full、head、tail。重做分段时，head 增加参数 --days 8760，tail 改为 --resume 指向 head，六年包的中点用 1095 天。两个六年包的复核来源分别为 test/roots_joint 和 train/joint，后者使用 daily_run。
