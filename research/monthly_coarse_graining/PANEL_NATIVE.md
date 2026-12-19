# Frozen panel native physical return

`panel_native` takes the completed main shared inverse and frozen validation
selection. The first and second admitted test stations in the original roster
receive `mixed_lo-noise0` and `mixed_hi-noise0`, respectively. This assignment
precedes inspection of the inversion outcomes. Missing or failed inversions
produce a terminal receipt in the assigned slot.

The first annual day uses `delivery_capture.transition` from the original
1962 native checkpoint or verified preceding annual packet. The subsequent
days use `hybrid_run.later` with the identity multiplier, empty learned
payloads and 28-day blocks, including the final shorter block. Each year is
one separate invocation. The deck begins as the original historical native
deck and patches the four fitted PFT14 parameters at full float64 precision.
`native_return.effective` verifies the compiled STOMATE and DIFFUCO inputs
before the first day, after annual initialization and before the remaining
compiled days. ARJV comes independently from the admitted native bundle.
Original source clock, annual CO2, forcing file SHA-256 and first-day forcing
hashes must match the frozen panel weather record. Daily NPP and live-carbon
closure must satisfy the native `1e-8` gate.

## Formal return

Run from the research checkout with the frozen panel and completed main
inverse paths. Start each slot with `--year 1963`; proceed with `1964` through
`1968` after the preceding receipt has completed. Each process uses the
authorized CPU and an existing compilation cache. For example,

```powershell
conda run -n ORCJAX python -m research.monthly_coarse_graining.panel_native `
  --root $root --panel $panel --run $inverse --freeze $frozen `
  --cache $cache --output $nativeOutput --slot 1 --year 1963 --cpu $cpu
```

The shared output directory contains `slot-1` and `slot-2`. Each slot has
its own immutable experiment contract and ordered annual receipt hashes in
`run.json`. Each year preserves the exact patched deck, first-day receipt,
ten-field daily ledger, native final restart and annual receipt. Annual
continuation checks every existing annual ledger and predecessor link before
loading the verified native pickle. Only trusted local archived restarts
should be used. A failed native year leaves its partial files and a terminal
failed receipt for that slot.

The annual receipts record comparison with the archived fitted compact
physical replay and mixed-arm truth, including maximum daily differences and
exact GPP-zero-day disagreements. The sixth annual process reports the full
six-year comparison, calibration and later physical scores against mixed
truth, native and compact fitted objective, and difference in objective.
Disagreement between compact and native fitted replay remains a reported
scientific result. Annual clock, effective parameters, restart and carbon
closure are strict execution gates.

## Training baseline control

The optional isolated original-parameter control uses only the admitted
training station `021.0-111.0` and the baseline label. It exercises the same
native annual first call and later compiled blocks without patching the deck.
Seven days or a full 365-day first year are supported. The original compact
baseline daily comparison must pass absolute tolerance `1e-8` and exact GPP
zero-day agreement. The following command uses a separate output directory.

```powershell
conda run -n ORCJAX python -m research.monthly_coarse_graining.panel_native `
  --root $root --panel $panel --cache $cache --output $controlOutput `
  --control --control-days 7 --year 1963 --cpu $cpu
```

## 训练站零改动对照

在正式测试前用原参数、完整 365 日运行 021.0-111.0 的 1963 年。研究树 HEAD 为 4a7db63a8bd9ff557c2779c0f0f5ee2724d39ac4，并使用同目录新增的 panel_native.py。完整交付物理驱动与既存原物理紧凑列逐日对比，最大绝差在 GPP 为 8.04e−12、NPP 为 7.58e−12 g C m⁻² d⁻¹，AGB 为 3.68e−13、BGB 为 2.61e−13 Mg 干物质 ha⁻¹。六量均通过原 1e−8 门，零 GPP 日无错位。两项呼吸最大绝差小于 6.64e−13。活体碳和 NPP 最大日收支残差分别为 5.88e−13、6.67e−16 g C m⁻²。该对照核对回代路径和原参数，不包含神经网络预测。

本机 Windows ORCJAX，CPU12 单线程，x64，沿用 [SHARED_TRAINING.md](SHARED_TRAINING.md) 变量，JAX 缓存 tmp/horizon_20261219/cache，XLA_FLAGS 未设置。将上面的 --control-days 改为 365，输出为 shared_20261219/native/pilot-021-full。使用 145.69 核秒、151.04 墙秒，峰值 7336.74 MiB。run.json 和 1963/year.json 摘要分别为 33bd4ed38ad8697c1c84bc88c6255c92f7849611563e017de7274f2450fda38a 和 68659b3e0f71831f6735d6c8f51852a46f01802b35741d6a5201a8a0ae954378。
