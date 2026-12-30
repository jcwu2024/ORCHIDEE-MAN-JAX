# 统一 Compact 对 D16 B 的两窗供数核验

仅限批准的 train 005.0-069.0（1961–1965）和 305.0-097.0（1966–1970）。仅为试制，不登记为教师。另从两份已签章年链取 331.0-067.0 的 1980 D88–90。归档位于项目根 `outputs/research/compact-physics/20261230-d16b-trial`，先看其中 README 和 SHA256SUMS。

- [make.py](make.py) 与 [free.sh](free.sh) 用 91d5806e 的观察工具调用 df0319fd。只读同版 669 的 train 签章，重建原驱动，305 取 dec[4]。普通和带采集各自从窗首积分，核年首日末、年末、日记录和第一次跨年文件恢复，保存完整 70 项。两窗均无雪、无相变，严守 D16 温度、水账等检查。
- [adapter.py](adapter.py) 与 [loss.sh](loss.sh) 用 ad130503 的脚本和 fa2231ed 的 D16。旧包独立验签。新来源按自己的签章核验，投影 45 项 column，继续用原 Reader.sample、model.begin、stack 与 objective。只验证初始化后的前向。登记、权重与归一化保持原样。脚本限定空闲测试节点一核和指定目录，禁止覆盖。现场执行命令与依赖身份留在归档 deploy 和 site 中。
- [audit.py](audit.py) 仅做本机轻量复读。固定原始凭据，校验实际导入的 99 个研究模块、旧包 29 件、新来源、组批与四个日历通道、各标签差异和三天事件。比较的 1e−8 是差异计数尺度，不是跨版本教师准入线。日末土温前 11 层和第 48 步重复。331 的旧 water_available 同时要求有光和有水，不能与新版仅看水的 supply_in 步数相减。

## 轻量复核

在注册的 Compact 研究树运行，需本机原归档和只读的固定 Hybrid 版本。若对方已更新，用独立的冻结源副本，不切换他人工作树。结果写入不存在的临时路径。无需远端积分或 JAX 编译。

```powershell
$h = 'C:/Users/admin/.codex/worktrees/monthly-coarse-graining/ORCHIDEE-MAN-JAX'
$p = 'E:/ORCHIDEE-MAN-JAX/outputs/research'
$z = "$p/compact-physics/20261230-d16b-trial"
$d = "$p/monthly_coarse_graining/d16_74fef2e4"
if ((git -C $h rev-parse HEAD) -ne 'fa2231ed1c584db0edca6d62fd53370de46f311b') {throw 'Hybrid pin'}
git -C $h diff --quiet fa2231ed -- research/monthly_coarse_graining
if ($LASTEXITCODE) {throw 'Hybrid paths differ'}
$env:PYTHONPATH = "$h;$(Get-Location)"
$env:ORCHIDEE_HYBRID_CAMPAIGN = 'atlas_f5e254c1'
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_ENABLE_X64 = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$dest = Join-Path $env:TEMP ('compact-d16-read-' + [guid]::NewGuid())
conda run -n ORCJAX python -B research/compact_physics/d16_trial/audit.py $z $d $h $dest
if ($LASTEXITCODE) {throw 'readback'}
foreach ($f in 'checks.json','events-331.tsv','field-deltas.tsv') {
  if ((Get-FileHash "$dest/$f").Hash -ne (Get-FileHash "$z/review-01/$f").Hash) {throw $f}
}
```

本机读回签名锁定当次 ORCJAX 环境。不同平台重建日历时，先查证据中的独立通道哈希，不能改写签章或以远端值替代本机输入。新来源接口应单独签发版本、入组表与状态来源，不能冒充旧版目录或套用旧教师的许可。
