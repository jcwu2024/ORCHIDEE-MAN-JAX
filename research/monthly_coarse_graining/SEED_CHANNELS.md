# 哪类观测使错误参数显得更合适

这是[三种子对照](SEED_PROTOCOL.md)的补充解释。起点为 `1769d005`。已知道[原网络的首个结果](SCALE_BASE_RESULTS.md)和 29 站加宽的部分结果。记录本说明时，换种子训练已经开始。只在全部 24 个六年末步封存后读取原开发站的[配置选择](RESPONSE_CHOICES_PLAN.md)，不增加实验、样本或模型调用。不改观测权重、判据、预报、训练或独立检验。

## 用原来的代价解释原来的选择

在 29 和 58 站两种规模下，分别列出四种网络、三种种子对同一个站和同一个真值的 12 次选择。先看原参数正确时哪些站被反复调错，再看高、低两组联合干预。共有七个开发站可评，229 保留为物理失败。严格入口和有符号入口分列。12 次共享同一真值和气象，不能当作 12 个独立站。只用前三年 78 个合成观测量判断，后三年的已有物理代价只作后果统计。

对每一个备选参数 $k$，计算它相对**真值选项** $s$ 的代价差。负数表示该选项看起来比真值更好。对原物理、共同残差和混合模型自身三种预报，分别按月均日 GPP、月均日自养呼吸 Ra、年末 AGB、年末 BGB 拆开。四组各有 36、36、3、3 项，保持原始权重及各自量纲下的误差尺度。每一组再拆成原物理代价差、混合模型有限响应带来的差异、起点偏差带来的差异。三项之和等于混合模型自身代价差。每条记录都必须重现已封存的三种选择和代价分解。原分解以原参数为参考，此处将 $k$ 和 $s$ 两行相减。

仅对混合模型自身严格选错的例子，取实际胜出的错误配置与真值之差。记四组的代价差为 $d_j$。每个例子用 $\max(0,-d_j)/\sum_i\max(0,-d_i)$ 衡量支持该误选的各组占比。支持正确选择的正项仍留在明细，不在该分母中。先逐例计算，再在同站、同规模、同入口和同真值的误选中等权平均。没有误选时留空。失败和平局均不当作正确，不在份额分母内。份额受观测数量和权重影响，不表示某个过程造成的误差比例，也不能推断删除某类观测就能改善反演。

## 复核

沿用[复算说明](NETWORK_REPRODUCE.md)第一段的工作树和环境。下列命令须等 `seed_d83a828f/summary` 完成。正式目录为 `channel_audit_1769d005/summary`。重读一律写入新建的临时目录。

```powershell
$out=Join-Path $t ('channels_'+[guid]::NewGuid().ToString('N'))
$original="$b/channel_audit_1769d005/summary"
conda run -n ORCJAX --no-capture-output python -B -m "$m.seed_channels" --root "$root" --cpu 20 --cache "$out/cache" --output "$out/summary"
if($LASTEXITCODE -ne 0){throw "channel audit"}
foreach($name in @('sites','contributions')) {
  if ((Get-FileHash -LiteralPath "$original/$name.tsv").Hash -ne (Get-FileHash -LiteralPath "$out/summary/$name.tsv").Hash) {throw $name}
}
```

[程序](seed_channels.py)核对两份入口对应的开发站预报、训练证据摘要和配置选择。明细包括所有可比候选，`selected` 是混合模型的选择，`competitor` 是该行比较的配置。站表中的 `future_worse` 表示原物理模型用选中配置相对于原参数的后三年代价增加。只在真值有改动时统计换成共同残差后从错误恢复或失去的正确选择。共同残差只供诊断。
