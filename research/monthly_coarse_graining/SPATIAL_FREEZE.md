# 首轮空间留出冻结记录

本记录在正式测试前由[八组预登记](SHARED_DECISION.md)和完整验证报告生成。保留训练失败及物理未准入记录。以下路径相对于本机 outputs/research/monthly_coarse_graining/shared_20261219。使用分支 research/efficient-differentiable-hybrid，冻结时 HEAD 35f30ecc1b368c3b6156e146279ea3bfce40d3ed。正式数值检查仍以 decision/frozen.json 绑定的各文件 SHA-256 为准。

## 验证选择

8 个计划站中 7 个具备完整物理结果。所有候选在这 7 站完成了原基准和两种混合干预的连续六年预测。按[事先约定](SHARED_PROTOCOL.md)在成功数相同时选 A + 10 D 最低者。表中为 7 站等权均值，按原登记顺序。A 衡量碳轨迹，D 衡量同站参数变化造成的响应差异，两者均为归一化均方根误差。

| 权重 | A | D | A + 10 D |
|---|---:|---:|---:|
| pre | 0.218526 | 0.106111 | 1.279639 |
| joint | 0.168675 | 0.082509 | 0.993768 |
| paired0 | 0.186843 | 0.115682 | 1.343658 |
| paired1 | 0.174854 | 0.096455 | 1.139408 |
| roots_pre | 0.150542 | 0.099337 | 1.143913 |
| **roots_joint** | **0.125107** | **0.079709** | **0.922192** |
| amount_w0 | 0.184213 | 0.097880 | 1.163009 |
| amount_w1 | 0.170929 | 0.098837 | 1.159295 |

两种排序 A + 10 D 与 A + D 均首选 roots_joint。该版本用一套共享权重解码逐层水分条件，显式计算根系取水支持和水分胁迫，再计算原光合与日碳。使用完整六年联合训练末步 730。验证站基准累计 GPP 的平均绝对相对偏差 9.39%，最差 29.09%。708 个物理零光合日中漏了 402 个，另误报 128 个。是否可用于反演仍由后续物理回代检验。正式空间测试仅允许 roots_joint 及固定基准 pre、joint。

## 固定数值身份

| 文件 | SHA-256 |
|---|---|
| 面板 selection.json | 9a10065cc71f78500422e11572a108bab9a6dfd1382f4b4b0d724045e89b3ef1 |
| SHARED_PROTOCOL.md | 10d30db5a61f3941422efa155ab235dd8288c556028f1ec8984f72c2eda203e3 |
| shared_selection.py | 42cc92f491e3a5fa35bf1a608c57e66e09696a813f0178c2efc015206d50b6bc |
| decision/frozen.json | 90adee60e6b46fb60fb88f2846846153dadb57942f985449a7404695990b45be |
| cohort/roots_joint/run.json | 0d4f44ea1234b987fa7c81375439ca8caacbe2852e70eb32c3a51cadebff6704 |
| cohort/roots_joint/weights-00730.npz | bccb2231553c8e94b8c54528edd457fe3cc09543677ba8c2cc06262683978065 |
| train/roots_joint/run.json | c0d666eb4afe6ff551a1094471d5561a6f2dd6730b86e6571f8616978e6fca11 |
| error/roots_joint/run.json | 04ceaa4fe94d0aec8ef70aba2e9c6303ed2aae6c160795c033c577fb49318d45 |
| error/roots_joint/error.npz | bbc15148c3a844f283a9b868800c46ebb46a070456bd884bd3bac1a05de47779 |

误差权重只使用 29 个物理准入训练站各五条轨迹的前三年，78 维 I + E(rrᵀ) 的极端特征值为 1.00008 和 286.29241。主估计无先验，补充两种目标的乘数先验标准差依次为 0.10、0.25、0.10、0.15。三种目标均固定 40 次求值上限和相同初值。直接物理反演固定为最初两个准入站。另用交付完整原生驱动核对主估计在这两个站的 mixed_lo-noise0 与 mixed_hi-noise0，顺序固定。结果分析不重开选择。
