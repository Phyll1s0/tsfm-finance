# P83 TSFM Migration Audit

更新时间：2026-06-07

目标：完整检查近期新增工作是否仍然服务于最终 Financial TSFM 主线，判断哪些内容可以迁移、哪些只能作为 baseline/消融、哪些目前不应写成主结论。

## 1. 总结论

P81/P82 与最终 TSFM 主线相关，但目前只能定位为“Transformer-side 增强分支”，不能替代已经完成并有完整 benchmark 的 P60/P53 主线。

| 工作 | 是否是 TSFM 本体 | 和最终模型的关系 | 当前判断 |
|---|---|---|---|
| P60 PatchTST rank ensemble | 是 | 最终连续 K线 TSFM 主模型 | 保持主线，不被 P81/P82 替换 |
| P53 return-aware token adapter | 是 | Chronos/Kronos-style token 分支 | 保持为 tokenization 创新，不是最高 RankIC 主模型 |
| P81 PatchTST-MoE | 是 | 把 P44/P30 的 MoE/规模效应迁移到 PatchTST backbone 后面 | 合理，但必须先 smoke；建议优先用 P60 checkpoint 初始化 backbone |
| P82 multi-scale conditioned MoE | 是 | 在 P81 基础上加入多尺度 patch、attention pooling、条件化 gate | 合理但风险更高；应作为增强消融，不应先 full run |
| P30/P44 Ridge/HGB/MoE | 否 | 只提供规模效应、行业异质性和 MoE 经验 | 不进最终主模型，只作为 baseline 和迁移动机 |
| P70 h12 residual adapter | 部分相关 | 是 benchmark/task adaptation，不是 TSFM 本体 | 保留为 Kronos direct transfer 对照，不写成最终 TSFM 模型 |
| P55 ETF scorer | 否/弱相关 | 是 demo 应用层和 ETF 覆盖层 | 保留为应用扩展，不放主模型贡献 |

一句话判断：

```text
最终论文主模型仍是 P60 PatchTST + P53 token adapter。
P81/P82 是把“规模效应、多专家、行业/状态条件化”迁移回 Transformer 的后续增强实验。
它们合理，但只有在同 benchmark、同 split、同 frozen-tail 审计下跑出结果后，才能写入主实验。
```

## 2. P81/P82 是否和最终 TSFM 模型相关

相关。原因是二者都在 `src/tsfm_finance/models/finlite.py` 中实现为 PatchTST 系列模型：

```text
FinancialPatchTST
-> FinancialPatchTSTMoE
-> FinancialMultiScalePatchTSTMoE
```

P81/P82 不是 HGB，也不是 Ridge。它们的输入仍然是 K线时间序列，编码器仍然是 Transformer/PatchTST，优化目标仍然包含 return regression、direction classification、volatility head 和 pairwise RankIC-style loss。因此它们属于 TSFM 体系内的结构增强。

但它们与最终 P60 的关系不是“直接继承最终模型”，而是“同家族新分支”：

| 维度 | P60 PatchTST | P81 PatchTST-MoE | P82 multi-scale conditioned MoE |
|---|---|---|---|
| backbone | channel-independent PatchTST | 同类 PatchTST backbone | 多个 PatchTST scale backbone |
| head | 单 return/direction/vol head | 多 expert head + soft gate | 多尺度表示 + 条件 gate + expert head |
| 是否可直接加载 P60 checkpoint | 原生 | backbone 可 non-strict 迁移 | 需要额外 key mapping，不能完全直接迁移 |
| 当前论文证据 | 完整 | 尚未远端训练 | 尚未远端训练 |
| 当前定位 | 主模型 | 迁移实验 | 增强消融/可解释实验 |

## 3. 能迁移什么

可以迁移的是“思想”和一部分“参数初始化”，不是所有结果。

| 可迁移内容 | 从哪里来 | 迁移到哪里 | 合理性 |
|---|---|---|---|
| scale-effect 观察 | P30/P31 Ridge/HGB 全 A 规模实验 | P81/P82 300/1000/3000 scale benchmark | 合理，因为同一个数据规模问题应在 TSFM 上复验 |
| 行业/状态异质性 | P33/P44/P48 tabular MoE 与 rolling validation | P81/P82 gate 和 condition embedding | 合理，但需要 gate audit 证明专家真的分工 |
| P60 PatchTST backbone 参数 | P60 tiny/dm32 checkpoint | P81 PatchTST-MoE shared encoder | 合理，建议下一步优先做 |
| multi-scale patch | P57 multi-resolution context 和 TimesFM/PatchTST 思路 | P82 多 patch length | 合理，但会增加参数和过拟合风险 |
| gate audit | P82 direction 输出中的 `gate_expert_*` | P82 审计报告 | 合理，是答辩解释性的关键 |

不能直接迁移的是：

1. P44 HGB/soft-MoE 的高 RankIC 不能直接当作 Transformer-MoE 结果。
2. P60 最强 ensemble 的结论不能自动转移给 P81/P82。
3. P82 从零训练结果如果弱于 P60，不能说“更复杂 Transformer 更强”。
4. ETF scorer、risk guard、P70 residual adapter 不能写成 TSFM 本体。

## 4. 合理性审查

### 4.1 合理的地方

P81 合理，因为它最小化地把 MoE 放在 PatchTST 表征之后：共享 encoder 学通用 K线结构，expert head 学不同 horizon/regime 的收益映射。这比直接回到 HGB 更符合最终 TSFM 叙事。

P82 也合理，因为它把金融直觉放进 Transformer 本体：

```text
5 日 patch：短线扰动
15 日 patch：局部趋势
30 日 patch：中线风格/主题
condition gate：板块、主题、波动、流动性状态
```

新增的 gate/condition 审计也是合理的。它使 P82 不只是黑盒分数，而能回答“哪个专家在什么市场状态下被使用”。

### 4.2 风险和不合理边界

| 风险 | 具体问题 | 处理方式 |
|---|---|---|
| 训练证据不足 | P81/P82 还没有远端 smoke/full 指标 | 不能进主结论，只能写成 planned/enhancement branch |
| 不是直接优化最终模型 | P82 是多 encoder 从零训练，不是 P60 checkpoint 上的直接 fine-tune | 下一步先做 P81 init-from-P60，再做 P82 |
| 复杂度混淆 | P82 同时加了多尺度、attention pooling、condition gate、MoE | smoke 后必须做 P81 vs P82 same-scale 对照 |
| gate 可能塌缩 | balance loss 只约束平均 gate，不保证按行业/日期分工 | 必须看 entropy 和 condition separation |
| theme_group 可能过粗 | all-A 中多数股票可能是 `china_broad`，AI tech 只是少数 | board_group/vol/liquidity 比 theme_group 更关键 |
| full run 成本高 | 3000 scale + 多 seed + 多 encoder 可能吃 GPU | 先 300/1000 seed7 EPOCHS=2 smoke |

## 5. 推荐下一步

当前不建议直接启动 P82 full。推荐顺序：

1. P83.1：完成本审查，把 P81/P82 定位为增强分支。
2. P83.2：修复/兜底 `theme_group`、`market_region` 条件列推导，降低远端 smoke 失败风险。
3. P83.3：先跑 P81 init-from-P60 smoke，验证“在最终 TSFM backbone 上加 MoE head”是否有收益。
4. P83.4：再跑 P82 seed7 300/1000 smoke，验证多尺度/条件 gate 是否比 P81 更好。
5. P83.5：只有在 P81/P82 超过 same-scale/same-seed P60 或给出清晰 gate specialization 时，才写进论文主实验；否则写成负结果和未来工作。

## 6. 论文口径

可以写：

```text
We further audit whether earlier tabular observations on scale effect and market heterogeneity can be migrated back into the Transformer backbone. P81/P82 are designed as Transformer-side MoE adapters over PatchTST representations.
```

不能写：

```text
P82 是最终最强 TSFM 模型。
多尺度 MoE 已经超过 P60/P53。
tabular MoE 的结果证明 Transformer-MoE 一定有效。
```

最终建议：

```text
P81/P82 是合理、相关、值得跑的增强实验；
但在没有同 benchmark 结果之前，它们必须低于 P60/P53 主线的位置。
```

## 7. 新增执行入口

为了让迁移路径更严谨，新增 P83 启动脚本：

```text
scripts/launch_p83_patchtst_moe_from_p60_detached.sh
scripts/status_p83_patchtst_moe_from_p60.sh
```

推荐 smoke：

```bash
SCALES="300 1000" SEEDS="7" EPOCHS=2 bash scripts/launch_p83_patchtst_moe_from_p60_detached.sh
```

它会优先寻找 P60 PatchTST checkpoint，并用 `--init-non-strict` 迁移 shared PatchTST backbone。这样 P83 回答的是更精确的问题：

```text
在已经验证有效的 P60 TSFM 表征上，加 MoE expert head 是否有收益？
```
