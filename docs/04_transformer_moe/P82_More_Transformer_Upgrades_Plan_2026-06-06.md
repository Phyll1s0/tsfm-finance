# P82 More Transformer Upgrades Plan

更新时间：2026-06-06

## 1. 目标

用户提出“把更多能用在 Transformer 上的东西用上去”。P82 的目标是在 P81 Transformer-MoE 基础上继续增强 TSFM 本体，而不是回到 HGB/Ridge：

```text
multi-scale patching
+ attention pooling
+ condition/regime-aware gate
+ gate usage audit
```

## 2. 新增结构

新增模型：

```text
FinancialMultiScalePatchTSTMoE
```

位置：

```text
src/tsfm_finance/models/finlite.py
```

核心结构：

```text
K-line sequence
-> patch scales: 5 / 15 / 30
-> per-scale PatchTST encoder
-> attention pooling over patches
-> concatenate multi-scale channel representations
-> shared hidden state
-> condition-aware soft MoE gate
-> expert heads for return / direction / volatility
```

## 3. 为什么这些东西适合金融 Transformer

| 升级 | 直觉 | 解决的问题 |
|---|---|---|
| multi-scale patches | 5 日看短线扰动，15/30 日看趋势和主题 | 单一 patch 尺度无法兼顾短线和中线 |
| attention pooling | 让模型自己选重要 patch | 简单 mean pooling 会稀释关键 K线形态 |
| condition-aware gate | board/theme/vol/liquidity regime 进入 MoE gate | 不同行业、波动和流动性状态需要不同专家 |
| gate balance loss | 防止专家塌缩 | MoE 只有一个专家被使用就失去意义 |
| gate audit | 输出每个样本的 expert 权重 | 让模型可解释，可按主题/行业做分析 |

## 4. 训练入口

```bash
SCALES="300 1000" SEEDS="7" EPOCHS=2 bash scripts/launch_p82_multiscale_conditioned_moe_detached.sh
```

完整训练：

```bash
SCALES="300 1000 3000" SEEDS="7 42 2026" EPOCHS=4 bash scripts/launch_p82_multiscale_conditioned_moe_detached.sh
```

状态：

```bash
bash scripts/status_p82_multiscale_conditioned_moe.sh
```

比较报告：

```bash
python scripts/build_p81_transformer_moe_comparison_report.py
```

gate / condition 审计：

```bash
python scripts/build_p82_gate_condition_audit_report.py
```

## 5. 实验验收

| 结果 | 解释 |
|---|---|
| P82 > P81 same scale | 多尺度/条件 gate 确实提升 Transformer-MoE |
| P82 > P60 same-capacity single seed | 可写成主要新增实验 |
| P82 positive but < P60 ensemble | 可写成增强分支和消融，说明多 seed ensemble 仍更稳 |
| gate entropy 过低 | 专家塌缩，需要更强 balance 或显式 board/theme expert |
| 3000 退化 | 数据异质性仍需要更强行业分层或预训练 |

## 6. Gate / Condition 审计

新增审计脚本：

```text
scripts/build_p82_gate_condition_audit_report.py
```

输出：

```text
results/metrics/p82_gate_condition_audit_report.md
results/metrics/p82_gate_condition_audit_summary.csv
results/metrics/p82_gate_condition_audit_separation.csv
```

审计逻辑：

| 审计项 | 解释 |
|---|---|
| overall gate usage | 每个 horizon 的平均 gate entropy 和 dominant expert |
| condition gate usage | 不同 board/theme/vol/liquidity regime 下的 expert 使用 |
| strongest gate separation | 找出哪个条件维度让某个 expert 权重差异最大 |
| positive_true / positive_pred rate | 辅助判断某个 regime 下模型是否系统性偏多/偏空 |

这一步用于回答答辩里的可解释性问题：模型不是只给一个黑盒 RankIC，而是能展示多专家是否真的按行业/市场状态分工。

## 7. 论文写法

P82 成功时：

```text
We further migrate the scale-effect and heterogeneous-expert observations into the Transformer itself by adding multi-scale patches, attention pooling and condition-aware MoE gates.
```

P82 混合或失败时：

```text
The experiment shows that adding Transformer-side capacity is not sufficient by itself. Financial heterogeneity requires careful validation, expert usage audit and possibly larger pretraining.
```
