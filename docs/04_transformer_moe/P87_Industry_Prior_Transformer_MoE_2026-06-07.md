# P87 Industry-Prior Transformer-MoE

更新时间：2026-06-07 11:20

P87 是对 P86 的下一步强化：让 Transformer-MoE 不只是“把行业标签输入 gate”，而是给 gate 一个可解释的行业专家先验。

## 1. 为什么做 P87

P85 的 `industry_l1` MoE 在 scale=300 三 seed 上为正，但 P86 full-scale 第一个 `scale=1000 seed=7` 输给 P83/P84。这说明普通 soft gate 可能没有稳定学出行业专家分工。

P87 的想法是：

```text
行业标签 -> 6 个行业大类 -> expert prior id
Transformer hidden + industry_supergroup embedding -> soft gate
收益排序损失 + gate prior CE loss
```

它仍然不是“每个行业完全独立训练一个 Transformer”。更准确地说，它是一个共享 Transformer backbone + 弱监督行业专家路由。

## 2. 行业专家划分

标签文件：

```text
configs/p87_industry_expert_labels.csv
```

由 `configs/p84_condition_labels.csv` 生成，新增：

```text
industry_supergroup
industry_expert_id
industry_expert_name
```

当前 6 个专家 prior：

| expert | group | count | 含义 |
|---:|---|---:|---|
| 0 | manufacturing_core | 3531 | 制造业主体 |
| 1 | technology_growth | 526 | 信息技术、研发服务 |
| 2 | finance_property | 209 | 金融、地产 |
| 3 | infrastructure_resources | 534 | 资源、基建、公用事业、交通 |
| 4 | consumer_health_services | 407 | 消费、医疗、教育、文娱服务 |
| 5 | cross_market_etf | 68 | ETF、美股、指数、crypto 等跨市场资产 |

## 3. 新训练目标

P87 在原来的多任务损失上增加 gate prior CE：

```text
L = L_return
  + w_dir L_direction
  + w_vol L_volatility
  + w_rank L_pairwise_rank
  + w_balance L_gate_balance
  + w_prior CE(gate_logits, industry_expert_id)
```

其中 `w_prior` 默认暂设为 0.03。它只 nudges gate，不硬锁 expert；如果某些行业确实共享 K线结构，soft gate 仍可以分配到其他专家。

重要风险：6 个 expert prior 的类别并不均衡，制造业主体 3531 个，跨市场 ETF 只有 68 个。普通 CE 可能让 gate 学到大类样本偏置，所以后续必须加入类别均衡 route-prior 消融。

## 4. 已完成工程

已新增/修改：

```text
scripts/build_p87_industry_expert_labels.py
scripts/launch_p87_industry_prior_moe_detached.sh
scripts/status_p87_industry_prior_moe.sh
scripts/launch_p88_balanced_industry_prior_moe_detached.sh
scripts/status_p88_balanced_industry_prior_moe.sh
scripts/train_p51_financial_patch_transformer.py
configs/p87_industry_expert_labels.csv
```

训练脚本新增参数：

```text
--moe-route-prior-column industry_expert_id
--moe-route-prior-weight 0.03
--moe-route-prior-balance none|inverse_sqrt|inverse|effective
```

`attach_industry_labels` 已扩展为可 merge `industry_supergroup/industry_expert_id/industry_expert_name`。

P88 默认使用：

```text
--moe-route-prior-balance inverse_sqrt
```

它会按训练集 expert-prior count 给 CE 加 class weight，避免行业专家分工被制造业等大类数量主导。

## 5. Smoke 结果

远端 CPU smoke 使用 30 只股票、1 epoch、小模型，只验证链路，不作为正式效果结论。

| split | h5 | h20 | h30 | macro |
|---|---:|---:|---:|---:|
| val | 0.036045 | 0.018276 | 0.103873 | 0.052731 |
| test | 0.035309 | 0.096372 | 0.127143 | 0.086275 |

gate 诊断显示 test mean gate entropy=0.930148，明显低于 6 expert 均匀熵 `log(6)=1.791759`。这说明 route prior 确实会让 gate 更专家化；但 smoke 股票太少、行业分布不均，不能据此判断正式 RankIC。

## 6. 下一步正式对照

P87 不应抢 P86 当前 GPU。正式策略：

1. 等 P86 当前 full-scale 训练完成或暂停窗口出现。
2. 先跑 P87 `scale=300, seeds=7/42/2026, epochs=3`。
3. 与 P83 no-condition、P84 full-condition、P85 `industry_l1`、P86 full-scale 分别比较。
4. 如果 P87 在 scale=300 稳定提升，再上 `scale=1000`。
5. 重点看两个指标：RankIC 是否提升，gate entropy/spread 是否形成更清楚的行业分工。

当前严格结论：

```text
P87 已经把“行业 MoE”从普通 metadata-conditioned gate 推进到 weakly supervised industry-prior routing。
工程链路已跑通，但正式效果还没验证。
远端 official CUDA smoke 已排队，PID=512355，当前等待 P86 PID=497875 结束。
P88 balanced-prior 已排队，PID=515004，当前等待 P86 和普通 P87，作为类别不均衡消融。
```

## 7. Unified Gate Audit

已新增：

```text
scripts/build_p87_unified_moe_gate_audit.py
results/metrics/p87_unified_moe_gate_audit_p86_seed7_p87_smoke.md
```

初版审计对比 P86 seed7 和 P87 CPU smoke：

| run | normalized entropy | gate spread | 解释 |
|---|---:|---:|---|
| P86 seed7 | 0.987905 | 0.008428 | 高熵 soft mixture，专家分工很弱 |
| P87 smoke | 0.519126 | 0.436226 | route prior 让 gate 明显专家化 |

严格解释：P87 在“专家分工可解释性”上明显更接近主卖点，但它必须在 official CUDA RankIC 中不塌，才能替代 P85/P86 成为最终主线。
