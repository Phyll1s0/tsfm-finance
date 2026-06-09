# Transformer-MoE 主创新展示材料

更新时间：2026-06-07 12:20

本文档用于论文和答辩中集中说明本项目的主创新：在有限算力下，把金融 PatchTST/Transformer 改造成行业条件化的 soft Mixture-of-Experts。

## 1. 要解决的问题

普通金融 TSFM 把所有股票都交给同一套预测头。这个假设在 A 股上过强，因为不同行业的 K 线结构、波动、成交量行为和主题叙事并不完全一样。

本项目的核心问题是：

```text
能否在不从零训练大模型的情况下，让金融 Transformer 对不同行业使用不同的专家组合？
```

## 2. 模型设计

当前主线模型不是 HGB/决策树，也不是每个行业一个独立模型，而是：

```text
P60 PatchTST checkpoint
-> shared K-line Transformer backbone
-> industry_l1 condition embedding
-> soft MoE gate
-> 6 个 return / direction / volatility experts
-> h5 / h20 / h30 横截面收益排序预测
```

公式口径：

```text
h_{i,t} = TransformerBackbone(X_{i,t})
e_i = Embedding(industry_l1_i)
g_{i,t} = softmax(Gate([h_{i,t}, e_i]) / temperature)
y_hat_{i,t} = sum_k g_{i,t,k} Expert_k(h_{i,t})
```

它是 soft routing：每只股票不会被硬分到某一个专家，而是在 6 个专家上形成权重分布。

## 3. 行业信息来源

行业标签来自 `configs/p84_condition_labels.csv`：

| 范围 | 来源 | 作用 |
|---|---|---|
| 5207 只 A 股 | baostock 行业查询 | 生成 `industry_l1/l2/l3` |
| 68 个关注池/ETF/主题资产 | `configs/stock_universes.csv` | 用 theme/region 兜底 |
| 当前主线 | `industry_l1` | 24 类粗行业/主题条件 |

严格说明：行业标签是 external metadata，不使用未来收益；当前主线只用粗行业 `industry_l1`，不是把所有 metadata 都塞进 gate。

## 4. 为什么选 coarse industry_l1

P85 消融表明：metadata 不是越多越好。粗行业条件最稳，full metadata 和更复杂 gate 并没有稳定超过它。

| 分支 | seeds | macro mean | vs P83 mean | vs P84 mean | 结论 |
|---|---|---:|---:|---:|---|
| `industry_l1 temp=0.7` | 7/42/2026 | 0.129387 | +0.004458 | +0.003209 | 主线 |
| `full temp=0.7` | 7/42/2026 | 0.126118 | +0.001188 | -0.000061 | 不主推 |
| `condition_dropout=0.05` | 7/42/2026 | 0.127371 | +0.002441 | +0.001192 | robustness 消融 |
| `hgate=1` | 7/42/2026 | 0.123017 | -0.001912 | -0.003162 | 负结果 |
| `condition_dropout+hgate` | 7/42/2026 | 0.128044 | +0.003115 | +0.001866 | 低于主线 |

可讲的实验发现：

```text
Coarse industry-level routing is more stable than injecting all metadata fields.
Complex horizon-specific gates are not automatically better and require ablation.
```

## 5. 当前 P86 full-scale

P86 已在远端完成 `scale=1000` 三 seed 训练，用于验证 P85 的 coarse industry-aware MoE 是否能成为最终论文主卖点。

当前配置：

| 项 | 值 |
|---|---|
| scale | 1000, 3000 |
| seeds | 7, 42, 2026 |
| epochs | 3 |
| condition | `industry_l1` |
| temperature | 0.7 |
| experts | 6 |
| init | P60 same-seed checkpoint |

当前进度：

```text
scale=1000, seed=7 已完成
h5/h20/h30=0.100368/0.123154/0.117313, macro=0.113612
vs P83 no-condition same scale/seed: -0.001946
vs P84 full-condition same scale/seed: -0.009222
vs P30 Ridge scale reference: +0.017081

scale=1000, seed=42 已完成
h5/h20/h30=0.091506/0.103868/0.100566, macro=0.098647
same-scale P83/P84 seed42 baseline: missing
vs P30 Ridge scale reference: +0.002116

scale=1000, seed=2026 已完成
h5/h20/h30=0.110339/0.121820/0.112245, macro=0.114801
same-scale P83/P84 seed2026 baseline: missing
vs P30 Ridge scale reference: +0.018271

scale=1000 seed7/42/2026 macro mean=0.109020, std=0.009003
h5/h20/h30 mean=0.100738/0.116281/0.110041
scale=3000 因缺少 `data/processed/p51_all_a_3000_features_h5_h20_h30.csv` 被 launcher 跳过，没有继续占用 GPU
P87 ordinary industry-prior MoE 已完成 scale=300 seed=7/42/2026，official gate audit 已同步
P88 balanced route-prior MoE 已完成 scale=300 seed=7/42/2026，official gate audit 已同步
P89 weak balanced route-prior MoE seed7/42/2026 已完成，三 seed mixed
P90 entropy-guarded weak-prior MoE 已完成 scale=300 seed7/42/2026，结论为 safety guard 负消融
P91 route-prior strength sweep 已完成；0.002 inverse_sqrt 最好但仍低于 P85，0.001 未单调提升，0.005 no_balance 退化
P92/P94 condition-to-hidden adapter 已完成 scale=300 seed7/42/2026，三 seed macro mean=0.130506，相对同 seed P83/P84/P85 为 +0.005577/+0.004328/+0.001119；当前 Transformer-MoE 主卖点
P93 prior=0.002 seed2026 confirmation 已完成，macro=0.129432，低于 P85 seed2026；P91 弱先验作为机制证据保留
P94 P92 adapter seed2026 confirmation 已完成，macro=0.132200；合并 P92 seed7/42 后三 seed 胜出
```

严格解释：P86 full-scale 已经从“首个 seed 负向”升级为“1000 池三 seed mixed/negative”。它仍有正 RankIC，也高于 Ridge scale reference，但唯一严格同 seed神经对照 seed7 输给 P83/P84；seed42/2026 暂缺 P83/P84 same-scale baseline，不能用来声称胜利。当前不能把普通 coarse `industry_l1` gate 写成最终主卖点；P87/P88 又证明 strong industry prior 会带来 gate collapse 和 RankIC 下降。P89 seed7 是一个关键转折：weak balanced route-prior 的 macro RankIC=0.133673，略高于同 seed P83/P84/P85，normalized gate entropy=0.945106，不再硬塌缩。但 P89 seed42 macro=0.111481，seed2026 macro=0.129984，三 seed mean=0.125046，平均仍低于 P85 coarse `industry_l1` mean=0.129387。P90 三 seed mean=0.125048，几乎完全复现 P89，说明低 entropy floor=0.35 没有真正触发有效正则。P91 完成三个分支：`prior=0.002 inverse_sqrt` 两 seed mean=0.126750，`prior=0.001 inverse_sqrt` 两 seed mean=0.126574，`prior=0.005 no_balance` 两 seed mean=0.123950。0.002 最好但仍低于 P85；0.001 没有单调提升；no-balance 更差且 gate entropy 更低、expert spread 更大，说明类别均衡不是主要问题，0.005 prior 本身偏强。P93 已排队补 seed2026，避免只用 seed7 单点讲故事。因此当前最科学的路线是保留 P85 scale=300 三 seed正结果，把 P89/P90/P91 写成“从 hard collapse 到 weak soft prior 的调试证据”，并把 P92 condition-to-hidden adapter 作为真正结构创新候选。

## 6. 严格 benchmark 设计

P86 报告脚本：

```text
scripts/build_p86_transformer_moe_comparison_report.py
results/metrics/p86_transformer_moe_full_comparison_report.md
```

报告规则：

1. P86 vs P83/P84/P60 只在同 scale、同 seed 下计算 delta。
2. P30 Ridge 只能作为 scale-level reference，不能作为神经模型同 seed 胜负结论。
3. 如果 1000/3000 缺少 same-scale baseline，需要启动 baseline backfill。

Baseline backfill 已准备：

```text
scripts/launch_p86_same_scale_baseline_backfill_detached.sh
scripts/status_p86_same_scale_baseline_backfill.sh
```

## 7. Gate / 行业分工展示

已有展示产物：

```text
results/metrics/p85_industry_routing_audit.md
demo/p85_industry_moe_routing_heatmap.html
demo/p87_industry_prior_moe_teacher_demo.html
P87_Industry_Prior_Transformer_MoE_2026-06-07.md
results/metrics/p87_unified_moe_gate_audit_p86_seed7_p87_smoke.md
results/metrics/p87_unified_moe_gate_audit_official.md
```

展示口径：

```text
The gate remains a high-entropy soft mixture, but different industries show non-identical expert usage.
```

新增 P87 方向：

```text
24 类 industry_l1 -> 6 个 industry_supergroup/expert prior
L_total += 0.03 * CE(gate_logits, industry_expert_id)
```

这比 P86 更接近“行业专家 MoE”：不是每个行业单独训练一个 Transformer，而是用行业大类给 soft gate 加弱监督，使专家更容易形成可解释分工。

初版统一 gate audit 显示：

```text
P86 seed7 normalized_gate_entropy=0.987905, gate_spread=0.008428
P87 smoke normalized_gate_entropy=0.519126, gate_spread=0.436226
```

解释：P86 的 gate 仍接近均匀软混合；P87 route prior 能让 gate 明显更专家化。但 P87 smoke 不是 official RankIC 证据。当前 official P87 已经跑完三 seed，结论是强 route prior 过硬，预测下降。

P87 official 三 seed 结果：

```text
seed7:
  h5/h20/h30=0.103225/0.137872/0.134860, macro=0.125319
  vs P83/P84/P85 same seed=-0.004817/-0.007630/-0.007931
  normalized_gate_entropy=0.003970, expert_spread=0.640128

seed42:
  h5/h20/h30=0.090810/0.112485/0.116636, macro=0.106644
  vs P83/P84/P85 same seed=-0.016168/-0.012059/-0.015473
  normalized_gate_entropy=0.000328, expert_spread=0.640147

seed2026:
  h5/h20/h30=0.103606/0.129699/0.138947, macro=0.124084
  vs P83/P84/P85 same seed=+0.002243/-0.002800/-0.008712

三 seed macro mean=0.118682, std=0.010444
mean delta vs P83/P84/P85=-0.006247/-0.007497/-0.010705
```

解释：强 route-prior CE 会让 gate 几乎变成硬路由，专家分工更清楚，但 RankIC 反而下降。因此论文里不能把“低 entropy”直接当作成功，而要写成重要消融发现：行业先验需要弱化、均衡和验证。P87 的价值不是“打赢基线”，而是证明了行业专家 MoE 的关键设计约束。

P87 official gate audit 进一步确认：

```text
P85/P86 coarse gate normalized entropy: 约 0.98-0.99
P87 seed7 normalized entropy: 0.003970
P87 seed42 normalized entropy: 0.000328
P87 seed2026 normalized entropy: 0.020001
P87 industry_supergroup 内 top2 gate gap 多处接近 1
```

这说明 P87 确实让行业专家分工变清楚，但这种“清楚”过强，变成接近硬路由。下一步 P88/P89 的意义就是把专家结构从 hard prior 拉回 controlled soft prior。

老师展示页：

```text
scripts/build_p87_moe_teacher_demo.py
demo/p87_industry_prior_moe_teacher_demo.html
```

这个页面的用途是把“P85 小规模正向、P86 扩规模转负、P87/P88 强先验证伪、P89/P90 救回 collapse 但未稳定赢、P91/P92 为什么是下一步”放在同一页，避免答辩时只展示好看的单点指标。它不是新的实验结果，也不替代 official CUDA RankIC。

新增 P88 均衡先验方向：

```text
普通 P87: CE(gate_logits, industry_expert_id)
P88: class_weighted_CE(gate_logits, industry_expert_id)
默认权重: inverse_sqrt(train expert-prior count)
```

原因：P87 的 6 个 expert prior 类别不均衡，制造业 3531 个标的，跨市场 ETF 只有 68 个。如果不做均衡，route prior 可能只是把 gate 推向大类专家。P88 用类别均衡 CE 检查“专家分工”是否真实可解释，而不是样本数量偏置。

P88 official 已完成 seed7/42/2026：

```text
seed7  test h5/h20/h30=0.097179/0.131439/0.122233, macro=0.116950
seed42 test h5/h20/h30=0.087709/0.113568/0.118897, macro=0.106725
seed2026 test h5/h20/h30=0.100800/0.131579/0.141188, macro=0.124522
three-seed macro mean=0.116066, std=0.008931
mean delta vs P83/P84/P85 same scale/seed: -0.008864/-0.010113/-0.013322
```

解释：类别均衡本身没有解决 strong prior 的问题。它说明失败不只是制造业样本多造成的，而是 route-prior 权重太硬、gate entropy 太低导致的结构问题。P88 当前 normalized gate entropy 仍在约 0.000302-0.006388，仍然接近硬路由。

新增 P89 弱均衡先验方向：

```text
P89: class_weighted_CE(gate_logits, industry_expert_id)
route_prior_weight = 0.005
route_prior_balance = inverse_sqrt
```

目的：P87 seed7 已证明 `0.03` 的 route-prior 过强，P89 把先验压力降为 1/6，同时保留类别均衡。若 P89 能在 gate entropy 不塌到接近 0 的情况下恢复 RankIC，它才更适合作为“行业专家 MoE”的最终主卖点候选。

P89 seed7/42/2026 最终结果：

```text
seed7  test h5/h20/h30 = 0.109927 / 0.148744 / 0.142347
seed7  macro RankIC = 0.133673
seed7  delta vs same-seed P83/P84/P85 = +0.003536 / +0.000723 / +0.000423
seed7  normalized gate entropy = 0.945106

seed42 test h5/h20/h30 = 0.093478 / 0.117004 / 0.123962
seed42 macro RankIC = 0.111481
seed42 delta vs same-seed P83/P84/P85 = -0.011330 / -0.007222 / -0.010635
seed42 normalized gate entropy = 0.823309

seed2026 test h5/h20/h30 = 0.106543 / 0.139353 / 0.144056
seed2026 macro RankIC = 0.129984
seed2026 delta vs same-seed P83/P84/P85 = +0.008143 / +0.003100 / -0.002812
seed2026 normalized gate entropy = 0.942027

three-seed macro mean = 0.125046
three-seed delta vs P83/P84/P85 mean = +0.000116 / -0.001133 / -0.004341
```

解释：P89 已经证明弱先验能避免 P87/P88 的 hard gate collapse，并且比 strong prior 的 P87/P88 明显更好；但它还没有稳定超过 P85 coarse `industry_l1`。它目前不能作为最终主模型胜利，只能作为“正确方向但需要 entropy floor / 权重小网格继续调”的证据。

P90 entropy-guarded 弱先验结果：

```text
P90: class_weighted_CE(gate_logits, industry_expert_id)
route_prior_weight = 0.005
route_prior_balance = inverse_sqrt
moe_gate_entropy_floor = 0.35
moe_gate_entropy_floor_weight = 0.02
```

结果：P90 seed7/42/2026 macro=0.133673/0.111488/0.129984，三 seed mean=0.125048，平均 delta_vs_P83/P84/P85=+0.000119/-0.001131/-0.004339。它几乎完全复现 P89，normalized gate entropy=0.823594-0.945106，说明 floor=0.35 没有实际参与优化。P90 的价值是确认低阈值 entropy safety guard 不足以解决 seed 不稳定；下一轮应优先看 P91 的 prior strength sweep 和 P92 的 hidden adapter。

P91 route-prior strength sweep 初步结果：

```text
prior=0.002, balance=inverse_sqrt:
  seed7 macro = 0.136332
  seed42 macro = 0.117169
  two-seed mean = 0.126750
  delta_vs_P83/P84/P85 mean = +0.000276 / +0.000924 / -0.000933
  mean gate entropy = 1.762076

prior=0.001, balance=inverse_sqrt:
  seed7 macro = 0.135471
  seed42 macro = 0.117678
  two-seed mean = 0.126574
  delta_vs_P83/P84/P85 mean = +0.000100 / +0.000748 / -0.001109
  mean gate entropy = 1.769624

prior=0.005, balance=none:
  seed7 macro = 0.133943
  seed42 macro = 0.113956
  two-seed mean = 0.123950
  delta_vs_P83/P84/P85 mean = -0.002524 / -0.001877 / -0.003733
  mean gate entropy = 1.593269
```

解释：P91 支持“P89/P90 的 0.005 先验仍偏强”的假设。0.002/0.001 都让 gate 保持高熵 soft routing，seed42 也比 P89/P90 改善；但二者仍低于 P85 mean，而且 0.001 没有超过 0.002。no-balance 反而更差并让 gate 更偏专家 0，说明 inverse_sqrt balance 不是主要问题。P91 因此不是最终胜利，而是 mixed-positive 机制证据；下一步主卖点应看 P92 hidden adapter。

P93 third-seed confirmation：

```text
prior = 0.002
route_prior_balance = inverse_sqrt
seed = 2026
```

解释：P93 不是新结构，而是 P91 最佳弱先验的第三 seed 验证。由于 P91 seed42 没有稳定打赢 P85，P93 的作用从“确认胜利”变成“判断 prior0p002 是否仍值得保留为候选分支”。

新增 P92 condition-to-hidden adapter 方向：

```text
condition_embedding = Embedding(industry_supergroup)
hidden = hidden + 0.10 * MLP(condition_embedding)
gate = Gate([hidden, condition_embedding])
experts = Expert_e(hidden)
```

目的：此前 P85-P91 的行业信息主要影响 gate，P92 让行业 supergroup 也直接修正 Transformer hidden representation。它更接近“不同类型学不同结构”，但必须用同 scale/seed RankIC 和 gate/行业审计验证，不能只凭结构名字宣布成功。

不能说：

```text
每个专家已经固定对应一个行业。
每个行业训练了独立 Transformer。
MoE 已经超过 Kronos/TimesFM/Chronos SOTA。
```

## 8. 论文主 claim 草稿

可以写：

```text
We propose a lightweight industry-aware Transformer-MoE adapter initialized from a financial PatchTST checkpoint. Under an all-A same-date RankIC benchmark, coarse industry-level routing improves over same-capacity no-condition MoE in the scale=300 ablation, while full metadata injection and horizon-specific gates require careful ablation. The scale=1000 audit shows that ordinary coarse routing is not yet robust. A strong industry-prior router produces clearer expert specialization but can collapse gate entropy and hurt RankIC, motivating a weaker class-balanced industry-prior router that tests whether interpretable specialization can be achieved without sacrificing predictive quality.
```

中文答辩表达：

```text
我们的创新不是单纯把模型变大，而是在有限算力下把行业结构迁移进 Transformer 的专家路由里。实验发现粗行业条件比堆满 metadata 更稳定，复杂 gate 反而可能过拟合；但普通 coarse gate 扩大到 1000 池后稳健性不足，强行业专家先验又会把 gate 推得过硬并损害 RankIC。P88 seed7/42/2026 进一步说明，单纯类别均衡不能解决 hard prior 问题。P89/P90 证明弱行业先验能把 gate 从 hard collapse 拉回 soft routing，也明显好于 P87/P88；但三 seed mean 约 0.12505，仍低于 P85 coarse `industry_l1` 的 0.129387。P91 进一步说明“更弱先验”可能更合理，0.002/0.001 两 seed mean 分别为 0.126750/0.126574，高于 P83/P84 mean但仍低于 P85；0.005 no-balance 降到 0.123950，说明去掉类别均衡不是解法。现在最诚实的表述是：行业 MoE 是主创新方向，目前最稳结果仍是 P85 coarse soft routing；P89/P90/P91 是机制和调参证据，P92 把行业信息从 gate 推进到 hidden adapter，才更接近“不同类型学不同结构”的下一版主卖点。
```
