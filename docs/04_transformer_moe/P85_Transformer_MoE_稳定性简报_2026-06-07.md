# P85 Transformer-MoE 稳定性简报

更新时间：2026-06-07

## 1. 当前定位

P85 的目标是把 MoE 从早期 HGB/tabular 分支迁移到 TSFM 主线，形成一个可讲清楚、可审计、可消融的主卖点候选：

```text
P60 PatchTST checkpoint
-> shared K-line Transformer representation
-> industry / board / regime condition embeddings
-> soft MoE gate
-> multiple return / direction / volatility experts
```

严格表述：它现在是 `Transformer-MoE 主卖点候选`，不是最终定版主模型。same-seed P83/P84 baseline 已补齐后，当前最稳的是 coarse `industry_l1` gate；P85.8 进一步显示单独 horizon gate 为负，单独 dropout mixed，二者组合 seed7 微正但 seed42 转负，因此复杂门控暂时不主推。

## 2. 行业信息来源

P84/P85 的行业条件不是手工写几个科技股，而是组合两类来源：

| 数据范围 | 来源 | 用途 |
|---|---|---|
| A 股 | baostock `query_stock_industry` | 生成 `industry_l1 / industry_l2 / industry_l3` |
| ETF/关注池/跨市场补充 | `configs/stock_universes.csv` | 用 theme/region 兜底 |

当前 condition labels 的关键事实：

```text
A 股行业覆盖：5207/5207
condition rows：5275
industry_l1：24 类
industry_l2：141 类
```

论文中应强调：行业标签是 external metadata，但没有使用未来收益信息；volatility/liquidity regime 的分位阈值只从 train split 估计，避免 test 泄漏。

## 3. 模型创新点

### 3.1 Industry-aware Soft MoE

当前不是“每个行业单独训练一个完全独立模型”，而是统一训练一个共享 Transformer 主干，再让 gate 根据行业/板块/regime 条件给多个专家分配权重。

优势：

- 数据效率更高：小行业不需要单独训练大模型。
- 可解释：能看不同条件下 expert usage 是否变化。
- 适合有限算力：P60 backbone 复用，MoE 只新增轻量 gate/expert heads。

### 3.2 P60 Checkpoint 初始化

P84/P85 不从零开始训练。P60 PatchTST 的 shared backbone 会非严格加载到 MoE 模型：

```text
P60 shared PatchTST backbone: loaded
P60 single return/direction/volatility heads: not loaded
MoE condition embeddings / gate / expert heads: newly trained
```

这对应课程项目里的一个重要思想：在有限算力下，不复现超大 foundation model，而是做 domain adaptation / architecture adaptation。

### 3.3 Condition Granularity Ablation

P85 seed7 消融显示条件不是越多越好：

| 条件 | temp | macro RankIC | 结论 |
|---|---:|---:|---|
| industry_l1 only | 0.7 | 0.133250 | 粗行业条件有效 |
| full condition | 0.7 | 0.133345 | seed7 最强，但提升很小 |
| industry_l1 + industry_l2 | 0.7 | 0.131813 | 细行业层级不稳定 |
| industry_l1 + industry_l2 + board | 0.7 | 0.125886 | board 条件负迁移 |

可讲成论文式发现：metadata injection 需要消融和正则，不能堆更多标签。

### 3.4 新增调试能力

已实现但尚未跑正式效果：

| 能力 | 目的 | 状态 |
|---|---|---|
| condition dropout | 防止 gate 只背行业 ID | 工程已修复并训练；单独 `cdrop=0.05` seed7/42/2026 macro=0.129578/0.123981/0.128553，mean=0.127371，低于普通 l1 mean=0.129387，作为 robustness 消融而非主线 |
| horizon-specific gate | h5/h20/h30 分别路由专家 | 已训练；单独 `hgate=1` seed7/42/2026 macro=0.130069/0.118827/0.120155，mean=0.123017，为负 |
| dropout + horizon gate | 未知条件正则 + 分周期路由 | seed7/42/2026 macro=0.133279/0.121666/0.129188，mean=0.128044，低于普通 l1 |
| seed-aware report | 避免 seed7 baseline 错评 seed42 P85 | 已完成 |
| variant stability table | 聚合 macro mean/std/min/max | 已完成 |

## 4. 当前实验结果

### 4.1 seed7 同协议结果

| 模型 | h5 | h20 | h30 | macro |
|---|---:|---:|---:|---:|
| P83 no-condition MoE | 0.114402 | 0.144102 | 0.131906 | 0.130136 |
| P84 full condition temp=1.0 | 0.110969 | 0.148037 | 0.139842 | 0.132949 |
| P85 full condition temp=0.7 | 0.111079 | 0.148515 | 0.140443 | 0.133345 |
| P85 industry_l1 temp=0.7 | 0.108835 | 0.147352 | 0.143561 | 0.133250 |

seed7 结论：

```text
P85 full temp=0.7 比 P83 macro +0.003209；
比 P84 macro +0.000396。
```

这是正结果，但提升很小。

### 4.2 seed42 / seed2026 P85 已完成结果

| seed | 分支 | h5 | h20 | h30 | macro | 当前状态 |
|---:|---|---:|---:|---:|---:|---|
| 42 | P85 industry_l1 temp=0.7 | 0.105639 | 0.132474 | 0.128237 | 0.122116 | vs P83 -0.000695, vs P84 +0.003413 |
| 42 | P85 full temp=0.7 | 0.104474 | 0.127211 | 0.124312 | 0.118666 | vs P83 -0.004146, vs P84 -0.000038 |
| 2026 | P85 industry_l1 temp=0.7 | 0.106300 | 0.143694 | 0.148394 | 0.132796 | vs P83 +0.010955, vs P84 +0.005912 |
| 2026 | P85 full temp=0.7 | 0.109621 | 0.136670 | 0.132734 | 0.126342 | vs P83 +0.004501, vs P84 -0.000542 |

same-seed baseline 已补齐后，结果很清楚：`industry_l1` 在 seed42 虽略低于 P83，但高于 P84；在 seed7/2026 同时高于 P83/P84。`full` 只有 seed7 明确优于 P84，seed42/2026 均没有超过 P84。

### 4.3 当前 variant stability

| 分支 | 已完成 seeds | macro mean | macro std | 缺 same-seed baseline |
|---|---|---:|---:|---:|
| industry_l1 temp=0.7 | 7, 42, 2026 | 0.129387 | 0.006301 | 0 |
| full temp=0.7 | 7, 42, 2026 | 0.126118 | 0.007342 | 0 |
| condition dropout only | 7, 42, 2026 | 0.127371 | 0.002980 | 0 |
| hgate only | 7, 42, 2026 | 0.123017 | 0.006143 | 0 |
| condition dropout + hgate | 7, 42, 2026 | 0.128044 | 0.005891 | 0 |

严格解读：`industry_l1` 比 `full` 更稳，说明粗行业路由比堆满 metadata 更合理。condition dropout 降低了一些 seed 波动，但平均 RankIC 低于普通 l1；hgate-only 明确负迁移。P85 go/no-go 通过，但通过的是 coarse industry-aware gate，不是 full metadata gate，也不是复杂 horizon gate。

### 4.4 P85.8 dropout / horizon-gate 结果

| 分支 | h5 | h20 | h30 | macro | 判断 |
|---|---:|---:|---:|---:|---|
| industry_l1 baseline | 0.108835 | 0.147352 | 0.143561 | 0.133250 | 当前 coarse gate seed7 基准 |
| hgate only seed7 | 0.105829 | 0.143402 | 0.140975 | 0.130069 | 单独 horizon gate 负迁移 |
| hgate only seed42 | 0.107502 | 0.125587 | 0.123393 | 0.118879 | seed42 也负 |
| hgate only seed2026 | 0.106142 | 0.128155 | 0.126169 | 0.120155 | seed2026 也负，hgate-only 三 seed 不主推 |
| condition dropout only seed7 | 0.102589 | 0.142356 | 0.143789 | 0.129578 | seed7 负迁移 |
| condition dropout only seed42 | 0.103082 | 0.133957 | 0.134905 | 0.123981 | seed42 改善普通 l1，但整体不稳 |
| condition dropout only seed2026 | 0.109849 | 0.138109 | 0.137702 | 0.128553 | seed2026 为正，但三 seed 均值仍低于普通 l1 |
| condition dropout + hgate seed7 | 0.114077 | 0.145922 | 0.139839 | 0.133279 | 微弱正结果，h5 提升但 h30 下降 |
| condition dropout + hgate seed42 | 0.104235 | 0.130072 | 0.130690 | 0.121666 | 低于普通 l1/P83 seed42，组合门控不主推 |
| condition dropout + hgate seed2026 | 0.109982 | 0.137256 | 0.140327 | 0.129188 | seed2026 为正，但三 seed mean 仍低于普通 l1 |

严格解读：这个结果不是“复杂模块都有效”，而是一个更细的发现：`horizon-specific gate` 单独加会伤害平均 RankIC，三 seed mean=0.123017，相对 P83/P84 都为负；`condition dropout` 对 seed42/2026 有帮助或保持正向，但三 seed mean=0.127371 仍低于普通 l1 三 seed mean=0.129387；组合门控能在 seed7 把 h5 拉高并略超 baseline，seed2026 也为正，但 seed42 转负，三 seed mean=0.128044 仍低于普通 l1。当前应写成 mixed/负向消融，P86 主线优先保持普通 coarse `industry_l1`。

## 5. P85.8 最终状态

P85.8 已完成：

```text
scale=300
base branch=industry_l1 temp=0.7
condition_dropout=0/0.05
horizon_specific_gate=0/1
seeds=7/42/2026
```

目标不是继续堆 metadata，而是验证两个更论文味的设计：
1. condition dropout 能否防止 gate 只背行业 ID；
2. horizon-specific gate 能否让 h5/h20/h30 走不同专家组合；
3. 二者组合能否修复 seed42 对 P83 的轻微负 delta。

已重建：

```text
results/metrics/p85_transformer_moe_tuning_report.md
results/metrics/p85_transformer_moe_variant_stability.csv
results/metrics/p82_gate_condition_audit_report.md
results/metrics/p84_industry_transformer_moe_report.md
```

## 6. 论文口径建议

当前能安全写：

```text
We propose an industry-aware Transformer-MoE adapter initialized from a PatchTST checkpoint.
Single-seed smoke results show small positive gains over a same-capacity no-condition MoE.
However, multi-seed stability is still under audit; therefore we report it as a candidate main contribution and include condition/granularity ablations.
```

当前不能写：

```text
Transformer-MoE 稳定超过 P83/P84。
Transformer-MoE 已超过 Kronos/TimesFM/Chronos。
所有行业条件都有效。
full condition 一定优于 coarse industry。
```

## 7. 下一步 Go/No-Go

| 条件 | 决策 |
|---|---|
| P85 在 seed7/42/2026 same-seed baseline 下平均 delta_vs_P83 和 delta_vs_P84 都为正 | 升级为论文主卖点 |
| 只有 seed7 为正，seed42/2026 不稳 | 写成解释型增强分支 |
| condition dropout 改善 std 或平均 delta | 主推 dropout-MoE |
| horizon-specific gate 修复 h5/h20/h30 不一致 | 主推 horizon-aware MoE |
| dropout+hgate 只有 seed7 微正，seed42/2026 不稳 | 写成 single-seed mixed 消融，不主推 |
| P85 仍弱于 P84/P83 | 回到 P84/P60 主线，P85 作为负结果和未来工作 |
