# P81 Transformer MoE Scale Effect Plan

更新时间：2026-06-06

## 1. 为什么要做 P81

前面的实验已经得出两个重要经验：

1. P30/P31/P31b 证明数据规模和非线性 regime 对 A 股排序有影响，但这条线主要是 Ridge/HGB。
2. P13/P16/P44 证明主题、板块、流动性 regime 之间存在异质性，但这条线也主要是 tabular MoE。

最终论文主线已经切到 PatchTST / Patch Transformer。因此 P81 的目标是把这两个经验迁移回 Transformer：

```text
共享 PatchTST backbone
+ 多个 return expert head
+ soft gate
+ 300/1000/3000 scale-effect benchmark
```

## 2. 新模型

新增模型：`FinancialPatchTSTMoE`

位置：

```text
src/tsfm_finance/models/finlite.py
```

结构：

```text
OHLCV/K-line feature sequence
-> channel-independent PatchTST encoder
-> shared hidden representation
-> soft gate
-> expert return heads
-> weighted return_path / direction_path / volatility_path
```

训练入口：

```text
scripts/train_p51_financial_patch_transformer.py
  --model-family patchtst_moe
  --moe-experts 4
  --moe-gate-temperature 1.0
  --moe-balance-weight 0.01
```

这不是 HGB-MoE，而是 Transformer-MoE：专家只在 PatchTST 表征之后分化。

## 3. 规模效应实验

新增启动脚本：

```text
scripts/launch_p81_patchtst_moe_scale_detached.sh
scripts/status_p81_patchtst_moe_scale.sh
scripts/build_p81_transformer_moe_comparison_report.py
```

建议先跑：

```bash
SCALES="300 1000" SEEDS="7" EPOCHS=2 bash scripts/launch_p81_patchtst_moe_scale_detached.sh
```

如果 smoke 成功，再跑：

```bash
SCALES="300 1000 3000" SEEDS="7 42 2026" EPOCHS=4 bash scripts/launch_p81_patchtst_moe_scale_detached.sh
```

## 4. 要比较的 baseline

| 对照 | 意义 |
|---|---|
| P60 PatchTST tiny ensemble | 当前 h5 主结果 |
| P60 PatchTST dm32 ensemble | 当前 h20/h30 主结果 |
| P51 Patch Transformer 300/1000 | 早期 continuous Transformer scale 对照 |
| P30 Ridge scale benchmark | 规模效应 baseline |
| P44 soft-MoE HGB | MoE 思想的 tabular 上限/参照 |
| P81 PatchTST-MoE | 新 Transformer-MoE 主实验 |

比较报告：

```bash
python scripts/build_p81_transformer_moe_comparison_report.py
```

输出：

```text
results/metrics/p81_transformer_moe_scale_comparison_report.md
```

## 5. 成功标准

P81 不要求一次超过 P60 最强 ensemble。更科学的验收分三档：

| 档位 | 标准 | 论文含义 |
|---|---|---|
| positive | P81 单 seed 超过同容量 PatchTST 单 seed | MoE head 对 Transformer 表征有增益 |
| strong | P81 multi-seed ensemble 接近或超过 P60 tiny/dm32 | 可升级为主创新 |
| diagnostic | P81 不超过 P60，但 gate 能显示不同 regime/scale 的专家差异 | 作为“为什么后续需要 Transformer-MoE”的负/混合实验 |

## 6. 需要额外审计

1. gate entropy：防止所有样本塌缩到一个专家；
2. expert weight by horizon：看 h5/h20/h30 是否自然使用不同专家；
3. expert weight by theme/board：验证 MoE 是否真的学到行业/板块差异；
4. frozen-tail RankIC：确认不是全测试平均数好看；
5. same-date benchmark：必须和 P60/P56 同口径。

## 7. 论文写法

如果 P81 成功，论文可以新增一节：

```text
Transformer-MoE Scale Adaptation
```

核心表述：

```text
P30/P44 的规模效应和多专家结论最初来自 tabular baseline。P81 将其迁移到 TSFM 主线：共享 PatchTST backbone 学习通用 K线表示，soft gate 根据序列表征选择多个 horizon/regime expert，从而把行业异质性和数据规模效应纳入 Transformer 本体。
```

如果 P81 结果一般，也可以写：

```text
早期 tabular MoE 的收益不能直接迁移到 Transformer；这说明金融异质性不仅需要专家结构，还需要更大预训练数据、显式行业标签或更强 rolling validation。
```
