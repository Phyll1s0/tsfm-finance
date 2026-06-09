# P15 GPU TSMixer Model Card

更新时间：2026-06-06

## 1. 模型定位

P15 是本项目第一条正式 GPU 神经网络训练分支。它的作用不是替代后续 P60/P70 的最终 PatchTST 主线，而是证明：

```text
在个人 ETF/fund 关注池上，轻量 TSFM 序列模型可以从 OHLCV/K线窗口中学习横截面收益排序信号；
但不同预测周期需要不同专家，不能把一个 TSMixer sweep 包装成全周期最强模型。
```

最终定位：

| 结论 | 状态 |
|---|---|
| 作为 h5 短线 TSFM 专家 | 可以保留 |
| 作为 h20/h30 主专家 | 不推荐，后续 P19/P21c 更强 |
| 替代 P60 PatchTST all-A 主线 | 不推荐，P60 是更大股票池、更严谨 benchmark |
| 作为答辩里的早期 GPU 训练证据 | 推荐保留 |

## 2. 训练设置

| 项目 | P15 设置 |
|---|---|
| 数据 | personal watchlist ETF/fund K线特征 |
| 特征文件 | `data/processed/p15_finlite_personal_watchlist_etf_features_h5_h20_h30.csv` |
| 行数 | 39,188 |
| 任务 | h5 / h20 / h30 future return 横截面排序 |
| 模型 | TSMixer-small |
| context | 20 / 60 |
| d_model | 128 |
| blocks | 4 |
| seeds | 7 / 42 / 2026 |
| batch | date batch |
| loss | return regression + rank loss |
| 选择指标 | validation RankIC |
| 设备 | NVIDIA GeForce RTX 4060 Laptop GPU |
| CUDA/AMP | CUDA, AMP=True |

核心训练输出：

| 文件 | 用途 |
|---|---|
| `results/metrics/p15_gpu_tsmixer_personal_watchlist_etf_full_report.md` | full sweep 总报告 |
| `results/metrics/p15_gpu_tsmixer_personal_watchlist_etf_full_comparison.csv` | 18 个组合的对照表 |
| `results/metrics/p16_vs_p15_context20_report.md` | P16 theme residual 与 P15 context20 对照 |
| `results/metrics/p21c_rank_ensemble_benchmark_report.md` | P15 在后续 horizon selector 中的实际去留 |

## 3. P15 原始结果

P15 context20 三 seed 均值：

| model | horizon | mean RankIC | std | positive rate | long-short spread |
|---|---:|---:|---:|---:|---:|
| P15 plain TSMixer | h5 | 0.044832 | 0.012097 | 55.11% | 0.000918 |
| P15 plain TSMixer | h20 | 0.025106 | 0.028562 | 53.83% | 0.003405 |
| P15 plain TSMixer | h30 | 0.034614 | 0.025778 | 56.93% | 0.006258 |

P15 full sweep 中的最佳单 seed：

| horizon | context | seed | RankIC | positive rate | long-short spread | 解释 |
|---:|---:|---:|---:|---:|---:|---|
| h5 | 20 | 42 | 0.058762 | 54.56% | 0.001102 | 最强短线单体 |
| h20 | 20 | 42 | 0.046994 | 57.12% | 0.005563 | 单 seed 好，但多 seed 方差较大 |
| h30 | 20 | 42 | 0.059638 | 62.77% | 0.007517 | 单 seed 好，但后续被 P19/P21c 替换 |

直接观察：

1. context20 明显比 context60 更适合这个小 ETF/fund 池。
2. seed42 在三个周期都很强，但 seed2026 的 h20/h30 明显退化，说明 P15 存在训练方差。
3. P15 的最可信优势是 h5，而不是 h20/h30。

## 4. 与轻量模型对照

早期轻量模型使用同一类 personal ETF/fund 数据，但模型形态不同：P9/P12/P13 主要是线性回归、概率分类和低容量 MoE。它们不是 TSFM，但构成必须超过的强 baseline。

| model | protocol | h5 RankIC | h20 RankIC | h30 RankIC | 结论 |
|---|---|---:|---:|---:|---|
| P15 TSMixer context20 mean | date split | 0.044832 | 0.025106 | 0.034614 | h5 明显有价值，h20/h30 不稳 |
| P15 TSMixer best single seed | date split | 0.058762 | 0.046994 | 0.059638 | 单 seed 强，但不能当稳健主结论 |
| P9 guarded flat/within | purged/embargo | 0.039792 | 0.064962 | 0.052134 | h20/h30 轻量 K线基线很强 |
| P12 return-bin CE | purged/embargo | 0.030033 | 0.053404 | 0.038420 | CE 概率分类有正信号，但不如最佳 flat |
| P13 low-capacity MoE | purged/embargo | 0.021342 | 0.053636 | 0.032111 | MoE 没有稳定超过单专家 |
| P13 best raw expert | purged/embargo | 0.029063 | 0.064012 | 0.053287 | 最佳专家仍接近 flat K线 |

对照结论：

1. P15 在 h5 上超过 P9/P12/P13 的主要轻量口径，是短线神经序列专家。
2. P15 在 h20/h30 上没有稳定超过 P9/P13 的 flat K线强基线。
3. 因此 P15.5 的正确结论不是“GPU 模型全面更强”，而是“GPU TSMixer 为 h5 提供了有用专家，h20/h30 需要 path/head/selector 改造”。

## 5. 与后续 TSFM 分支关系

P16 theme residual TSMixer：

| family | h5 RankIC | h20 RankIC | h30 RankIC | 结论 |
|---|---:|---:|---:|---|
| P15 plain TSMixer | 0.044832 | 0.025106 | 0.034614 | h5 最稳 |
| P16 theme residual TSMixer | 0.036774 | 0.032842 | 0.034029 | 只改善 h20 |

P21c horizon-specialist selector：

| horizon | 被选择专家 | RankIC | 说明 |
|---:|---|---:|---|
| h5 | P15 plain TSMixer seed-rank ensemble | 0.054990 | P15 被保留下来 |
| h20 | P19 TimesFM-style path expert | 0.059457 | P15 被替换 |
| h30 | P19 TimesFM-style path expert | 0.049334 | P15 被替换 |

这说明 P15 的价值最终被吸收到 horizon-specialist ensemble 中：它负责短线，P19 path head 负责中长线。

## 6. 与 Kronos / Chronos / TimesFM 口径的关系

P15 不是 Kronos/Chronos/TimesFM 的严格同 benchmark 对照：

| 论文线索 | P15 是否对齐 | 说明 |
|---|---|---|
| TimesFM continuous time-series forecasting | 部分对齐 | P15 用连续 K线序列输入，但评价是 RankIC，不是 MASE/WQL |
| Chronos token + cross-entropy | 不对齐 | P15 不是 T5 token LM，也没有 sample-path probabilistic decoding |
| Kronos OHLCVA financial foundation model | 部分对齐 | P15 使用 K线金融输入，但不是大规模金融预训练 foundation model |

严谨对照已经由后续 P56/P60/P63/P64/P70 完成：

| 对照 | 当前结论 |
|---|---|
| Bitcoin TimesFM/Chronos | 单独用 scaled MAE/MASE/WQL 报告，不能和 P15 RankIC 混比 |
| Kronos-small/base h12 direct transfer | P64 n24 表明本地 Ridge/DLinear/PatchTST 部分超过 direct transfer，但 reversal_40 仍最强 |
| P70 h12 residual adapter | exact common 11-window 子集高于 Kronos-small/base，但 last20 仍失败 |

所以 P15 的报告边界是：它是早期 GPU TSFM 训练证据，不是业界 foundation model 对照的最终证据。

## 7. 是否值得替代轻量 adapter

最终判断：

| 场景 | 是否使用 P15 | 理由 |
|---|---|---|
| personal ETF h5 研究排序 | 使用 | P15/P21c 中 h5 保留 P15，RankIC 约 0.055 |
| personal ETF h20/h30 排序 | 不作为单体主模型 | P9/P13/P19/P21c 更稳 |
| all-A 300 主 benchmark | 不使用 | P60 PatchTST / DLinear / Ridge 是更严谨同测试集主线 |
| 答辩展示“我们真的训练过神经 TSFM” | 使用 | P15 是 CUDA/AMP/full sweep 的第一条完整证据 |

一句话结论：

```text
P15 GPU TSMixer 是成功的短线专家和训练链路证明，但不是最终总冠军；
它应作为 P21c 的 h5 专家和 P60/P70 主线之前的技术演进证据写入报告。
```

## 8. 风险与边界

1. P15 的个人 ETF/fund 股票池只有约 37 个资产，横截面较小。
2. P15 的 h20/h30 seed 方差明显，不能只报 seed42 单点结果。
3. P15 的 split 与 P9/P12/P13 的 purged/embargo 口径不完全相同，因此表格只作为阶段对照，不能当最终同 benchmark 胜负。
4. P15 没有加入交易成本、换手率、frozen tail、last20 guard，这些由后续 P60/P70 补上。
5. P15 不构成投资建议，也不能用于直接实盘下单。

