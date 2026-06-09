# P78 Benchmark Correctness Appendix

更新时间：2026-06-06

数据截止：2026-06-05。

本附录用于论文的 benchmark correctness / reproducibility 部分。它解释本文如何避免四类常见问题：

1. 指标表不可复算；
2. 不同模型测试日期或股票池不一致；
3. 使用未来信息造成 leakage；
4. 只报告好结果，不报告 split / frozen / negative caveat。

## A. Overall Audit Result

P71 benchmark correctness audit 的总结果：

| status | count |
|---|---:|
| PASS | 17 |
| WARN | 1 |
| FAIL | 0 |
| MISSING | 0 |

唯一 WARN：

| warning | evidence | interpretation |
|---|---|---|
| p70_label_split_crossing | train/val label windows crossing split boundary = 6732; test crossing rows = 0 | P70 训练/验证边界需要标注风险，但主 test split 干净 |

论文可写表述：

```text
We audited the benchmark bookkeeping and recomputed the key summary tables from lower-level rows. The audit produced 17 PASS, 1 WARN, 0 FAIL and 0 MISSING checks. The only warning concerns h12 train/validation label windows crossing calendar split edges, while the test split has zero crossing rows.
```

## B. What Was Recomputed

| area | check | audit result |
|---|---|---|
| benchmark coverage | P56/P60/P63/P64/P69/P70 required files | all required files present |
| P56 same-date return benchmark | overlap metadata | h1/h5/h20/h30 common dates and model counts match |
| P56 same-date table | recomputed table fields | mismatched cells = 0, max abs error = 9.71e-17 |
| P60 DLinear summary | paper-style baseline | groups = 6, mismatched cells = 0 |
| P64 h12 n24 leaderboard | same-window summary | groups = 17, missing rows = 0, max abs error = 3.33e-16 |
| P69 expanded RankIC | expanded h12 summary | groups = 42, max abs error = 4.44e-16 |
| P70 freeze leaderboard | expanded h12 freeze table | missing source rows = 0, mismatched cells = 0 |
| P69/P70 investment simulation | portfolio summary | strategy groups = 84, max abs error = 9.99e-16 |
| P70 recent guard | guard summary | max abs error = 5e-07 due to CSV rounding |
| P70 target labels | target_return_12 recompute | total mismatches = 0, max abs error = 1.86e-15 |
| reversal_40 formula | causal past-return reversal | recomputed score matches exactly |

解释：绝大多数误差在 1e-15 量级，是浮点复算差异；P70 guard 的 5e-07 来自 CSV 保留 6 位小数。

## C. Same-Date and Same-Window Control

本文区分两种公平比较：

### C.1 Same-date RankIC

用于 h5/h20/h30 主 benchmark：

```text
universe = all-A 300
test dates = 552 common dates
mean assets/date ~= 299
metric = daily cross-sectional RankIC
```

所有进入 P56/P60 主表的模型都被重算到共同日期，避免“模型 A 在容易日期上测试，模型 B 在困难日期上测试”。

### C.2 Same-window h12

用于 Kronos direct transfer 对照：

```text
universe = all-A 300
horizon = h12
calendar windows = P63/P64 common target windows
models = Kronos-small/base, Ridge, DLinear, PatchTST, reversal rules
```

Kronos 原论文结果不能直接和本文 h5/h20/h30 分数硬比。因此本文额外建立 h12 same-window direct transfer benchmark，只比较公开 Kronos-small/base 在同一 A 股窗口上的直接迁移表现。

## D. Split Boundary and Purged/Embargo Interpretation

P71 的唯一 WARN 是：

```text
p70_label_split_crossing:
    train/val crossing rows = 6732
    test crossing rows = 0
```

含义：

1. P70 h12 的部分 train/val 标签窗口跨过 calendar split boundary；
2. 这不等于 test 泄漏，因为 test crossing rows = 0；
3. 论文中使用 P70 作为 post-lock / exact-common 对照时必须标注 train/val boundary risk；
4. 更严格的未来工作应对 h12 训练阶段加入 purged / embargo split。

论文推荐写法：

```text
The h12 test evaluation is clean under the current audit. However, because some train/validation h12 label windows cross calendar split boundaries, we treat P70 as a controlled adaptation experiment rather than a deployment-ready trading model.
```

## E. Leakage Checks

### E.1 Future return labels

P70 target_return_12 被审计脚本重新计算：

```text
target_return_12 = log(close[t+12] / close[t])
```

结果：

```text
total mismatches = 0
max_abs_error = 1.86e-15
```

说明标签公式与脚本输出一致。

### E.2 reversal_40

reversal_40 是强 baseline，也是最容易被质疑的部分。P71 审计确认其公式为历史反转：

```text
reversal_40_score = - past_return_40
past_return_40 = log(close[t] / close[t-40])
```

审计结果：

```text
mismatches = 0
max_abs_error = 1.72e-15
```

结论：reversal_40 使用的是历史价格，不是未来收益泄漏。它很强是金融市场 regime 的结果，不是数据泄漏。

## F. Metric Definitions

### F.1 RankIC

```text
RankIC_{t,h} = SpearmanRankCorr(score_{i,t,h}, true_return_{i,t,h})
MeanRankIC_h = mean_t RankIC_{t,h}
```

用途：评估同一日期内资产相对强弱排序。

### F.2 WQL

Weighted Quantile Loss 用于概率预测。对分位数 \(q\)：

```text
Pinball_q(y, yhat_q) =
    q * (y - yhat_q)        if y >= yhat_q
    (1 - q) * (yhat_q - y)  otherwise
```

WQL 越低越好。本文的 WQL 分支是 Chronos-style probabilistic audit，不等同于完整 Chronos sample-path decoder。

### F.3 OHLC price-channel RankIC

P60.4 定义：

```text
target_open_h  = log(open[t+h]  / close[t])
target_high_h  = log(high[t+h]  / close[t])
target_low_h   = log(low[t+h]   / close[t])
target_close_h = log(close[t+h] / close[t])
```

然后对 open/high/low/close 四个通道分别计算 date-level RankIC，再取均值。

### F.4 Realized volatility MAE

P56.4 的 target 是未来 close-return realized volatility：

```text
rv_h = sqrt(sum_{k=1..h} log_return[t+k]^2)
```

指标为 MAE / RMSE / R2 / Spearman。本文主要报告 MAE，并承认 Ridge K-line volatility 是很强 baseline。

### F.5 Investment simulation

```text
long_only_top20 = mean(return of top 20 scored assets)
long_short = mean(top20 returns) - mean(bottom20 returns)
net = holding_return - transaction_cost * turnover
```

本文主口径为：

| item | setting |
|---|---|
| transaction cost | 10 bps |
| selection | top20 / top-bottom20 |
| sampling | nonoverlap |
| robustness | frozen_tail_120 |

这是 research simulation，不是实盘收益。

## G. Negative Results Recorded

| negative / mixed result | evidence | why it matters |
|---|---|---|
| pure token LM weak | P52 h5/h20/h30 = 0.038162/0.037824/0.036783 | next-token CE 与收益排序错配 |
| long context direct degrades | P57 P51 context240 h5/h20/h30 = 0.048805/0.060629/0.063648 | 长上下文不能直接堆 |
| official tokenizer not automatically best | official adapter weighted=0.054244 < P53.11=0.066711 | blind reuse 预训练 tokenizer 不够 |
| simple volatility Transformer weak | P51 joint vol head MAE worse than Ridge | return objective 不能自动学风险 |
| investment h5/h30 frozen long-short weak | early selector h5=-0.001583, h30=-0.011085 | 高 RankIC 不等于可部署多空 |
| asym-short not default | P60.8 selector frozen mean=0.015136 < P60.2m=0.015861 | 创新分支有效但不替代主策略 |
| h12 last20 fails | P70 last20 best RankIC/portfolio still negative | recent regime 未解决 |
| reversal_40 remains strong | P64 n24 reversal_40=0.081169 | 简单因子是必须承认的强边界 |

这些负结果应保留在论文中，因为它们支撑本文的科学严谨性：我们不是只挑一个最好的数字，而是在同一 benchmark 下记录模型适配失败和边界。

## H. Data Cutoff

本文所有主结论的数据截止为：

```text
2026-06-05
```

不再等待 2026-06-10、2026-07-01 或 2026-07-15 的未来真实标签回填。未来真实收益回填只作为 future work，不作为本文主实验阻塞项。

论文推荐写法：

```text
All experiments in the paper use data up to 2026-06-05. We do not retroactively update the labels after the paper cutoff. Future-return backfilling after this date is left as future work.
```

## I. Appendix Claim

本附录支持以下论文 claim：

```text
The reported benchmark tables are reproducible under the original scripts and lower-level metric rows. The audit passes all core same-date, same-window, target-label, reversal-factor and investment-simulation checks, with one explicitly disclosed train/validation split-boundary warning for the h12 adaptation branch.
```

中文版本：

```text
本文报告的 benchmark 表格可以由原始脚本和底层指标明细复算。审计通过了 same-date、same-window、目标标签、历史反转因子和投资仿真的核心检查；唯一 WARN 是 h12 adaptation 分支存在 train/val split 边界标签窗口 crossing，本文已明确披露。
```
