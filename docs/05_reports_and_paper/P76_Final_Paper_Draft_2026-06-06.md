# 有限算力下的金融时间序列基础模型迁移：基于 PatchTST、K线 Token 与分层 Benchmark 的 A 股横截面排序系统

版本：P76 初稿

更新时间：2026-06-06

数据截止：2026-06-05

## 摘要

时间序列基础模型试图通过大规模预训练学习可迁移的时序表示。TimesFM 强调连续数值 patch 和通用 forecasting，Chronos 将时间序列量化为 token 并使用语言模型式 cross-entropy 训练，Kronos 则进一步面向金融 OHLCV/K线，提出金融 tokenizer、return RankIC、volatility 和 investment simulation 等评价方式。本文研究的问题不是单只股票的点价格预测，而是在同一交易日内对 A 股股票预测未来收益的相对排序。该任务更接近量化选股中的横截面 alpha 评估，因此本文以 all-A 300 same-date RankIC 为主指标，并补充 WQL、OHLC price-channel RankIC、realized volatility MAE 和 Qlib-style 投资仿真。

在有限课程算力下，本文没有声称超过 TimesFM、Chronos 或 Kronos 的完整论文 SOTA，而是构建了一个统一 A 股金融 TSFM benchmark，并系统比较连续 Patch Transformer、PatchTST、Kronos-style token adapter、DLinear、Ridge K-line、公开 Kronos-small/base direct transfer 和简单 reversal 因子。实验显示，P60 PatchTST rank-mean ensemble 在 all-A 300 common-date benchmark 上达到 h5/h20/h30 RankIC = 0.110129/0.134906/0.139007，超过 Ridge K-line、DLinear 和 P51 Patch Transformer 等强 baseline。进一步的 dev-locked selector 在 10bps 成本、nonoverlap 组合仿真中，all 与 frozen_tail_120 三个周期均为正。本文还提出 return-aware / horizon-aware token adapter、horizon-specific model selector、asymmetric short-leg rank loss 和 h12 residual adapter 等任务适配方法，并通过负结果和 benchmark correctness audit 控制结论边界。

关键词：时间序列基础模型；金融时间序列；PatchTST；Kronos；RankIC；A 股；横截面排序

## 1. 引言

金融时间序列预测经常被误解为“预测明天涨跌”。然而，在真实量化研究中，更常见也更稳定的问题是横截面排序：在同一个交易日内，模型对一组资产打分，并希望高分资产未来收益相对更高。即使市场整体下跌，一个模型只要能把跌得少或反弹更强的资产排在前面，仍然具有研究价值。

近年来，时间序列基础模型提供了新的建模视角。TimesFM 证明了 patch-based Transformer 可以在多种时间序列 forecasting 任务上迁移；Chronos 将数值序列离散为 token，使时间序列预测变成语言建模问题；Kronos 则把金融 K线视作市场语言，使用 OHLCV tokenizer 和自回归 Transformer 学习金融市场状态。它们共同说明：金融序列不应只看 close price，也不应只看单一 MAE 指标。

但这些论文的原始 benchmark 与本文任务并不相同。TimesFM 和 Chronos 的主任务多为通用 forecasting，Kronos 虽然最接近金融任务，但其原论文依赖大规模多市场预训练和不同测试集合。为了避免把不同数据集、不同 horizon、不同指标上的分数硬拼在一起，本文重新设计了统一 A 股金融 TSFM benchmark。

本文贡献如下：

1. 提出一个分层 A 股金融 TSFM benchmark，将 all-A 300 same-date RankIC 作为主任务，并补充 WQL、OHLC、volatility、Kronos h12 direct transfer 和 Qlib-style investment simulation。
2. 在同一测试集上系统比较 PatchTST、Patch Transformer、DLinear、Ridge、Kronos-style token adapter、公开 Kronos-small/base 和 reversal 因子。
3. 提出 horizon-specific PatchTST rank ensemble 与 dev-locked investment selector，证明短线与中长线需要不同容量和策略。
4. 设计 return-aware / horizon-aware token adapter，验证纯 next-token CE 与收益排序目标存在错配。
5. 从 long-short 失败诊断出发提出 asymmetric short-leg rank loss，说明金融模型创新可以由失败模式驱动，而不是只扩大模型。
6. 通过 P71 benchmark correctness audit 固定数据截止、复算指标、检查 split boundary 和 reversal leakage，使实验口径可审计。

## 2. 相关工作

### 2.1 TimesFM 与连续值时间序列 Transformer

TimesFM 使用大规模 patch-based Transformer 进行通用时间序列 forecasting。它给本文的主要启发是：连续时间序列可以通过 patch 表示降低序列长度，并在多 horizon 上复用同一表示。本文的 P51 Patch Transformer 和 P60 PatchTST 都沿用了这种连续值建模方向，但输出目标从点 forecasting 改为 A 股横截面未来收益排序。

### 2.2 Chronos 与 time-series-as-language

Chronos 将连续数值量化为 token，并使用 T5 风格模型通过 cross-entropy 训练。它强调概率预测和 WQL/MASE 等指标。本文在 P52/P53 中借鉴 tokenization 思想，并在 P60.3 中补充 WQL/quantile head。不过，本文实验发现纯 next-token CE 并不能自动带来强 RankIC，因此进一步提出 return-aware 和 horizon-aware adapter，让 token 表示直接服务于未来收益排序。

### 2.3 Kronos 与金融 K线 foundation model

Kronos 是本文最接近的相关工作。它使用金融 OHLCV tokenizer 和自回归 Transformer，并在 return RankIC、price forecasting、volatility 和 investment simulation 上评价模型。本文沿用 Kronos 的金融 benchmark 思想，但不复刻 500M 级大模型训练，而是在课程算力下补做公开 Kronos-small/base direct transfer 和 official Kronos tokenizer 对照。实验显示，公开 Kronos 模型 direct transfer 在 A 股 h12 上有正信号，但不是无条件最优。

### 2.4 PatchTST、DLinear 与强 baseline

PatchTST 和 DLinear 是时间序列论文中常见强 baseline。本文将它们放入同一 all-A 300 same-date benchmark。实验显示，DLinear 和 Ridge K-line 都非常强，说明金融任务中简单模型不能被随意删掉；PatchTST rank ensemble 最终超过这些 baseline，但 h12 上 reversal_40 仍是重要失败边界。

## 3. 任务定义与评价指标

给定股票 \(i\) 在日期 \(t\) 前的一段 OHLCV/K线序列，模型输出未来 \(h\) 日收益的排序分数：

```text
score_{i,t,h} = f(OHLCV_{i,t-L:t}, h)
```

真实标签为未来 log return：

```text
y_{i,t,h} = log(close_{i,t+h} / close_{i,t})
```

主指标为同日横截面 RankIC：

```text
RankIC_{t,h} = SpearmanRankCorr(score_{i,t,h}, y_{i,t,h})
MeanRankIC_h = mean_t RankIC_{t,h}
```

RankIC 衡量的是相对排序能力，而不是方向准确率。本文还补充投资式评价：

```text
top20_long = mean(return of top 20 scored assets)
long_short = mean(return_top20) - mean(return_bottom20)
net_return = holding_return - cost * turnover
```

P60.5 使用 10bps 成本、nonoverlap 窗口、AER、IR、turnover、max drawdown 和 positive period rate 进行研究型仿真。

## 4. Benchmark 设计

本文 benchmark 详细说明见 `P73_Benchmark_Rationale_2026-06-06.md`，结果展示包见 `P75_Result_Visualization_Pack_2026-06-06.md`。

主 benchmark 为 all-A 300 same-date RankIC：

| 项目 | 口径 |
|---|---|
| universe | all-A 300 |
| test dates | 552 common dates |
| mean assets/date | about 299 |
| horizons | h5 / h20 / h30 |
| metric | daily cross-sectional RankIC |
| robustness slice | frozen_tail_120 |

补充 benchmark 包括：

| benchmark | 对齐来源 | 回答的问题 |
|---|---|---|
| Monash Bitcoin scaled MAE / WQL | TimesFM / Chronos | 通用 forecasting 能力 |
| all-A 300 RankIC | Kronos / 金融选股 | 横截面排序能力 |
| Chronos-style WQL | Chronos | 概率预测和不确定性 |
| OHLC price-channel RankIC | Kronos | 排序信号能否迁移到价格通道 |
| realized volatility MAE | Kronos | 风险预测能力 |
| Qlib-style investment simulation | Kronos / Qlib | 排序能否转为成本后组合表现 |
| h12 direct transfer | Kronos | 公开 foundation model 直接迁移是否自动胜出 |

P71 correctness audit 结果为 17 PASS / 1 WARN / 0 FAIL / 0 MISSING。唯一 WARN 是 h12 train/val 标签窗口有 split crossing，test crossing=0。因此本文主测试结论可用，但需要在 appendix 标注训练边界污染风险。

## 5. 方法

### 5.1 Continuous Patch Transformer and PatchTST

P51 和 P60 使用连续 OHLCV/K线特征作为输入。模型将历史窗口切为 patch，通过 Transformer 编码后输出 h5/h20/h30 分数。P60 PatchTST 在 P51 基础上增加三项关键设计：

1. tiny 与 dm32 容量消融；
2. seed7 / seed42 / seed2026 多 seed；
3. rank-mean ensemble，即先把每个 seed 的预测转为同日 centered rank，再平均。

rank-mean ensemble 减少了不同 seed 原始分数尺度不一致的问题，更符合 RankIC 的排序目标。

### 5.2 Date-rank Fine-tune and Horizon Selector

P60.2i-P60.2m 发现，从零训练 date-rank micro-batch 效果不如 random-batch 主训练，但在 random checkpoint 上做低权重 date-rank fine-tune 可以改善 frozen h20/h30 稳定性。最终 P60.2m 使用 dev_test 锁定每个 horizon 的模型和策略：

| horizon | locked model | locked strategy |
|---:|---|---|
| h5 | date-rank fine-tune ensemble | long-short top/bottom20 |
| h20 | dm32 PatchTST ensemble | long-short top/bottom20 |
| h30 | date-rank fine-tune ensemble | long-only top20 |

该 selector 没有偷看 frozen_tail_120，因此比事后挑选更适合作为论文主策略。

### 5.3 Kronos-style Token Branch

P52 先构造 deterministic K线 token，并训练 causal Transformer 做 next-token prediction。P53 进一步训练 learned tokenizer，并加入 future return regression、direction classification 和 horizon-conditioned cached adapter。其核心思想是：

```text
token 不只要重构过去 K线，
还要保留对未来收益排序有用的信息。
```

官方 Kronos tokenizer 对照显示，official token cache code usage 健康，但 downstream adapter weighted RankIC=0.054244，低于 P53.11 return-aware cached adapter 的 0.066711 和 P53.13.7 rank ensemble 的 0.075281。这说明 blind reuse 预训练 tokenizer 不一定最适合 A 股横截面收益排序。

### 5.4 Asymmetric Short-leg Rank Loss

P60.6 将 long-short 组合拆成 long leg 和 short leg，发现 frozen h5/h30 失败主要来自 bottom basket 不稳。P60.7/P60.8 因此对 pairwise rank loss 中涉及 bottom 20% 真实收益资产的 pair 加权：

```text
if lower-return asset belongs to bottom 20%:
    pair_loss *= rank_tail_weight
```

该设计不是追求更高平均 RankIC，而是针对金融 long-short 的失败模式优化 bottom leg。

### 5.5 H12 Residual Adapter

为了和 Kronos direct transfer 做同窗口对照，P63/P64/P70 固定 all-A 300 h12 benchmark。P70 在 strong baselines 上训练 residual rank adapter，学习 candidate score 与 reversal/Ridge/DLinear/Kronos 之间的残差排序。它在 post-lock 和 exact common Kronos subset 上提升明显，但 last20 仍失败，因此只作为 task/domain adaptation 证据，不作为部署策略。

## 6. 实验结果

### 6.1 主 RankIC 结果

表 1 对应 P75 Table 2。

| model | h5 | h20 | h30 | 结论 |
|---|---:|---:|---:|---|
| P60 PatchTST tiny rank-mean ensemble | 0.110129 | 0.130091 | 0.127746 | h5 最强 |
| P60 PatchTST dm32 rank-mean ensemble | 0.108277 | 0.134906 | 0.139007 | h20/h30 最强 |
| P60 PatchTST tiny single seed | 0.104281 | 0.124948 | 0.126427 | 强单模型 |
| P51 Patch Transformer context60 no-CE | 0.098576 | 0.121893 | 0.126279 | 早期连续 Transformer |
| Ridge K-line | 0.099169 | 0.118418 | 0.114400 | 强 tabular baseline |
| DLinear | 0.097202 | 0.108891 | 0.115999 | 强论文 baseline |
| P53 token adapter ensemble | 0.067735 | 0.079889 | 0.088785 | token branch 正信号 |
| P52 token LM probe | 0.038162 | 0.037824 | 0.036783 | pure LM 排序弱 |

结论：当前最强金融排序主线来自 P60 PatchTST rank ensemble，而不是早期 HGB 或纯 token LM。h5 更偏 tiny，小容量短线更稳；h20/h30 更偏 dm32，说明 horizon-specific capacity 是必要的。

### 6.2 投资仿真

表 2 对应 P75 Figure 3。

| scope | horizon | selected model | selected strategy | AER | IR | max drawdown |
|---|---:|---|---|---:|---:|---:|
| all | h5 | date-rank fine-tune | long-short | 0.457981 | 7.107912 | -0.058262 |
| all | h20 | dm32 ensemble | long-short | 0.273528 | 11.012202 | -0.025512 |
| all | h30 | date-rank fine-tune | long-only | 0.307421 | 5.246482 | -0.217990 |
| frozen_tail_120 | h5 | date-rank fine-tune | long-short | 0.036715 | 0.534390 | -0.058262 |
| frozen_tail_120 | h20 | dm32 ensemble | long-short | 0.188319 | 6.651194 | -0.009430 |
| frozen_tail_120 | h30 | date-rank fine-tune | long-only | 0.268033 | 8.357206 | -0.056797 |

这说明 RankIC 信号可以转化为研究型组合表现。但 frozen h20/h30 窗口只有 6 和 4，不能把 IR 写成稳定实盘收益证明。

### 6.3 Token Adapter Ablation

| branch | h1 | h5 | h20 | h30 | weighted | 结论 |
|---|---:|---:|---:|---:|---:|---|
| P53.11 return-aware cached adapter | 0.033185 | 0.067748 | 0.064642 | 0.071511 | 0.066711 | return-aware token 有效 |
| P53.5 official Kronos token adapter | 0.011936 | 0.041259 | 0.053370 | 0.061770 | 0.054244 | official token 有信号但不自动胜出 |
| P53.13.7 rank-mean ensemble | 0.023063 | 0.051495 | 0.079434 | 0.081938 | 0.075281 | 最强 token branch |

结论：tokenization 有研究价值，但必须针对收益排序和 horizon 做适配；纯 next-token CE 与本任务存在目标错配。

### 6.4 Kronos Direct Transfer and H12 Residual Adapter

P64 h12 n24 same-window leaderboard 显示：

| model | mean RankIC |
|---|---:|
| reversal_40 | 0.081169 |
| Ridge h12 | 0.065556 |
| reversal_5 | 0.063333 |
| DLinear h12 | 0.060017 |
| Kronos-small | 0.057195 |
| PatchTST seed2026 h12 | 0.056216 |
| Kronos-base | 0.052138 |

P70 进一步显示，post-lock 214 dates 上 residual-DLinear RankIC=0.094046，高于 DLinear=0.086123；exact common 11-window 上 residual-Ridge=0.103189，高于 Kronos-small=0.052370 和 Kronos-base=0.033989。

严格结论是：公开 Kronos direct transfer 有正信号，但不是 A 股 h12 的无条件最优；本文可以说超过 Kronos-base direct transfer，部分本地模型超过 Kronos-small direct transfer，但不能说超过完整 Kronos SOTA。

### 6.5 Short-leg Failure and Asymmetric Loss

P60.6 诊断如下：

| scope | horizon | mean long leg | mean short leg | bad short fail rate |
|---|---:|---:|---:|---:|
| frozen_tail_120 | h5 | 0.002600 | -0.000938 | 91.67% |
| frozen_tail_120 | h20 | 0.012649 | 0.003647 | 66.67% |
| frozen_tail_120 | h30 | 0.016692 | -0.006703 | 100.00% |

P60.8 asym-short ensemble 的 frozen long-short net 为 h5/h20/h30=0.000980/0.016827/0.013800，高于 date-rank fine-tune 的 0.000728/0.015702/0.008601。但加入 dev-locked selector 后 frozen mean=0.015136，略低于原 P60.2m=0.015861。因此它是有效创新分支，但暂不替换默认策略。

### 6.6 补充 Benchmark

P60.3e hybrid probabilistic selector 的 test macro WQL=0.678227，接近 test oracle=0.677102。P60.4 OHLC price-channel RankIC 为 h5/h20/h30=0.112136/0.134946/0.139424。P56.4 realized volatility 中，regularized Ridge + Transformer stack 的 MAE 为 0.023648/0.041759/0.048575，小幅优于 Ridge K-line vol 的 0.023938/0.042168/0.048768。

这些结果说明：排序、概率、价格通道、波动率和投资仿真是不同能力，不能只看一个指标。

## 7. 讨论

### 7.1 为什么简单 baseline 很强？

金融日线数据噪声极高，短期收益经常由宏观、消息、情绪和资金面共同驱动。Ridge K-line、DLinear 和 reversal 因子本身就是很强的归纳偏置。本文没有删掉这些 baseline，而是把它们作为必须超过的门槛。P64 中 reversal_40 仍高于多数 learned h12 模型，这是一条重要失败边界。

### 7.2 为什么 foundation model direct transfer 不一定赢？

Kronos 在原论文中通过大规模多市场预训练获得金融表征，但 direct transfer 到 A 股 h12 仍受市场结构、horizon、样本窗口和排序目标影响。P64/P70 说明任务适配非常重要：公开 Kronos-small/base 有正信号，但 A 股同窗口上本地 residual adapter 与强 baseline 可以更强。

### 7.3 为什么不只训练更大模型？

项目早期确实尝试了更长 context、更大数据池和不同模型结构，但结果显示“扩大”不自动提升。真正带来稳定结论的，是把 benchmark、horizon、token 目标、investment simulation 和失败模式拆开。P60.8 asymmetric loss 就来自 short-leg 失败诊断，而不是盲目堆参数。

## 8. 局限性

1. 数据截止为 2026-06-05，未来真实收益回填不进入本文主实验。
2. 本文没有从零训练 TimesFM/Chronos/Kronos 规模的大模型。
3. Kronos-large 未开源，本文只比较公开可运行的 small/base direct transfer。
4. P60 investment simulation 是历史研究仿真，不是实盘收益。
5. h20/h30 frozen nonoverlap 窗口较少，不能过度解释 IR。
6. P70 last20 仍失败，说明近期 regime 失效没有完全解决。
7. ETF scorer 是轻量覆盖层，不是完整 token model ETF retrain。

## 9. 可复现性与开源计划

本文实验主要由 `scripts/` 中的训练、评估和审计脚本驱动。建议开源范围包括：

| 类型 | 建议 |
|---|---|
| 代码 | 开源 `scripts/`、`src/`、`configs/`、`demo/` |
| 指标 | 开源小型 `results/metrics/*.md` 和核心 summary CSV |
| 数据 | 不直接发布全 A 原始行情，提供 baostock/yfinance 下载脚本和 cutoff 说明 |
| 权重 | 可开源小模型 checkpoint 或只给命令与摘要，视课程要求决定 |
| 安全 | 删除 SSH 地址、密码、API token 和任何投资建议式描述 |

P77 将进一步写成正式 reproducibility checklist。P78 将把 P71 correctness audit 写成 appendix。P79 将整理 claim control table。P80 将把 demo 顺序与本文图表编号对齐。

## 10. 结论

本文在有限算力下完成了从通用 TSFM 思想到 A 股金融横截面排序任务的系统迁移。实验表明，PatchTST rank ensemble 是当前最强主线，return-aware token adapter 提供了有价值的 Kronos/Chronos-style 结构创新，dev-locked investment selector 能把 RankIC 转化为成本后研究组合表现，asymmetric short-leg loss 则展示了由金融失败模式驱动的训练目标改造。

本文最重要的结论不是“我们超过了完整 Kronos”，而是：

```text
在统一、可复算、同测试集的 A 股 benchmark 下，
有限算力也可以构建严谨的金融 TSFM 迁移系统；
但所有正结果都必须和强 baseline、直接迁移模型、投资仿真、负结果和 claim 边界一起报告。
```
