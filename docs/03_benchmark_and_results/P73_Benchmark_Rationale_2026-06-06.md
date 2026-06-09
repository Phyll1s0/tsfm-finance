# P73 Benchmark Rationale

更新时间：2026-06-06

本文数据截止：2026-06-05。

## 1. 为什么需要重新设计 benchmark

本项目研究的是金融时间序列基础模型迁移，但最终任务不是通用时间序列 forecasting，也不是单只股票的点价格预测，而是：

```text
在同一个交易日内，对一组 A 股股票预测未来收益的相对排序。
```

这和 TimesFM、Chronos、Kronos 原论文中的 benchmark 有交集，但不能直接混比：

| 论文 | 原始 benchmark 重点 | 为什么不能直接拿原表和我们硬比 |
|---|---|---|
| TimesFM | 多数据集通用 forecasting，常看 scaled MAE/MASE | 数据集不是 A 股，任务不是横截面选股排序 |
| Chronos | 概率预测，常看 WQL/MASE | 主任务是 sample-path probabilistic forecasting，不是金融 RankIC |
| Kronos | 金融 K线 price/return/volatility/investment simulation | 最接近我们，但原论文是大规模多市场预训练，不等于直接迁移到 A 股 h12 |

因此，本文的 benchmark 目标不是宣称“超过完整论文 SOTA”，而是建立一个课程算力下可复现、可比较、任务一致的金融 TSFM 评价框架。

## 2. 主 benchmark：all-A 300 same-date RankIC

### 2.1 为什么用 A 股横截面排序

金融选股更关心“相对强弱”，而不是单个资产的绝对价格点预测。

如果模型在同一天给 300 只股票打分，高分股票未来收益整体高于低分股票，那么这个模型对研究型选股是有价值的。这个问题天然是横截面任务：

```text
输入：每只股票过去一段时间的 OHLCV/K线序列
输出：同一日期内每只股票的未来收益 score
评价：score 排名与未来收益排名的 Spearman 相关
```

### 2.2 为什么不用简单涨跌准确率

涨跌准确率回答的是：

```text
这只股票未来是否上涨？
```

RankIC 回答的是：

```text
模型认为更强的股票，未来是否真的相对更强？
```

对选股任务来说，后者更重要。即使市场整体下跌，模型只要能把跌得少或反弹更强的资产排到前面，也仍然有研究价值。

### 2.3 为什么必须 same-date / same-universe

如果不同模型用不同日期、不同股票池、不同可交易样本，它们的 RankIC 不能公平比较。本文固定：

| 项目 | 设计 |
|---|---|
| 股票池 | all-A 300 |
| 日期 | common test dates |
| 每日资产数 | 约 299 只 |
| 指标 | daily cross-sectional RankIC |
| 对照 | Ridge、DLinear、Patch Transformer、PatchTST、token adapter |

这个 benchmark 重要在于，它把所有模型放到同一个测试条件下，避免“模型 A 在容易日期上测试、模型 B 在困难日期上测试”的错位。

## 3. 为什么使用 h5 / h20 / h30

金融日线任务中，h1 噪声非常大；单日涨跌经常由消息、盘口、市场情绪驱动，且未来收益标签短到几乎接近噪声。

h5 / h20 / h30 分别对应三类更稳定的问题：

| horizon | 含义 | 为什么重要 |
|---:|---|---|
| h5 | 约一周 | 短线动量/反转/事件后延续 |
| h20 | 约一个月 | 行业主题轮动、ETF 相对强弱、月度调仓 |
| h30 | 约一个半月 | 中线趋势与风格暴露 |

本文发现 h5 与 h20/h30 的最优模型容量不同：h5 更偏小模型/tiny，h20/h30 更偏 dm32 或 fine-tuned selector。这正好说明多 horizon benchmark 是必要的；如果只看一个周期，会错过模型结构差异。

## 4. 为什么额外做 Kronos h12 same-window

Kronos 是本文最接近的相关工作，因为它也关注金融 K线、RankIC、volatility 和 investment simulation。

但是，直接比较本文 h5/h20/h30 与 Kronos 原论文表格并不严谨。为了做更公平的对照，本文增加 h12 same-window direct transfer benchmark：

| 项目 | 设计 |
|---|---|
| 模型 | Kronos-small / Kronos-base |
| 任务 | all-A 300 h12 future return |
| 输入 | OHLCV/K线 context |
| 评价 | same-window RankIC / long-short / MAE |
| 对照 | Ridge、DLinear、PatchTST、reversal rules |

这个 benchmark 的意义是：

1. 检查公开 Kronos 模型直接迁移到 A 股是否自动胜出；
2. 避免拿不同市场、不同 horizon、不同测试日期强行比较；
3. 为“需要 A 股 task/domain adaptation”提供证据。

当前严格口径是：

```text
本文在 A 股 h12 扩窗 benchmark 上超过公开 Kronos-base direct transfer，
部分本地模型超过 Kronos-small direct transfer；
但不能说超过 Kronos-large 或完整 Kronos 论文 SOTA。
```

## 5. 为什么还要 WQL / OHLC / Volatility / Investment Simulation

只看 RankIC 仍然不够。Kronos 和 Chronos 都提醒我们：时间序列模型不能只用一个指标评价。

| 补充 benchmark | 对齐来源 | 回答的问题 |
|---|---|---|
| WQL / coverage | Chronos | 模型是否能表达不确定性，而不是只给点分数？ |
| OHLC price-series | Kronos | 模型是否只会预测 close return，还是能迁移到 OHLC 四通道价格结构？ |
| realized volatility | Kronos | 模型是否能预测风险/波动，而不只是收益排序？ |
| Qlib-style investment simulation | Kronos / Qlib | RankIC 是否能转成成本后组合表现？ |

这些补充 benchmark 的作用不是替代主 RankIC，而是防止论文只讲一个好看的数字。

## 6. 这个 benchmark 能证明什么

本文 benchmark 可以证明：

1. 在同一 A 股测试集上，PatchTST rank ensemble 是当前最强连续输入 TSFM 主线；
2. return-aware tokenizer 比纯 next-token LM 更适合收益排序；
3. Kronos direct transfer 在 A 股 h12 上有正信号，但不是无条件最优；
4. RankIC 结果可以通过 Qlib-style simulation 进一步检查经济含义；
5. 多 horizon、多 seed、frozen tail、成本、负结果审计是必要的。

## 7. 这个 benchmark 不能证明什么

本文 benchmark 不能证明：

1. 超过 TimesFM / Chronos / Kronos 完整论文 SOTA；
2. 模型可以直接实盘赚钱；
3. 某只股票明天一定上涨；
4. A 股上的结论能无条件迁移到美股、期货、加密货币或多市场高频数据；
5. last20 近期失效已经被完全解决。

## 8. 论文中推荐表述

推荐写法：

```text
我们没有直接比较不同论文原始数据集上的 SOTA 数字，而是建立了一个统一的 A 股金融 TSFM benchmark。
该 benchmark 以 all-A 300 same-date RankIC 为主任务，补充 Kronos h12 direct transfer、
Chronos-style WQL、Kronos-style OHLC/volatility 和 Qlib-style investment simulation。
这种分层设计使模型比较同时满足任务一致性、金融相关性和失败边界可解释性。
```

