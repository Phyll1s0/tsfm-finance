# 有限算力下的金融 TSFM 全 A 横截面排序系统

## 1. 摘要

本项目研究的问题不是直接预测某只股票明天价格，而是在 A 股横截面中学习未来收益率的相对排序。这个目标更贴近量化研究里的选股任务：同一天给很多股票打分，然后观察高分股票的未来收益是否整体优于低分股票。

我们从 TimesFM、Chronos、Kronos 等时间序列基础模型的思想出发，但没有在有限算力下强行复现大规模预训练，而是构建了一个更适合课程项目的金融 TSFM-lite 系统：

```text
全 A 数据扩容 -> K线特征构造 -> 横截面收益排序 -> 非线性 K线 regime 建模
-> frozen-tail 稳健性审计 -> 板块中性化审计 -> 成本/可交易性过滤 -> 教师演示 demo
```

核心结果是：在 3000 只 A 股池上，非线性 HGB ranker 相比 Ridge baseline 在 h5/h20/h30 都有提升，其中 h20 最稳定；在 frozen-tail 和 board-neutral 审计后，提升仍然保留。最终系统还加入了 ST、低流动性、低价、滞后日期过滤，避免把模型高分误解释成现实可交易建议。

## 2. 研究背景

TimesFM 和 Chronos 的共同特点是把时间序列预测看成通用建模任务，希望模型从大量时间序列中学习可迁移模式。Kronos 的金融方向更进一步，把 K线、成交量和价格行为作为金融时序里的重要信息来源。

但这些论文级模型通常需要大规模数据、长时间训练和较大 GPU 资源。本项目的现实约束是计算资源有限，因此我们采用折中路线：

| 来源思想 | 论文/模型中的做法 | 本项目的改造 |
|---|---|---|
| TimesFM / Chronos | 通用时间序列预测，关注未来值误差 | 改成金融横截面排序，关注 RankIC 和组合口径 |
| Kronos | 学习金融 K线价格行为 | 构造 K线 regime 特征和非线性 ranker |
| 大规模预训练 | 使用大数据提升泛化 | 用全 A 数据扩容验证 scale effect |
| 多周期预测 | 不同 horizon 有不同结构 | 同时评估 h5/h20/h30，并做 horizon-specific selector |
| 模型部署 | 论文多关注 benchmark | 本项目加入成本、换手、板块中性和可交易性审计 |

## 3. 任务定义

对股票 \(i\) 在日期 \(t\)，未来 \(h\) 日收益率定义为：

```text
y_{i,t}^{(h)} = log(close_{i,t+h}) - log(close_{i,t})
```

为了避免不同市场阶段的整体涨跌影响训练，训练标签使用同一日期内的横截面标准化：

```text
z_{i,t}^{(h)} = (y_{i,t}^{(h)} - mean_t(y^{(h)})) / std_t(y^{(h)})
```

模型学习的是：

```text
score_{i,t}^{(h)} = f_h(KlineFeatures_{i,t})
```

然后在每个日期内按 `score` 给股票排序。注意，这里的 `score` 不是明天价格，也不是买卖指令，而是未来收益相对强弱的研究排序信号。

## 4. 数据集与特征

P30 阶段使用 baostock 在 SSH 远端下载全 A 股前复权日线数据。最终 active A 股 universe 为 5207 只，成功合并 5108 只，得到 9,898,274 行 OHLCV 数据。大数据保留在远端，不同步回本机。

输入字段为：

```text
symbol, date, open, high, low, close, volume
```

主要特征包括：

| 特征组 | 例子 | 作用 |
|---|---|---|
| 基础收益 | log_return, excess_return | 描述价格变化 |
| K线形态 | candle_body, candle_range, upper_shadow, lower_shadow | 描述单日价格行为 |
| 波动 regime | realized_vol, kline_atr_z_60, volatility_regime | 描述风险状态 |
| 成交量 regime | volume_z_20, volume_shock_regime | 描述资金活跃度 |
| 趋势与反转 | return_mean_5/10/20, trend_strength | 描述短中期动量 |
| 交互项 | price_volume_interaction, trend_volume_alignment | 描述价量关系 |
| 市场上下文 | market_return, regional_return, theme_return | 区分个股与市场共同波动 |

## 5. Benchmark 与评价指标

### 5.1 RankIC

RankIC 是金融排序任务的核心指标。对每个测试日期 \(t\)，计算预测分数和真实未来收益的 Spearman 相关：

```text
RankIC_t = SpearmanRankCorr(score_{i,t}, y_{i,t}^{(h)})
```

最终报告平均值：

```text
MeanRankIC = mean_t(RankIC_t)
```

RankIC 大于 0 表示高分股票整体未来收益更高。它不要求每只股票方向都预测对，而是衡量横截面排序能力。

### 5.2 组合口径

每个日期选 Top-K 和 Bottom-K：

```text
top_minus_bottom = mean(return_top) - mean(return_bottom)
long_only_return = mean(return_top)
```

加入交易成本后：

```text
net_long_only = long_only_return - cost * turnover
```

### 5.3 Board-neutral RankIC

为了确认模型不是只押中了创业板、科创板等板块 beta，我们做板块中性化：

```text
score_neutral = score - mean(score | date, board)
target_neutral = target - mean(target | date, board)
```

再计算：

```text
BoardNeutralRankIC = SpearmanRankCorr(score_neutral, target_neutral)
```

如果中性化后仍然有效，说明模型不仅依赖板块暴露，也学到了板块内部排序信号。

## 6. 方法设计

### 6.1 P30 全 A 规模效应

先用 Ridge ranker 做 baseline，逐步扩大股票池：

| scale | h5 RankIC | h20 RankIC | h30 RankIC |
|---:|---:|---:|---:|
| 50 | 0.067691 | 0.068398 | 0.057886 |
| 100 | 0.071898 | 0.067057 | 0.057399 |
| 300 | 0.084421 | 0.086298 | 0.073827 |
| 1000 | 0.089603 | 0.102377 | 0.097611 |
| 3000 | 0.083793 | 0.097279 | 0.092842 |

结论：规模扩大后排序信号明显更稳，尤其 1000/3000 档优于小股票池。这说明金融模型确实受益于更大的横截面数据。

### 6.2 P31/P31b 非线性 K线 regime

在 Ridge baseline 之后加入 HistGradientBoostingRegressor，检验非线性 K线结构是否有效。

1000 股票池：

| horizon | Ridge RankIC | HGB direct RankIC | 结论 |
|---:|---:|---:|---|
| 5 | 0.086720 | 0.101840 | 短线提升 |
| 20 | 0.102838 | 0.136399 | 最强提升 |
| 30 | 0.098613 | 0.122667 | 中线提升 |

3000 股票池：

| horizon | Ridge RankIC | HGB direct RankIC | 结论 |
|---:|---:|---:|---|
| 5 | 0.081353 | 0.087006 | 小幅提升 |
| 20 | 0.104306 | 0.129826 | 明显提升 |
| 30 | 0.097451 | 0.116184 | 明显提升 |

结论：HGB direct 在 1000/3000 两个大池上都超过 Ridge，说明非线性 K线 regime 是本项目最重要的模型创新点。

### 6.3 P32 Frozen-tail 审计

为了避免只在完整测试期平均数上过度乐观，我们取测试尾段做 frozen-tail 审计。

| horizon | Ridge frozen RankIC | HGB frozen RankIC |
|---:|---:|---:|
| 5 | 0.069210 | 0.071377 |
| 20 | 0.067051 | 0.091826 |
| 30 | 0.061728 | 0.083584 |

结论：h20/h30 在测试尾段仍保留明显优势，说明提升不是单纯来自早期窗口偶然性。

### 6.4 P33 板块中性与 Board MoE

P33 回答的问题是：模型是不是只学会了押创业板/科创板等高波动板块？

Global HGB board-neutral 结果：

| horizon | Ridge board-neutral | HGB board-neutral |
|---:|---:|---:|
| 5 | 0.082919 | 0.085502 |
| 20 | 0.104394 | 0.119052 |
| 30 | 0.100133 | 0.107759 |

说明 HGB 的提升不是单纯板块 beta。

进一步训练 Board MoE 专家后发现：Board MoE 的 RankIC 不如 Global HGB，但 h20/h30 成本后净收益更稳。因此最终采用 cost-aware selector：

| horizon | selected model | board-neutral RankIC | net long-only | turnover |
|---:|---|---:|---:|---:|
| 5 | global_hgb | 0.085502 | 0.007883 | 0.920 |
| 20 | board_moe_hgb | 0.107314 | 0.026935 | 0.636 |
| 30 | board_moe_hgb | 0.106011 | 0.039526 | 0.604 |

## 7. 最新研究排序与可交易性过滤

P34 把 P33.3 selector 用于最新全 A 3000 池 scoring。训练设置为：

| horizon | selected model | train rows | train symbols | latest symbols |
|---:|---|---:|---:|---:|
| 5 | global_hgb | 360000 | 3000 | 2991 |
| 20 | board_moe_hgb | 360000 | 3000 | 2991 |
| 30 | board_moe_hgb | 360000 | 3000 | 2991 |

最终融合分数：

```text
P34Score = 0.15 * percentile_h5 + 0.55 * percentile_h20 + 0.30 * percentile_h30
```

P35 在 P34 上加入可交易性过滤：

| 规则 | 阈值 |
|---|---:|
| latest date | 2026-06-03 |
| 排除 ST / 退市风险 | true |
| min close | 3.0 |
| min amount proxy | 30,000,000 |
| board-balanced cap | 每个 board 最多 6 只 |

过滤结果：

| item | count |
|---|---:|
| P34 input rows | 2991 |
| tradable rows | 2627 |
| rejected rows | 364 |
| rejected among P34 Top 30 | 3 |

P35 过滤后 Top 10 研究候选：

| rank | symbol | name | board | close | amount proxy |
|---:|---|---|---|---:|---:|
| 1 | 300427.SZ | 红相股份 | sz_chinext | 7.60 | 982,199,832 |
| 2 | 300051.SZ | 琏升科技 | sz_chinext | 11.02 | 215,184,598 |
| 3 | 300290.SZ | 荣科科技 | sz_chinext | 10.26 | 252,193,816 |
| 4 | 300254.SZ | 仟源医药 | sz_chinext | 10.35 | 100,253,412 |
| 5 | 301326.SZ | 捷邦科技 | sz_chinext | 138.82 | 225,359,139 |
| 6 | 300065.SZ | 海兰信 | sz_chinext | 20.19 | 752,218,507 |
| 7 | 688552.SS | 航天南湖 | sse_star | 29.69 | 171,069,327 |
| 8 | 688084.SS | 晶品特装 | sse_star | 51.37 | 49,928,815 |
| 9 | 002756.SZ | 永兴材料 | sz_sme | 61.05 | 664,160,020 |
| 10 | 300846.SZ | 首都在线 | sz_chinext | 23.28 | 705,273,932 |

注意：这些是研究候选，不是投资建议。P35 的意义不是推荐买入，而是展示模型如何从预测分数进入更严谨的金融研究流程。

## 8. 创新点总结

本项目的主要创新点可以概括为五点：

1. 金融 TSFM 任务重定义：从“预测未来价格”改成“横截面未来收益排序”，更符合选股问题。
2. 全 A 规模效应验证：不是只在个人观察池上调参，而是用 5108 只股票、近千万行数据验证规模扩展。
3. 非线性 K线 regime ranker：使用 HGB 学习价格形态、波动、成交量之间的非线性关系。
4. 多层审计体系：frozen-tail、board-neutral、within-board、cost-aware selector 共同防止过拟合和板块暴露误判。
5. 可交易性部署过滤：加入 ST、低流动性、低价、滞后日期过滤，明确区分模型排序和现实研究候选。

## 9. Demo

项目新增教师展示页：

```text
demo/p36_all_a_research_demo.html
```

展示内容包括：

| 页面 | 作用 |
|---|---|
| 总览 | 展示全 A 数据规模、最强 RankIC、可评分标的和过滤通过率 |
| 标准 Benchmark | 展示 P30-P33 的核心指标 |
| 最新候选 | 展示 filtered top 和 board-balanced top |
| 过滤审计 | 展示模型高分但不可交易的风险样本 |
| 创新主线 | 展示与 TimesFM/Chronos/Kronos 的异同 |

## 10. 局限与未来工作

本项目仍有明显局限：

1. 没有训练真正的大规模 tokenizer 或 T5/Chronos-style token model，当前是 TSFM-lite 方法。
2. baostock 下载存在 99 只股票失败，虽然对 3000 池实验影响有限，但全量覆盖仍不完美。
3. 当前行业划分主要用交易板块代理，细粒度行业、主题和基本面信息还不足。
4. P35 最新候选需要未来 h5/h20/h30 标签出现后才能做真实后验验证。
5. 交易成本模型仍然简化，没有考虑涨跌停、滑点、盘口深度和实际下单限制。

后续最重要的方向是：

```text
1. 做 P35 候选 ledger，未来回填真实收益；
2. 引入更细粒度行业/主题 MoE；
3. 尝试轻量 return-token classification，探索 Chronos/Kronos tokenizer 思想；
4. 在更强 GPU 上训练多任务 horizon adapter；
5. 将 demo 升级为可交互的回测与解释系统。
```

## 11. 结论

本项目最终形成了一套在有限算力下可解释、可复现、可展示的金融 TSFM-lite 系统。它没有宣称达到论文级 SOTA，而是科学地证明：

```text
更大的金融横截面数据 + K线非线性 regime + 稳健性审计 + 可交易性过滤
```

可以在基础模型和简单 baseline 之上取得更强、更严谨的金融排序效果。相比直接预测价格，本项目的核心价值在于把时间序列建模、横截面排序和真实金融部署约束连成了一条完整实验链路。
