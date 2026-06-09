# Kronos 论文逐节精读与代码复现路线

说明：这份文档面向你的机器学习大作业，不是论文全文逐字翻译。它的目标是把 Kronos 论文拆成“读得懂、能复现、能写进报告”的材料。

更新时间：2026-04-28

## 0. 你为什么要重点看 Kronos

Kronos 的题目是：

**Kronos: A Foundation Model for the Language of Financial Markets**

它和 Chronos / TimesFM 的最大区别是：

```text
Chronos / TimesFM: 通用时间序列基础模型
Kronos: 金融 K-line / candlestick 专用基础模型
```

Kronos 的输入不是单纯 close price，而是金融 K-line：

```text
open, high, low, close, volume, amount
```

论文把这些 K-line 看成金融市场的“语言”，核心流程是：

```text
OHLCVA 连续数值
-> 金融 tokenizer
-> coarse token + fine token
-> decoder-only Transformer
-> 未来 token
-> 解码成未来 K-line
```

对你的项目来说，Kronos 最适合作为：

```text
金融专用 foundation model 主模型
```

Chronos / TimesFM 更适合作为：

```text
通用 TSFM baseline
```

你的核心研究问题可以写成：

```text
金融专用 tokenizer 和金融域预训练是否能让 foundation model 在股票和加密货币预测上优于通用 TSFM？
```

## 1. 论文结构地图

建议按下面顺序读：

| 论文部分 | 你要重点看什么 | 对你项目的用途 |
|---|---|---|
| Abstract | Kronos 的目标、数据规模、主要结果 | 写摘要和引言 |
| Introduction | 为什么金融 K-line 需要专用模型 | 写 motivation |
| Preliminary | K-line 预测如何形式化 | 写 problem formulation |
| Methodology | tokenizer + hierarchical AR modeling | 写 method |
| Model Pre-training | 预训练数据、模型规模、推理方式 | 写 experimental setup |
| Experiments | 任务、baseline、指标、结果 | 设计你的 benchmark |
| Appendix B | 数据清洗 | 写数据处理 |
| Appendix C | 实现细节、推理参数 | 跑代码时参考 |
| Appendix D | 任务和指标定义 | 复现实验时参考 |

如果时间有限，优先读：

```text
Abstract
Introduction
Methodology
Appendix C
Appendix D
```

## 2. Abstract 精读

### 2.1 论文摘要在说什么

摘要的逻辑可以拆成四句话：

1. 通用 TSFM 已经发展起来，但在金融 K-line 上应用有限。
2. 金融 K-line 有独特结构，现有通用 TSFM 往往效果不够好。
3. Kronos 提出金融专用 tokenizer 和自回归预训练框架。
4. 在价格预测、波动率预测、合成 K-line 生成等任务上，Kronos 报告了强结果。

### 2.2 摘要中的关键数字

论文报告：

```text
预训练数据: 超过 12B 条 K-line
覆盖范围: 45 个全球交易所
价格预测: RankIC 相比领先 TSFM 提升 93%
价格预测: RankIC 相比最佳非预训练 baseline 提升 87%
波动率预测: MAE 降低 9%
合成 K-line: fidelity 提升 22%
```

这些数字可以写进 related work，但不要照搬成你自己的结论。你的报告里应该写：

```text
Kronos 论文报告其在金融 K-line 任务上明显优于通用 TSFM 和非预训练模型，因此本文选择 Kronos 作为金融专用基础模型代表。
```

### 2.3 摘要对你项目的启发

你的项目不要只做：

```text
预测明天股价 MAE
```

至少应该包含：

```text
close / log close 预测
return direction
RankIC
realized volatility，可选
```

因为 Kronos 论文强调的是金融任务体系，不是单一的价格 RMSE。

## 3. Introduction 精读

### 3.1 论文的动机

Introduction 的主线是：

```text
Foundation model 范式已经在 NLP 和 CV 成功；
TSFM 把这个范式带到时间序列；
但金融市场是一个特殊、高噪声、非平稳的场景；
通用 TSFM 的预训练语料中金融数据占比很小；
因此需要金融 K-line 专用 foundation model。
```

金融 K-line 被认为信息密度高，因为它不仅包含收盘价，还包含：

```text
open/high/low/close: 价格路径的压缩描述
volume: 交易活跃程度
amount: 成交额或 turnover
```

这些特征共同反映：

```text
价格趋势
波动区间
流动性
市场情绪
交易强度
```

### 3.2 通用 TSFM 在金融上的问题

论文指出通用 TSFM 在金融上有两个主要问题：

1. **归纳偏置不匹配**

   通用 TSFM 可能学到的是电力、交通、网页流量、销售额等序列的模式，但金融 K-line 有低信噪比、非平稳、厚尾和高阶变量关系。

2. **金融任务覆盖不足**

   通用 TSFM 通常强调 forecasting，但金融中还关心：

   ```text
   volatility
   cross-sectional ranking
   synthetic data generation
   investment simulation
   ```

### 3.3 你报告里可以怎么写

可以写成：

```text
Although general-purpose TSFMs have demonstrated zero-shot forecasting ability across many domains, financial K-line data differs substantially from standard univariate benchmark series. OHLCV observations encode price movement, intraperiod range, and trading activity, while financial returns are noisy and non-stationary. This motivates the comparison between general TSFMs and financial-domain models such as Kronos.
```

中文：

```text
尽管通用 TSFM 在多个领域展示了 zero-shot 预测能力，但金融 K-line 数据与普通单变量 benchmark 有明显差异。OHLCV 同时编码价格路径、周期内波动范围和交易活跃度，而金融收益率又具有低信噪比和非平稳性。因此，本文比较通用 TSFM 与 Kronos 这类金融专用模型。
```

## 4. Preliminary 精读：问题形式化

### 4.1 K-line 观测

论文把每个时间步的 K-line 表示为一个多维向量：

```text
x_t = [open_t, high_t, low_t, close_t, volume_t, amount_t]
```

如果没有 amount，也可以使用：

```text
x_t = [open_t, high_t, low_t, close_t, volume_t]
```

如果 volume 也不可靠，例如部分 crypto 或 forex 数据，可以只用：

```text
x_t = [open_t, high_t, low_t, close_t]
```

Kronos 官方代码支持 `volume` 和 `amount` 缺失，并会用 0 处理。

### 4.2 预测任务

给定历史：

```text
x_1, x_2, ..., x_T
```

预测未来：

```text
x_{T+1}, ..., x_{T+H}
```

Kronos 不直接在连续空间里预测 `x_{T+1}`。它先把每个 `x_t` 离散化为 token：

```text
x_t -> z_t
```

然后预测：

```text
p(z_{T+1:T+H} | z_{1:T})
```

最后再把未来 token 解码回连续 K-line。

### 4.3 这和 Chronos 的区别

Chronos 也是离散化，但主要针对单变量数值：

```text
close_t -> token_t
```

Kronos 面向多维金融 K-line：

```text
[open, high, low, close, volume, amount] -> market token
```

这就是 Kronos 的金融专用性来源之一。

## 5. Methodology 精读一：K-line Tokenization

### 5.1 Tokenizer 要解决什么

Kronos 的第一个核心模块是 K-line tokenizer。

它要解决的问题是：

```text
如何把连续、多维、厚尾、高噪声的金融 K-line 映射成离散 token，同时保留价格和交易活动信息？
```

如果直接把 open/high/low/close/volume 各自分桶，会有几个问题：

1. 每个变量独立分桶，可能破坏 OHLCV 的联合关系。
2. volume 和 price 的尺度差别很大。
3. 极端行情容易造成分桶不稳定。
4. 单个大词表会让后续 Transformer 预测成本很高。

所以 Kronos 使用可学习 tokenizer，而不是手工分桶。

### 5.2 Tokenizer 结构

论文中的 tokenizer 是一个 Transformer-based autoencoder：

```text
K-line sequence
-> encoder
-> continuous latent vector
-> BSQ quantizer
-> discrete token
-> decoder
-> reconstructed K-line
```

它的训练目标是让离散 token 尽可能重构原始 K-line。

### 5.3 BSQ 是什么

BSQ 是 Binary Spherical Quantization。

直观理解：

```text
encoder 产生连续 latent vector；
quantizer 把 latent vector 映射到二进制 code；
二进制 code 对应离散 token。
```

为什么用二进制 code：

- 离散化后适合自回归生成。
- 二进制结构可以构造大词表。
- 在高噪声数据中可能有一定稳定性。

但一个完整二进制 code 如果太长，词表会指数增长。例如 20 bit 对应：

```text
2^20 = 1,048,576
```

直接预测这么大的词表成本很高。

### 5.4 coarse token 和 fine token

Kronos 的关键设计是把 token 拆成两个 subtoken：

```text
z_t = (z_t^coarse, z_t^fine)
```

可以理解为：

```text
coarse token: 表示主要市场状态
fine token: 表示细节和残差信息
```

如果总 code 是 20 bit，论文设计相当于拆成两个 10 bit subtoken。这样每个 subtoken 的词表大小约为：

```text
2^10 = 1024
```

模型不需要一次预测百万级词表，而是依次预测两个 1024 类的 subtoken。

### 5.5 层级重构损失

Kronos 不只是把 token 拆开，还强制它们承担不同职责。

训练 tokenizer 时有三个损失：

```text
coarse reconstruction loss
fine/full reconstruction loss
BSQ commitment / quantization loss
```

直观解释：

1. coarse subtoken 单独用于低精度重构。
2. coarse + fine 一起用于高精度重构。
3. quantization loss 让 encoder 输出和离散 code 对齐，避免训练不稳定。

所以 coarse token 学大轮廓，fine token 补细节。

### 5.6 你怎么把这个写进报告

可以写：

```text
Kronos differs from generic value tokenization by learning a financial K-line tokenizer. Each multivariate OHLCV observation is encoded into hierarchical discrete tokens. The coarse subtoken is trained to reconstruct low-frequency structure, while the fine subtoken refines residual details. This reduces the effective vocabulary size and provides a coarse-to-fine structure for autoregressive generation.
```

中文：

```text
Kronos 不采用简单数值分桶，而是学习金融 K-line tokenizer。每个多维 OHLCV 观测被编码为层级离散 token，其中 coarse subtoken 负责低精度结构重构，fine subtoken 负责补充残差信息。这既降低了自回归模型的预测词表规模，也为未来 K-line 生成提供了由粗到细的结构。
```

## 6. Methodology 精读二：Hierarchical Autoregressive Modeling

### 6.1 自回归建模

tokenizer 把 K-line 变成 token 后，Kronos 使用 decoder-only Transformer 做自回归预测。

基本目标：

```text
p(z_{t+1} | z_1, z_2, ..., z_t)
```

因为每个 token 有 coarse 和 fine 两部分，所以进一步分解为：

```text
p(z_{t+1}^coarse, z_{t+1}^fine | history)
= p(z_{t+1}^coarse | history)
  * p(z_{t+1}^fine | history, z_{t+1}^coarse)
```

直观理解：

```text
先预测未来市场大状态；
再在大状态条件下预测细节。
```

### 6.2 coarse subtoken 预测

历史 token 输入 Transformer 后得到 hidden state。

这个 hidden state 先通过一个分类头预测 coarse subtoken：

```text
history -> Transformer -> logits_coarse -> sample coarse token
```

### 6.3 fine subtoken 预测

预测 fine subtoken 时，模型会把已预测出的 coarse subtoken 也作为条件。

流程：

```text
history hidden state + predicted coarse token
-> fine prediction module
-> logits_fine
-> sample fine token
```

论文里特别提到，训练 fine subtoken 时不总是用真实 coarse token，而是使用模型自己预测出的 coarse token。这样做是为了减少 exposure bias。

exposure bias 指的是：

```text
训练时模型总看到正确历史；
推理时模型只能看到自己生成的历史；
两者分布不一致，会导致多步预测误差累积。
```

### 6.4 训练目标

训练目标是两个分类预测的负 log-likelihood：

```text
loss = CE(coarse prediction) + CE(fine prediction)
```

相比直接回归 MSE，Kronos 的训练是在离散 token 空间里做 cross-entropy。

论文的 ablation 也说明：

```text
离散 token + sequential coarse-to-fine 预测
```

比连续回归或并行预测 subtoken 更好。

### 6.5 你应该怎么理解这个设计

金融 K-line 很噪。如果直接回归连续数值，模型容易追逐噪声。

Kronos 的离散化相当于把市场状态压缩到一个有限空间：

```text
连续 noisy values -> compact market states
```

coarse-to-fine 结构进一步让模型先学稳健的主要状态，再补充细节。

这可以作为你报告中的一个核心解释：

```text
Kronos 的优势不只是金融数据更多，还来自建模空间从连续数值回归变成离散市场语言建模。
```

## 7. Methodology 精读三：输入预处理和时间嵌入

### 7.1 输入归一化

论文附录说明，输入 K-line 会先做两步处理：

```text
每个 feature 独立 z-score normalization
对极端值做 clipping
```

这很重要，因为：

```text
open/high/low/close 和 volume/amount 尺度完全不同；
不同资产价格尺度差异也很大；
z-score 让 tokenizer 看到的是相对形态，而不是绝对价格。
```

你自己写代码时，不必手动复现官方内部标准化，因为 `KronosPredictor` 会处理 normalization 和 inverse normalization。

### 7.2 时间嵌入

Kronos 使用五类时间特征：

```text
minute-of-day
hour-of-day
day-of-week
day-of-month
month-of-year
```

这些特征被映射成 embedding，并加到 token 表示中。

对日频数据：

```text
minute-of-day 和 hour-of-day 没有太多信息；
day-of-week, day-of-month, month-of-year 更重要。
```

对分钟线数据：

```text
minute-of-day 和 hour-of-day 很重要，因为开盘、午盘、收盘附近交易行为不同。
```

### 7.3 Transformer 结构

Kronos 的主模型是 decoder-only Transformer，使用：

```text
causal self-attention
RoPE positional embedding
Pre-LN
RMSNorm
```

这些是现代 Transformer 的常见稳定训练设计。

你不需要在报告中展开所有工程细节，但可以写：

```text
The predictor is a decoder-only Transformer with causal attention, temporal embeddings, RoPE, and RMSNorm.
```

## 8. Model Pre-training 精读

### 8.1 预训练数据

论文报告 Kronos 使用：

```text
超过 12B 条 K-line 记录
45 个全球交易所
7 种采样频率
多资产类别
```

这说明 Kronos 的预训练语料是金融专用语料。

相比通用 TSFM：

```text
Chronos/TimesFM: 金融数据只是预训练语料的一小部分
Kronos: 100% 金融 K-line
```

### 8.2 数据清洗

论文附录 B 的数据清洗很值得借鉴。它处理：

1. price field 缺失：

   ```text
   open/high/low/close 缺失时，不插值，而是切断序列
   ```

2. volume / amount 缺失：

   ```text
   可以填 0
   ```

3. structural break：

   ```text
   当前 open 和上一根 close 的跳变过大时切断序列
   ```

4. illiquid period：

   ```text
   连续 volume 为 0 或接近 0 时过滤
   ```

5. stagnant price：

   ```text
   close 长时间不变时过滤
   ```

### 8.3 你项目中的数据清洗简化版

如果你用美股和 crypto 日频数据，建议这样做：

```text
1. 删除 open/high/low/close 缺失的行。
2. 如果 volume 缺失，填 0。
3. 调整列名为 open, high, low, close, volume。
4. 对股票尽量使用 adjusted OHLC，或至少在报告中说明使用 Yahoo Finance 原始 OHLC。
5. 对股票拆股/分红造成的 discontinuity，要么使用 auto_adjust=True 下载，要么限制测试期在 2024-07 之后降低影响。
6. 对 crypto 保留 7 天交易日；对股票保留交易日，不强行补周末。
```

不建议你一开始完全复现论文的数据清洗算法，工作量会过大。

### 8.4 模型规模

官方仓库公开模型：

| 模型 | tokenizer | context length | 参数量 | 建议 |
|---|---|---:|---:|---|
| Kronos-mini | Kronos-Tokenizer-2k | 2048 | 4.1M | 快速试跑 |
| Kronos-small | Kronos-Tokenizer-base | 512 | 24.7M | 主力模型 |
| Kronos-base | Kronos-Tokenizer-base | 512 | 102.3M | 有 GPU 再跑 |
| Kronos-large | Kronos-Tokenizer-base | 512 | 499.2M | 未公开，不考虑 |

你的作业建议：

```text
正式结果用 Kronos-small；
可选加 Kronos-base 做模型规模 ablation。
```

## 9. Inference 精读

### 9.1 推理方式

Kronos 推理和语言模型生成类似：

```text
给定历史 token
-> 采样未来 coarse token
-> 采样未来 fine token
-> 解码为未来 OHLCV
-> 重复 H 步
```

它支持：

```text
temperature
top-p sampling
multiple samples / Monte Carlo rollouts
```

### 9.2 论文中的推理参数

论文附录给出的任务级参数：

| 任务 | Temperature | Top-p | sample count |
|---|---:|---:|---:|
| price series forecasting | 0.6 | 0.90 | 10 |
| return forecasting | 0.6 | 0.90 | 10 |
| realized volatility forecasting | 0.9 | 0.90 | 1 |
| synthetic K-line generation | 1.0 | 0.95 | 1 |
| investment simulation | 0.6 | 0.90 | 10 |

你的实验建议：

```text
价格/收益预测:
T = 0.6
top_p = 0.9
sample_count = 10

快速调试:
T = 1.0
top_p = 0.9
sample_count = 1
```

### 9.3 为什么 sample_count 有用

Kronos 是生成式模型，每次采样可能得到不同未来路径。

如果生成 10 条路径并平均：

```text
prediction = mean(path_1, ..., path_10)
```

预测会更稳定，特别是价格/收益任务。

缺点是推理时间增加约 10 倍。

## 10. Experiments 精读

### 10.1 论文评估了哪些任务

Kronos 论文设计了五类任务：

| 任务 | 目的 | 指标 |
|---|---|---|
| Price series forecasting | 预测未来 OHLC 序列 | IC, RankIC |
| Return forecasting | 预测未来收益 | IC, RankIC |
| Realized volatility forecasting | 预测未来波动率 | MAE, R2 |
| Synthetic K-line generation | 生成真实感 K-line | diversity, fidelity, usefulness |
| Investment simulation | 看预测能否转化为策略表现 | AER, IR |

你的大作业建议保留前三个：

```text
price forecast
return direction / RankIC
realized volatility，可选
```

不建议把 synthetic generation 和 investment simulation 作为主线，除非时间很充裕。

### 10.2 Baseline 设计

论文用了 25 个 baseline，分四类：

1. full-shot time series models：

   ```text
   iTransformer, PatchTST, DLinear, TimesNet, TimeMixer 等
   ```

2. zero-shot TSFM：

   ```text
   Chronos, TimesFM, Moirai, Moment, TimeMOE 等
   ```

3. econometric volatility models：

   ```text
   ARCH, GARCH
   ```

4. generative time series models：

   ```text
   DiffusionTS, TimeVAE, TimeGAN
   ```

你的作业不用复现 25 个 baseline。建议最小集合：

```text
Random Walk
ARIMA
Chronos-small
TimesFM
Kronos-small
GARCH，可选用于 volatility
```

### 10.3 测试时间切分

这是最关键的严谨性点。

论文说明 Kronos 预训练数据覆盖到：

```text
2024-06
```

因此论文测试从：

```text
2024-07
```

开始。

你的作业也应该这样做：

```text
正式 test period = 2024-07-01 到最新可用日期
```

如果你测试 2023 年数据，可能会被质疑：

```text
Kronos 预训练时可能已经见过该时间段。
```

### 10.4 论文中的资产范围

论文测试了：

```text
股票: 9 个全球交易所
crypto: Binance spot pairs
forex: 超过 1000 个外汇对
```

其中 crypto 和 forex 在实验中只使用 OHLC，不使用 volume/amount。

你的项目可以做一个缩小版：

```text
股票: AAPL, MSFT, NVDA, TSLA, AMZN, META, JPM, XOM, UNH, AMD
crypto: BTC-USD, ETH-USD
```

如果想做 RankIC，股票数量建议至少 20 只。

### 10.5 论文中的 lookback 和 horizon

论文对不同频率设置不同窗口。日频设置是：

```text
lookback = 40
horizon = 12
```

你的项目有两种选择：

方案 A：贴近论文

```text
daily lookback = 40
horizon = 12
```

优点：和 Kronos 论文设置更接近。

方案 B：贴近金融常识和 TSFM 对比

```text
daily lookback = 252
horizon = 1, 5, 20
```

优点：252 约等于一年交易日，1/5/20 对应日、周、月预测。

我建议：

```text
主实验: lookback = 252, horizon = 1/5/20
补充实验: lookback = 40, horizon = 12，用来对齐 Kronos 论文
```

### 10.6 Price forecasting 指标

论文用 IC 和 RankIC。

IC 可以理解为预测值和真实值的 Pearson correlation。

RankIC 是预测排序和真实排序的 Spearman correlation。

在多资产场景下，某一天有 N 只股票：

```text
predicted_return = [p_1, p_2, ..., p_N]
true_return = [r_1, r_2, ..., r_N]
RankIC_day = spearman(predicted_return, true_return)
```

最后对所有测试日取平均：

```text
Mean RankIC = average(RankIC_day)
```

### 10.7 Return forecasting 指标

论文根据预测 close 的最后一个值计算未来收益：

```text
pred_return = pred_close_last / hist_close_last - 1
```

实际收益：

```text
true_return = true_close_last / hist_close_last - 1
```

你的项目可以用 log return：

```text
pred_return = log(pred_close_last / hist_close_last)
true_return = log(true_close_last / hist_close_last)
```

这在金融里更常见。

指标：

```text
MAE
RMSE
Directional Accuracy
IC
RankIC
```

### 10.8 Realized volatility 指标

未来 h 天 realized volatility 可以定义为：

```text
RV_{t,h} = sum_{i=1}^{h} (log(close_{t+i} / close_{t+i-1}))^2
```

也可以开方：

```text
sqrt(RV_{t,h})
```

关键是所有模型保持同一口径。

指标：

```text
MAE
RMSE
R2，可选
```

baseline：

```text
historical volatility
GARCH
```

## 11. 代码复现路线

### 11.1 官方仓库结构

官方仓库关键目录：

```text
Kronos/
  model/
  examples/
    prediction_example.py
    prediction_wo_vol_example.py
  finetune/
  finetune_csv/
  tests/
  requirements.txt
```

你第一阶段只需要：

```text
model/
examples/
requirements.txt
```

不要一开始碰 `finetune/`，那条线依赖 Qlib，复杂度高。

### 11.2 安装建议

官方要求 Python 3.10+。

建议新建环境：

```bash
conda create -n kronos python=3.10
conda activate kronos
git clone https://github.com/shiyu-coder/Kronos.git
cd Kronos
pip install -r requirements.txt
```

如果没有 GPU，也可以先 CPU 试跑 `Kronos-mini`，但速度会慢。

### 11.3 第一个预测脚本的核心逻辑

官方示例核心代码可以概括为：

```python
from model import Kronos, KronosTokenizer, KronosPredictor

tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
predictor = KronosPredictor(model, tokenizer, max_context=512)

pred_df = predictor.predict(
    df=x_df,
    x_timestamp=x_timestamp,
    y_timestamp=y_timestamp,
    pred_len=pred_len,
    T=0.6,
    top_p=0.9,
    sample_count=10,
)
```

`x_df` 至少需要：

```text
open, high, low, close
```

可选：

```text
volume, amount
```

### 11.4 你自己的数据应该长什么样

建议整理成：

```text
symbol,timestamp,open,high,low,close,volume
AAPL,2024-07-01,216.15,217.51,211.92,216.75,60402900
...
```

跑单资产预测时：

```python
df_asset = df[df["symbol"] == "AAPL"].sort_values("timestamp")
x_df = df_asset.iloc[start:start+lookback][["open", "high", "low", "close", "volume"]]
x_timestamp = df_asset.iloc[start:start+lookback]["timestamp"]
y_timestamp = df_asset.iloc[start+lookback:start+lookback+pred_len]["timestamp"]
```

注意：

```text
y_timestamp 只是告诉模型未来时间点；
不能把未来 OHLCV 输入模型。
```

### 11.5 对美股数据的建议

如果用 `yfinance`：

```python
import yfinance as yf

df = yf.download("AAPL", start="2018-01-01", end="2026-04-01", auto_adjust=True)
```

然后改列名：

```text
Open -> open
High -> high
Low -> low
Close -> close
Volume -> volume
```

注意：

```text
auto_adjust=True 会调整 OHLC，降低拆股和分红造成的跳变。
```

如果课程要求完全可复现，建议下载后保存到 `data/raw/`，不要每次运行都重新拉。

### 11.6 对 crypto 数据的建议

BTC/ETH 可以用：

```text
BTC-USD
ETH-USD
```

或者 Binance 数据。

crypto 是 7 天交易，股票是 5 天交易。不要把两者强行对齐日期。

做 RankIC 时最好分开：

```text
stock RankIC
crypto 单独看 MAE/RMSE/DA
```

因为 crypto 资产数量少，RankIC 没意义。

### 11.7 批量预测

Kronos 提供 `predict_batch`。

要求：

```text
所有序列 lookback 一样
所有序列 pred_len 一样
每个 DataFrame 至少有 open/high/low/close
```

这适合你做 rolling evaluation：

```text
同一天对 20 只股票同时预测未来 5 天
```

如果 batch 配置麻烦，先写单资产循环即可。性能慢一点，但更容易 debug。

## 12. 你的项目复现实验设计

### 12.1 最小可行版本

数据：

```text
AAPL, MSFT, NVDA, TSLA, AMZN, META
BTC-USD, ETH-USD
2024-07-01 到 2026-04-01
daily OHLCV
```

模型：

```text
Random Walk
Chronos-small
TimesFM
Kronos-small
```

任务：

```text
future close prediction
future return direction
```

指标：

```text
MAE
RMSE
Directional Accuracy
```

### 12.2 推荐正式版本

数据：

```text
20 只美股
BTC-USD, ETH-USD
2024-07-01 到 2026-04-01
daily OHLCV
```

模型：

```text
Random Walk
ARIMA
Chronos-small
TimesFM
Kronos-small
Kronos-base，可选
```

任务：

```text
1-day, 5-day, 20-day return
close/log close forecast
realized volatility，可选
```

指标：

```text
MAE
RMSE
MASE
Directional Accuracy
IC
RankIC
```

### 12.3 Rolling evaluation 设计

推荐参数：

```text
lookback = 252
horizon = 1, 5, 20
step = 5
test_start = 2024-07-01
test_end = latest available
```

每次 rolling：

```text
1. 取过去 lookback 天作为输入。
2. 预测未来 horizon 天。
3. 取预测 close 的最后一天计算 pred_return。
4. 取真实 close 的最后一天计算 true_return。
5. 保存每个 asset, date, horizon 的结果。
```

### 12.4 Random Walk baseline

价格预测：

```text
pred_close_{t+h} = close_t
```

收益率预测：

```text
pred_return = 0
```

Directional Accuracy 中，zero return 方向不好定义。可以设：

```text
pred_direction = 0
```

或者不对 zero-return baseline 计算 DA，只算 MAE/RMSE。

### 12.5 ARIMA baseline

建议对 `log_close` 建模。

最简化：

```text
ARIMA(1,1,0)
ARIMA(0,1,1)
auto_arima，可选
```

课程项目里不需要把 ARIMA 调到极致。它的作用是提供传统统计参照。

### 12.6 Chronos / TimesFM 的公平输入

Chronos / TimesFM 通常用单变量：

```text
log_close
```

Kronos 用多变量：

```text
open, high, low, close, volume
```

这不是完全公平，但任务是公平的：

```text
所有模型预测同一个 future close / future return；
所有模型使用同样 rolling windows；
所有模型不能看未来。
```

报告里要明确：

```text
Kronos 的优势若存在，可能来自金融域预训练和 OHLCV 表征，这正是本文要检验的差异。
```

## 13. 代码落地建议

建议项目结构：

```text
project/
  data/
    raw/
    processed/
  src/
    data/
      download_yfinance.py
      preprocess_ohlcv.py
    models/
      random_walk.py
      chronos_runner.py
      timesfm_runner.py
      kronos_runner.py
    evaluation/
      rolling.py
      metrics.py
      rankic.py
  scripts/
    run_kronos_smoke_test.py
    run_rolling_eval.py
  results/
    forecasts/
    metrics/
    figures/
  report/
```

### 13.1 第一个 smoke test

目标：

```text
只用 AAPL，lookback=252，horizon=5，跑出 pred_df。
```

验收：

```text
pred_df 有 open/high/low/close/volume 列；
预测日期和 y_timestamp 对齐；
画出真实 close 与预测 close。
```

### 13.2 第二个 rolling test

目标：

```text
AAPL + NVDA + BTC-USD
horizon = 5
step = 20
```

验收：

```text
能输出 forecasts.csv
能计算 MAE/RMSE/DA
```

### 13.3 第三个正式实验

目标：

```text
20 只股票
horizon = 1, 5, 20
models = RandomWalk, Chronos, TimesFM, Kronos
```

验收：

```text
metrics_by_model.csv
metrics_by_asset.csv
rankic_by_date.csv
至少 3 张预测图
```

## 14. Kronos fine-tuning 怎么看

官方仓库提供 fine-tuning pipeline，主要面向 A 股和 Qlib。

流程包括：

```text
1. 修改 finetune/config.py
2. 用 Qlib 处理数据
3. fine-tune tokenizer
4. fine-tune predictor
5. qlib_test.py 做简单 top-K 回测
```

官方命令包括：

```bash
python finetune/qlib_data_preprocess.py
torchrun --standalone --nproc_per_node=NUM_GPUS finetune/train_tokenizer.py
torchrun --standalone --nproc_per_node=NUM_GPUS finetune/train_predictor.py
python finetune/qlib_test.py --device cuda:0
```

但对你的大作业，我建议：

```text
第一版不要 fine-tune Kronos。
```

原因：

```text
1. Qlib 数据准备复杂。
2. fine-tune tokenizer 和 predictor 都需要 GPU。
3. 你的核心问题 zero-shot 对比已经足够完整。
4. 如果直接 fine-tune，反而更难解释是否是预训练模型本身有效。
```

可以把 fine-tuning 放进未来工作：

```text
Future work can adapt Kronos to U.S. equities or cryptocurrency through parameter-efficient fine-tuning, but this project focuses on zero-shot comparison under strict temporal separation.
```

## 15. 报告写法模板

### 15.1 Problem Formulation

```text
For each asset, we represent the K-line observation at time t as x_t = [open_t, high_t, low_t, close_t, volume_t]. Given a historical window x_{t-L+1:t}, the task is to predict the next H observations. For model comparison, we evaluate both close-price forecasting and return-based metrics derived from the predicted close sequence.
```

中文：

```text
对于每个资产，本文将时间 t 的 K-line 观测表示为 x_t = [open_t, high_t, low_t, close_t, volume_t]。给定长度为 L 的历史窗口 x_{t-L+1:t}，模型需要预测未来 H 个时间步。为了比较不同模型，本文同时评估 close price 预测误差和由预测 close 序列计算出的收益率指标。
```

### 15.2 Method Description

```text
Kronos first maps each multivariate K-line observation into hierarchical discrete tokens using a learned financial tokenizer. The resulting token consists of a coarse subtoken and a fine subtoken. A decoder-only Transformer is then trained autoregressively to predict the next coarse subtoken and the corresponding fine subtoken conditioned on historical tokens. During inference, future tokens are sampled with temperature and top-p sampling and decoded back to continuous OHLCV values.
```

中文：

```text
Kronos 首先通过学习得到的金融 tokenizer 将每个多维 K-line 观测映射为层级离散 token。每个 token 包含 coarse subtoken 和 fine subtoken。随后，decoder-only Transformer 在历史 token 条件下自回归预测未来的 coarse subtoken 和 fine subtoken。推理阶段，模型通过 temperature 和 top-p sampling 生成未来 token，并将其解码回连续 OHLCV 数值。
```

### 15.3 Experimental Setup

```text
To avoid potential overlap with Kronos pre-training data, we follow the paper's temporal separation principle and evaluate models only on samples after July 2024. All models are tested under the same rolling-origin protocol. For each window, models observe only historical data and predict the next H trading days. We report MAE, RMSE, Directional Accuracy, IC, and RankIC.
```

中文：

```text
为避免与 Kronos 预训练数据发生潜在重叠，本文参考原论文的时间隔离原则，仅在 2024 年 7 月之后的样本上进行正式评估。所有模型均采用相同的 rolling-origin evaluation。每个预测窗口中，模型只能观察历史数据，并预测未来 H 个交易日。本文报告 MAE、RMSE、Directional Accuracy、IC 和 RankIC。
```

## 16. 你下一步该做什么

建议按下面顺序推进：

1. 下载或 clone Kronos 仓库，先不改代码。
2. 跑官方 `examples/prediction_example.py`。
3. 用 AAPL 的 OHLCV 替换官方 CSV，跑 smoke test。
4. 封装 `kronos_predict_one_window()`。
5. 写 rolling evaluation。
6. 加 Random Walk baseline。
7. 加 Chronos / TimesFM baseline。
8. 扩展到 20 只股票，计算 RankIC。
9. 写结果分析。

最重要的验收点：

```text
你必须先跑出一张 Kronos 对 AAPL 或 BTC 的预测图；
然后再做完整 benchmark。
```

## 17. 参考链接

- Kronos paper: https://arxiv.org/abs/2508.02739
- Kronos HTML paper: https://arxiv.org/html/2508.02739
- Kronos GitHub: https://github.com/shiyu-coder/Kronos
- Kronos-small: https://huggingface.co/NeoQuasar/Kronos-small
- Kronos-base: https://huggingface.co/NeoQuasar/Kronos-base
- Kronos tokenizer base: https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base
- Prediction example: https://github.com/shiyu-coder/Kronos/blob/master/examples/prediction_example.py
- Prediction without volume example: https://github.com/shiyu-coder/Kronos/blob/master/examples/prediction_wo_vol_example.py
