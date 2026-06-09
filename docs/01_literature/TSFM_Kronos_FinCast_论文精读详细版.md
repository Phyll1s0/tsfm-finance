# TSFM / Kronos / FinCast 论文精读详细版

说明：这份文档是面向大作业的中文精读、意译和方法拆解，不是论文全文逐字翻译。重点是把论文中对你做实验、写 related work、写方法部分有用的细节整理出来。

更新时间：2026-04-28

## 0. 这几篇论文在你项目里的分工

如果你的最终题目是：

**通用与金融专用时间序列基础模型在股票和加密货币预测中的比较研究**

那么论文可以这样分工：

| 论文 | 在你项目中的角色 | 你需要读到什么程度 |
|---|---|---|
| Chronos | 通用 TSFM baseline 1 | 方法、tokenization、zero-shot 实验 |
| TimesFM | 通用 TSFM baseline 2 | patch decoder-only 架构、zero-shot 设置 |
| Kronos | 金融专用主模型 | 金融 tokenizer、K-line 建模、实验任务 |
| FinCast | 金融专用 related work / 可选模型 | 为什么金融专用 FM 是趋势 |
| TSFM for Multivariate Financial Forecasting | 论证通用 TSFM 在金融上不一定稳赢 | 金融任务评估结论 |
| Realized Volatility Forecasting with TimesFM | 加分任务依据 | 为什么 volatility 比价格/收益率更稳 |

一句话主线：

```text
Chronos / TimesFM 证明“通用时间序列预训练”可行；
Kronos / FinCast 说明金融市场可能需要专门的 tokenizer、数据和训练目标；
金融评估类论文提醒我们：通用 TSFM 在金融收益率预测中效果有限，必须和强 baseline 比。
```

## 1. Chronos: Learning the Language of Time Series

原文：

- https://arxiv.org/abs/2403.07815
- https://github.com/amazon-science/chronos-forecasting

### 1.1 论文试图解决什么问题

传统时间序列预测一般是“每个数据集训练一个模型”。例如电力负荷、交通流量、股票价格、销售额通常各自训练模型。Chronos 想把大语言模型里的预训练范式迁移到时间序列：

```text
大量不同领域时间序列 -> 统一预训练模型 -> 新时间序列上 zero-shot 预测
```

它的核心假设是：

```text
虽然不同领域的数值尺度不同，但许多时间序列共享局部趋势、季节性、均值回复、突变、噪声结构等统计模式。
```

因此，如果能把数值序列变成离散 token，就可以复用语言模型架构。

### 1.2 预测问题形式

给定历史上下文：

```text
x_1, x_2, ..., x_C
```

预测未来 horizon：

```text
x_{C+1}, ..., x_{C+H}
```

Chronos 学习的是条件分布：

```text
p(x_{C+1:C+H} | x_{1:C})
```

注意：它不是只输出一个点预测，而是可以通过多次采样生成多条未来路径，从而得到均值、分位数、置信区间等概率预测结果。

### 1.3 核心方法：把数值序列变成 token

Chronos 的关键步骤是：

```text
原始数值 -> scaling -> quantization -> token ids -> Transformer -> token ids -> dequantization -> 数值预测
```

更具体：

1. **Scaling**

   不同序列尺度差别很大。例如 AAPL 股价是几百美元，BTC 是几万美元，电力负荷又是另一个量纲。Chronos 先对每条序列按自身尺度归一化。论文中采用基于绝对值均值的尺度，让模型看到的是相对变化，而不是原始量纲。

2. **Quantization**

   归一化后的连续值被映射到有限数量的 bins。Chronos 使用固定词表大小，把连续数值变成 token id。

   可以理解为：

   ```text
   -2.31 -> token 847
   0.05  -> token 2048
   1.72  -> token 3072
   ```

3. **语言模型训练**

   token 序列进入 T5 架构。训练目标和语言模型类似：给定前面的 token，预测后面的 token。损失函数是分类交叉熵，而不是普通 MSE。

4. **反变换**

   模型生成未来 token 后，把 token 反量化为归一化数值，再乘回原来的尺度，得到原始数值空间中的预测。

### 1.4 为什么用分类/token 方式，而不是直接回归

Chronos 的一个重要观点是：预测连续数值不一定非要用回归头。把数值离散化之后，可以利用语言模型已经成熟的建模方式。

优点：

- 可以直接复用 seq2seq Transformer。
- 输出天然是概率分布。
- 采样多个未来路径很方便。
- 对不同尺度序列更统一。

缺点：

- 量化会带来精度损失。
- 词表范围和 bin 设计会影响极端值预测。
- 对金融这种厚尾分布，极端行情可能被裁剪或离散化误差放大。

### 1.5 模型家族

Chronos 主要使用 T5 系列模型大小：

| 模型 | 参数量大致级别 | 适合你的项目吗 |
|---|---:|---|
| Chronos-t5-tiny | 很小 | 最适合第一步跑通 |
| Chronos-t5-small | 小 | 推荐作为正式 baseline |
| Chronos-t5-base | 中等 | 有 GPU 再考虑 |
| Chronos-t5-large | 较大 | 不建议课程项目作为主模型 |

你的实验建议：

```text
第一轮：amazon/chronos-t5-tiny
正式表格：amazon/chronos-t5-small
```

### 1.6 训练数据和训练策略

Chronos 使用大量公开时间序列数据，并加入合成数据。论文强调两类数据：

1. **真实时间序列**
   - 来自多个领域。
   - 包括金融、交通、能源、销售、气象等。

2. **合成时间序列**
   - 通过不同生成过程构造。
   - 用于增加模式多样性。

它还使用数据增强思想，例如把不同时间序列片段混合，模拟更多变化形态。

对你的启发：

```text
Chronos 可能见过某些金融形态，但它不是专门为 OHLCV/K-line 训练；
所以它可以作为通用预训练模型参照，但不应预期它天然最适合股票收益率预测。
```

### 1.7 实验评价

Chronos 的实验重点是 zero-shot forecasting。也就是说，测试数据集不再训练模型，而是直接用预训练模型预测。

它和以下类型方法比较：

- 传统统计模型。
- 专门训练的深度学习预测模型。
- 其他预训练或 foundation model。

常见指标：

- MASE：相对 naive forecast 的尺度无关误差。
- WQL：weighted quantile loss，用于概率预测。
- sMAPE / RMSE 等。

### 1.8 论文结论的中文理解

Chronos 证明了：

```text
时间序列可以被“语言化”，通用 Transformer 可以在大量时间序列上预训练，并在新序列上 zero-shot 预测。
```

但这不等于：

```text
Chronos 一定能预测股票涨跌。
```

金融收益率预测比普通 benchmark 更难，因为：

- signal-to-noise ratio 很低。
- 市场非平稳。
- 极端事件影响大。
- Random Walk / Zero Return baseline 很强。

### 1.9 你在报告中可以怎么写 Chronos

可以这样表述：

```text
Chronos represents a tokenization-based general-purpose time series foundation model. It rescales continuous observations, discretizes them into a finite vocabulary, and trains a T5-style sequence model to predict future tokens. In this project, Chronos is used as a general TSFM baseline to evaluate whether broad-domain pretraining transfers to financial close-price and return forecasting.
```

中文：

```text
Chronos 代表了一类基于离散 token 的通用时间序列基础模型。它将连续数值经过缩放和量化后输入 T5 模型，并通过生成未来 token 实现概率预测。本文将 Chronos 作为通用 TSFM baseline，用于检验跨领域预训练能否迁移到金融价格和收益率预测。
```

### 1.10 你实验中如何用 Chronos

推荐输入：

```text
log_close
```

或：

```text
log_return
```

不要一开始喂 OHLCV，因为 Chronos 更适合单变量。

推荐设置：

```text
context length = 512
horizon = 1, 5, 20
num_samples = 20 或 100
输出 = 样本均值 / 中位数 / 分位数
```

风险：

```text
Chronos 对收益率的点预测可能接近 0，这未必是 bug，而是金融收益率难预测的自然结果。
```

## 2. TimesFM: A decoder-only foundation model for time-series forecasting

原文：

- https://arxiv.org/abs/2310.10688
- https://github.com/google-research/timesfm

### 2.1 论文试图解决什么问题

TimesFM 也想做通用时间序列基础模型，但它和 Chronos 的路线不同。

Chronos 的关键是：

```text
连续值 -> 离散 token -> T5
```

TimesFM 的关键是：

```text
连续值 -> patch -> decoder-only Transformer -> 未来 patch
```

它试图训练一个模型，使其可以跨：

- 不同时间频率。
- 不同历史长度。
- 不同预测长度。
- 不同领域。

直接 zero-shot forecasting。

### 2.2 Patch 思想

如果逐点处理时间序列，一个长度 512 的序列就有 512 个 token。TimesFM 把连续点分成 patch，例如每 32 个点形成一个 patch。

例子：

```text
[x_1, ..., x_32]      -> patch 1
[x_33, ..., x_64]     -> patch 2
...
[x_481, ..., x_512]   -> patch 16
```

这样模型处理的是 patch 序列，而不是单个点序列。

优点：

- 长序列更短，计算更省。
- 每个 patch 保留局部时间模式。
- 输出也可以按 patch 预测，适合多步 forecast。

### 2.3 模型结构

TimesFM 使用 decoder-only Transformer。

直观结构：

```text
历史数值序列
-> patching
-> patch embedding
-> decoder-only Transformer
-> output patch
-> 未来数值预测
```

它不是像 Chronos 那样做 token 分类，而是更接近连续数值预测。

论文中的重要设置包括：

- input patch length。
- output patch length。
- 多层 Transformer decoder。
- causal attention，保证预测时只能看过去。
- 支持任意 context length 的 padding/masking。

### 2.4 训练数据

TimesFM 使用大规模真实与合成时间序列数据预训练。数据来自多种来源，包括：

- Google Trends。
- Wikipedia pageviews。
- 公共时间序列 benchmark。
- 合成时间序列。

这些数据覆盖不同领域和不同频率，使模型学习通用的时间序列模式。

### 2.5 训练目标

TimesFM 更接近直接预测未来数值 patch。训练时给定历史 patch，模型输出未来 patch，使用数值误差类目标。

可以理解为：

```text
给定过去一段序列，直接最小化未来预测值和真实值之间的误差。
```

这与 Chronos 的 token cross-entropy 不同。

### 2.6 实验评价

TimesFM 论文关注 zero-shot 预测能力。它在多个 benchmark 上与传统模型和深度学习模型比较。

重要观察：

- 大规模预训练可以显著提升 zero-shot 性能。
- 合成数据对泛化有帮助。
- 模型可以在不同 forecast horizon 下工作。

### 2.7 TimesFM 和 Chronos 的区别

| 维度 | Chronos | TimesFM |
|---|---|---|
| 数据表示 | 数值量化为离散 token | 数值 patch embedding |
| 架构 | T5 seq2seq | decoder-only Transformer |
| 输出 | token 分布，可采样 | 连续值预测为主 |
| 概率预测 | 通过采样自然得到 | 需要看具体实现 |
| 适合你的用途 | 轻量 zero-shot baseline | 另一个通用 TSFM baseline |

### 2.8 你实验中如何用 TimesFM

推荐和 Chronos 使用相同输入：

```text
log_close
```

以及相同 rolling evaluation：

```text
context = 512
horizon = 1, 5, 20
test = 2024-07-01 到 2025-12-31，若要避开 Kronos 预训练时间泄漏
```

注意：

```text
TimesFM 不是金融专用模型。它可能在价格趋势上看起来不错，但收益率方向未必强。
```

### 2.9 你在报告中可以怎么写 TimesFM

```text
TimesFM provides a patch-based decoder-only alternative to tokenization-based TSFMs. It maps continuous time-series patches into latent representations and predicts future patches autoregressively. We include TimesFM to separate the effect of general-purpose pretraining from the effect of financial-domain pretraining.
```

中文：

```text
TimesFM 是一种基于 patch 的 decoder-only 时间序列基础模型。与 Chronos 的离散化 token 路线不同，TimesFM 将连续时间序列片段编码为 patch 表示，并预测未来片段。本文使用 TimesFM 作为第二个通用 TSFM baseline，以区分通用预训练和金融域预训练的效果。
```

## 3. Kronos: A Foundation Model for the Language of Financial Markets

原文：

- https://arxiv.org/abs/2508.02739
- https://github.com/shiyu-coder/Kronos
- https://huggingface.co/NeoQuasar/Kronos-small

### 3.1 为什么 Kronos 对你最重要

Kronos 的研究对象就是金融市场 K-line，而不是一般时间序列。

金融 K-line 通常包含：

```text
open, high, low, close, volume, amount
```

这和普通单变量预测不同。K-line 同时包含：

- 价格水平。
- 日内或周期内波动范围。
- 收盘相对开盘的位置。
- 成交量。
- 交易额。

Kronos 的核心观点是：

```text
金融市场有自己的“语言”。如果能为 K-line 设计专门 tokenizer，并用大规模市场数据预训练，就可以获得比通用 TSFM 更好的金融预测能力。
```

### 3.2 Kronos 要解决的问题

它针对通用 TSFM 在金融上的不足：

1. 通用 TSFM 多数处理单变量或普通多变量序列，没有充分利用 OHLCV 结构。
2. 金融数据噪声大、非平稳，通用预训练语料和金融分布不完全一致。
3. 金融任务不只是点预测，还包括：
   - return prediction。
   - volatility prediction。
   - K-line generation。
   - 投资组合排序。

因此 Kronos 直接做金融域 foundation model。

### 3.3 整体框架

Kronos 分两大部分：

```text
K-line numerical data
-> financial tokenizer
-> discrete market tokens
-> decoder-only Transformer
-> future market tokens
-> decoded K-line forecast
```

其中最关键的是 tokenizer。没有 tokenizer，Transformer 很难直接处理连续、多维、厚尾的金融 K-line。

### 3.4 金融 tokenizer：为什么需要专门设计

普通量化方法可能把每个特征独立离散化，例如 close 分桶、volume 分桶。但这样会损失变量之间的联合结构。

Kronos 希望 token 同时表达：

- OHLC 之间的相对关系。
- volume/amount 与价格波动的关系。
- 市场状态的整体片段。

所以它不是简单地把每个数值单独分桶，而是学习一个 tokenizer，把一个时间步的多维 K-line 映射成离散表示。

### 3.5 Tokenizer 的直观理解

给定某个时间步：

```text
[open_t, high_t, low_t, close_t, volume_t, amount_t]
```

tokenizer 先把它编码到连续隐空间，再把隐向量离散化成 token。

可以理解为：

```text
K-line vector -> encoder -> latent vector -> binary / discrete code -> token id(s)
```

论文使用二值球面量化相关思想，并把 token 分成层级结构。

### 3.6 粗粒度 token 与细粒度 token

Kronos 的 tokenizer 有一个重要设计：层级 token。

直观上：

```text
coarse token: 表示大致市场状态
fine token: 补充更细的价格/成交量细节
```

这样做的好处：

- coarse token 负责低频、主要模式。
- fine token 负责高精度重构。
- 预测时可以先生成粗状态，再生成细节。

这类似“先画轮廓，再补细节”。

### 3.7 自回归 Transformer

K-line 被 token 化之后，Kronos 使用 decoder-only Transformer 做下一 token 预测。

训练目标可以理解为：

```text
给定过去 K-line token 序列，预测下一个 K-line token。
```

如果输入是过去 512 个时间步：

```text
token_1, token_2, ..., token_512
```

模型学习：

```text
token_513, token_514, ...
```

生成出的 token 再由 tokenizer 的 decoder 还原成未来 OHLCV。

### 3.8 时间嵌入

Kronos 还使用时间特征嵌入，因为金融市场有明显时间结构。

例如：

- 一天中的时间。
- 一周中的星期几。
- 一月中的日期。
- 一年中的月份。

对于日频股票，你至少可以提供：

```text
day of week
day of month
month
```

对于分钟线，还可以提供 minute-of-day。

### 3.9 模型规模

公开版本大致如下：

| 模型 | 参数量 | 上下文长度 | 建议用途 |
|---|---:|---:|---|
| Kronos-mini | 4.1M | 2048 | 快速测试 |
| Kronos-small | 24.7M | 512 | 你的主力模型 |
| Kronos-base | 102.3M | 512 | GPU 允许时扩展 |
| Kronos-large | 499.2M | 512 | 暂不适合作业 |

建议：

```text
先跑 Kronos-small；
如果效果和速度都可以，再试 Kronos-base。
```

### 3.10 预训练数据

Kronos 使用超过 12B 条 K-line 记录，覆盖 45 个全球交易所和多种资产/频率。

这很重要，因为它意味着：

```text
Kronos 不是“拿普通时间序列预训练模型来预测股票”，而是已经在大规模金融 K-line 上学习过市场模式。
```

### 3.11 论文实验任务

Kronos 的实验不只看 MAE/RMSE。它覆盖几类金融任务：

1. **价格预测**

   看模型预测未来价格或收益率的能力。

2. **横截面排序**

   使用 IC / RankIC 衡量预测收益和真实收益之间的相关性。

   对股票投资来说，排序常常比绝对价格误差更重要。

3. **波动率预测**

   预测未来 realized volatility。

4. **合成 K-line 生成**

   看模型生成的金融序列是否在统计性质上接近真实市场。

5. **回测**

   用预测结果构建 top-K 策略，观察收益和信息比率。

### 3.12 重要指标：IC 和 RankIC

如果你做多只股票，强烈建议加 RankIC。

定义直观解释：

```text
某一天，对所有股票预测未来收益。
把预测收益排序，再和真实未来收益排序比较。
```

如果预测排名和真实排名高度一致，RankIC 高。

为什么金融中 RankIC 重要：

- 投资组合通常选相对更好的资产，而不是要求精确预测每只股票价格。
- MAE/RMSE 对股票截面排序未必敏感。
- 即使价格点预测误差大，只要排序有用，也可能有金融意义。

你的项目里可以这样做：

```text
每天预测 AAPL/MSFT/NVDA/... 未来 5 日收益；
计算当天预测收益和真实收益的 Spearman correlation；
对所有测试日取平均，得到 RankIC。
```

### 3.13 论文报告的主要效果

Kronos 论文报告的关键结果包括：

- 价格预测中 RankIC 相比领先 TSFM 大幅提升。
- 相比最佳非预训练模型也有明显提升。
- 波动率预测中 MAE 降低。
- 合成 K-line 的统计保真度提升。

这些结果说明 Kronos 的优势主要体现在：

```text
金融域数据 + 金融 tokenizer + 金融任务评估
```

而不只是模型参数量。

### 3.14 对你项目最关键的注意点：预训练时间泄漏

Kronos 的预训练数据覆盖到 2024 年中附近。论文中的测试集从之后开始，以降低时间泄漏风险。

如果你用：

```text
2018-01-01 到 2025-12-31
```

直接评估 Kronos 的 2023 年结果，可能会有问题：

```text
Kronos 预训练时可能已经见过类似甚至相同市场区间。
```

因此建议你的正式 test period 设置为：

```text
2024-07-01 到 2025-12-31
```

或者至少在报告中明确说明：

```text
由于公开预训练模型可能包含 2024 年中以前的金融数据，本文将主要评估 2024-07 之后的样本，以降低预训练数据重叠风险。
```

这会显著提高你报告的严谨性。

### 3.15 你实验中如何用 Kronos

输入数据：

```text
date, open, high, low, close, volume
```

如果有 amount：

```text
amount = close * volume
```

但美股 volume 是股数，crypto volume 的定义可能不同，所以 amount 要谨慎。

推荐先只用：

```text
open, high, low, close, volume
```

数据频率：

```text
daily
```

预测目标：

```text
future close
future return
future realized volatility
```

### 3.16 Kronos 和通用 TSFM 的公平比较

不可能完全公平，因为：

- Chronos/TimesFM 输入通常是单变量。
- Kronos 输入 OHLCV。
- Kronos 是金融专用预训练。

但你可以定义“任务公平”：

```text
所有模型都预测同一个未来 close / return；
所有模型在同一批 rolling windows 上评估；
只允许使用窗口过去的信息。
```

然后解释：

```text
Kronos 的优势如果存在，可能来自金融域预训练和 OHLCV 表示；
这正是本文想比较的核心差异。
```

### 3.17 报告中可以怎么写 Kronos

```text
Kronos is a financial-domain foundation model that treats OHLCV K-lines as a market language. It first learns a tokenizer that discretizes multivariate K-line observations into hierarchical market tokens, and then trains a decoder-only Transformer autoregressively on large-scale multi-market K-line data. Compared with general-purpose TSFMs, Kronos explicitly encodes financial microstructure-like K-line information and is therefore expected to better transfer to equity and crypto forecasting tasks.
```

中文：

```text
Kronos 是面向金融市场的基础模型，它将 OHLCV K-line 视为一种市场语言。模型先学习金融 tokenizer，将多维 K-line 观测离散化为层级市场 token，再在大规模多市场 K-line 数据上训练 decoder-only Transformer。相比通用 TSFM，Kronos 显式利用金融 K-line 结构，因此更可能在股票和加密货币预测任务上表现稳定。
```

## 4. FinCast: A Foundation Model for Financial Time-Series Forecasting

原文：

- https://arxiv.org/abs/2508.19609
- https://github.com/vincent05r/FinCast-fts
- https://huggingface.co/Vincent05R/FinCast

### 4.1 FinCast 和 Kronos 的区别

Kronos 更像：

```text
金融 K-line tokenizer + decoder-only Transformer
```

FinCast 更像：

```text
多金融域、多频率、大规模 decoder-only MoE foundation model
```

FinCast 的目标更宽：

- 股票。
- 加密货币。
- 外汇。
- 商品。
- 期货。
- 高频和低频数据。

### 4.2 论文试图解决什么问题

FinCast 认为金融时间序列预测面临三类核心问题：

1. **多域异质性**

   股票、外汇、期货、crypto 的统计性质不同。

2. **多频率**

   秒级、分钟级、日频、周频数据特征差异很大。

3. **非平稳和厚尾**

   金融市场状态会变化，极端事件对预测有很大影响。

因此它希望训练一个统一金融模型，而不是一个市场一个模型。

### 4.3 模型结构

FinCast 使用 decoder-only Transformer，并加入 sparse MoE。

MoE 的直观含义是：

```text
模型内部有多个 expert；
不同输入会被路由到不同 expert；
这样模型可以让不同 expert 负责不同市场状态或不同资产类型。
```

为什么金融适合 MoE：

- 股票和 crypto 的模式不同。
- 高频和低频的模式不同。
- 牛市、熊市、震荡市的模式不同。

一个普通 dense Transformer 需要用同一套参数适配所有情况；MoE 允许专家分工。

### 4.4 频率 embedding

FinCast 明确考虑时间频率。不同频率的序列不能简单混在一起：

```text
1 分钟 K-line 的局部波动模式 != 日频收盘价模式
```

因此模型加入 frequency embedding，让模型知道当前输入属于哪个时间粒度。

对你的启发：

```text
如果你的项目只做 daily 数据，频率问题简单；
如果未来加分钟线，就需要非常小心不同频率的归一化和评估。
```

### 4.5 PQ-Loss

FinCast 的一个重点是 Point-Quantile Loss。

直观上，它不只优化点预测，还优化分位数预测。

金融中这很重要，因为：

- 只预测均值不够。
- 风险管理关心尾部。
- 波动率和极端亏损需要概率预测。

可以理解为：

```text
PQ-Loss = 点预测误差 + 分位数预测误差 + 趋势/正则相关项
```

这比单纯 MSE 更贴近金融预测需求。

### 4.6 数据规模

FinCast 使用超过 20B 个金融时间点，覆盖多资产、多频率。

这让它的定位很清楚：

```text
FinCast 不是通用 TSFM，而是金融大规模预训练模型。
```

### 4.7 实验结果怎么理解

论文报告 FinCast 在 zero-shot benchmark 中相比 TimesFM、Chronos、TimesMOE 等模型降低平均误差。

同时，在 supervised benchmark 中：

- zero-shot FinCast 已经能超过部分 supervised 模型。
- fine-tuned FinCast 进一步提升。

这说明：

```text
金融域预训练 + 大规模金融数据 + 适合金融的 loss，可以带来明显优势。
```

### 4.8 为什么不建议你把 FinCast 当主模型

不是因为 FinCast 不好，而是因为课程项目要考虑可控性。

风险：

1. 模型大，推理/微调成本更高。
2. 仓库较新，工程接口可能还在变化。
3. 论文 benchmark 不一定容易完全复现。
4. 如果环境配置卡住，会拖累整个项目。

推荐定位：

```text
FinCast = related work + optional demo
Kronos = 金融专用主模型
Chronos/TimesFM = 通用 baseline
```

### 4.9 报告中可以怎么写 FinCast

```text
FinCast extends the financial foundation model direction by training a decoder-only sparse MoE model on multi-domain and multi-frequency financial data. Its use of frequency embeddings and point-quantile loss reflects the importance of frequency heterogeneity and probabilistic forecasting in financial applications. Due to its larger scale and evolving implementation, we discuss FinCast as related work and focus our empirical comparison on Kronos.
```

中文：

```text
FinCast 进一步推动了金融专用基础模型方向。它在多金融域、多频率数据上训练 decoder-only sparse MoE，并通过频率 embedding 和 Point-Quantile Loss 处理金融数据中的频率异质性和概率预测需求。考虑到模型规模和复现成本，本文将 FinCast 作为相关工作讨论，实证部分主要聚焦 Kronos。
```

## 5. Time Series Foundation Models for Multivariate Financial Time Series Forecasting

原文：

- https://arxiv.org/abs/2507.07296

### 5.1 这篇论文为什么重要

这篇不是提出新模型，而是做金融任务评估。它对你很关键，因为它回答：

```text
通用 TSFM 到底能不能直接用于金融预测？
```

它的结论没有简单说“TSFM 一定好”，而是比较谨慎。这正好能让你的报告更可信。

### 5.2 论文评估了什么

论文评估多个金融任务，包括：

- 国债收益率变化。
- 外汇波动率。
- equity spread prediction。

模型包括：

- TTM。
- Chronos。
- 未预训练的同架构模型。
- 传统金融/统计模型。

比较设置包括：

```text
zero-shot
fine-tuning
from-scratch / non-pretrained
```

### 5.3 样本效率

一个重要发现是：预训练模型在小样本场景下更有优势。

这可以理解为：

```text
当金融目标数据很少时，TSFM 已经从预训练中学到了一些通用时序结构，因此比从零训练更省数据。
```

但当训练数据足够或任务有强领域结构时，传统专门模型仍可能很强。

### 5.4 对你项目的启发

你不应该只报告：

```text
Chronos MAE = xxx
Kronos MAE = xxx
```

还应该分析：

```text
zero-shot 是否有效？
金融专用预训练是否比通用预训练好？
小数据场景中预训练是否有优势？
传统 baseline 是否仍然强？
```

这篇论文支持你做“通用 vs 金融专用”的比较，而不是盲目追求某个模型最高分。

### 5.5 报告中可以怎么写

```text
Recent evaluations of TSFMs on financial forecasting show that pretraining improves sample efficiency, but general-purpose TSFMs do not consistently dominate specialized financial baselines. This motivates our comparison between general-purpose TSFMs and a financial-domain model under a unified rolling evaluation.
```

中文：

```text
已有金融任务评估表明，预训练可以提升样本效率，但通用 TSFM 并不总是稳定优于金融专门模型。因此，本文在统一 rolling evaluation 下比较通用 TSFM 与金融专用模型，以分析金融域预训练是否带来额外收益。
```

## 6. Foundation Time-Series AI Model for Realized Volatility Forecasting

原文：

- https://arxiv.org/abs/2505.11163

### 6.1 为什么 volatility 适合你的项目

直接预测股票收益率非常难，因为收益率接近随机噪声。

但 volatility 有更明显的时间依赖：

```text
高波动期往往持续一段时间；
低波动期也往往持续；
这叫 volatility clustering。
```

因此，volatility forecasting 通常比 return direction 更稳定。

### 6.2 realized volatility 定义

如果未来 horizon 是 h 天，可以定义：

```text
RV_{t,h} = sqrt(sum_{i=1}^{h} r_{t+i}^2)
```

其中：

```text
r_t = log(close_t / close_{t-1})
```

也可以除以 h 做年化或平均化，但课程项目里保持定义一致即可。

### 6.3 论文的核心思想

这篇论文用 TimesFM 做 realized volatility forecasting。

流程：

```text
先测试 zero-shot TimesFM；
再进行 incremental / targeted fine-tuning；
最后与传统 volatility baseline 比较。
```

它强调：

```text
通用 foundation model 可以作为起点，但金融波动率模式需要进一步适配。
```

### 6.4 对你实验的直接建议

你可以把 volatility 作为加分任务：

```text
输入：过去 252 天 log return 或 OHLCV
输出：未来 5/20 天 realized volatility
模型：Chronos, TimesFM, Kronos
baseline：historical volatility, GARCH
指标：MAE, RMSE
```

如果你发现价格预测没有明显优势，volatility 任务可能更容易展示模型价值。

## 7. Re(Visiting) Time Series Foundation Models in Finance

原文：

- https://arxiv.org/abs/2511.18578

### 7.1 这篇论文的作用

这篇论文的价值在于提醒：

```text
通用 TSFM 在金融市场上的 zero-shot 表现可能有限。
```

它更系统地评估：

- off-the-shelf 通用 TSFM。
- fine-tuning。
- 金融数据重新预训练。

### 7.2 关键结论

可以概括为：

1. 直接拿通用 TSFM 做金融 zero-shot，并不一定有强效果。
2. 只做普通 fine-tuning 也未必足够。
3. 金融域数据上的预训练或更强领域适配更重要。

这和你选择 Kronos 的动机一致。

### 7.3 你报告里怎么用

如果实验结果是：

```text
Chronos/TimesFM 不如 Random Walk 或 Kronos
```

你可以解释：

```text
这与近期金融 TSFM 评估结论一致：金融收益率序列的低信噪比和非平稳性削弱了通用 TSFM 的 zero-shot 迁移能力，而金融域预训练更可能带来稳定收益。
```

如果实验结果是：

```text
Chronos/TimesFM 和 Kronos 差不多
```

也可以解释：

```text
在日频少资产、小规模 benchmark 中，金融专用模型优势可能不明显；更高频数据、更大股票池或 RankIC/volatility 指标可能更能体现差异。
```

## 8. Moirai: Unified Training of Universal Time Series Forecasting Transformers

原文：

- https://arxiv.org/abs/2402.02592

### 8.1 它和 Chronos / TimesFM 的关系

Moirai 也是通用 TSFM，但更强调 universal forecasting：

- 多频率。
- 多变量。
- 不同变量数量。
- 概率预测。

它的定位是：

```text
一个模型适配很多类型的时间序列预测任务。
```

### 8.2 为什么它不是你第一优先级

你的项目已经有：

```text
Chronos + TimesFM + Kronos
```

这已经足以构成完整比较。

Moirai 可以放在 related work：

```text
Moirai represents another general-purpose universal forecasting model, especially relevant for multivariate settings, but we do not include it in the main comparison due to project scope.
```

## 9. 你应该怎样读这些论文

不建议一篇篇从头读到尾。按项目目标读。

### 9.1 第一遍：只读这些部分

每篇论文先读：

```text
Abstract
Introduction
Method overview
Main results table
Conclusion / Limitations
```

目标是回答：

```text
它解决什么问题？
它的方法和别人有什么不同？
它在哪些任务上有效？
它的局限是什么？
```

### 9.2 第二遍：为实验读

重点读：

```text
data preprocessing
input/output format
context length
forecast horizon
metrics
baseline
train/test split
```

这些直接决定你怎么复现。

### 9.3 第三遍：为报告读

重点读：

```text
related work
ablation study
limitations
financial interpretation
```

这些用于写：

- Related Work。
- Method。
- Experiment Setup。
- Discussion。

## 10. 你的最终实验应如何体现论文细节

### 10.1 不要只比较 MAE/RMSE

金融论文很少只看点预测误差。你至少应该加入：

```text
Directional Accuracy
RankIC
```

可选加入：

```text
realized volatility MAE/RMSE
```

### 10.2 不要忽略数据泄漏

特别是 Kronos：

```text
正式测试尽量使用 2024-07 之后的数据。
```

这点写进报告会显得很专业。

### 10.3 不要把 FinCast 当作必须复现对象

FinCast 很适合写 related work，但不是最稳主线。

主线建议：

```text
Random Walk / ARIMA
vs Chronos-small
vs TimesFM
vs Kronos-small
```

### 10.4 最小实验矩阵

| 实验 | 数据 | 模型 | 任务 | 指标 |
|---|---|---|---|---|
| E1 | 6 个资产日频 close | Random Walk, ARIMA, Chronos, TimesFM | close/log close forecast | MAE, RMSE, MASE |
| E2 | 同上 | Chronos, TimesFM, Kronos | return direction | Directional Accuracy |
| E3 | 20 个资产日频 OHLCV | Chronos, TimesFM, Kronos | cross-sectional return ranking | RankIC |
| E4 | 6-20 个资产 | GARCH, Chronos, TimesFM, Kronos | realized volatility | MAE, RMSE |

## 11. 可以直接放进报告的 Related Work 草稿

下面是一段中文草稿，你可以之后再改成英文。

```text
近年来，时间序列基础模型试图将大规模预训练范式迁移到数值预测任务。Chronos 将连续时间序列经过缩放和量化后转化为离散 token，并使用 T5 架构进行概率预测，证明了 tokenization-based TSFM 在跨领域 zero-shot forecasting 中的可行性。TimesFM 则采用 patch-based decoder-only 架构，将连续时间序列片段映射为隐表示并预测未来 patch，进一步展示了大规模预训练模型在多频率、多 horizon 时间序列预测中的泛化能力。

然而，金融时间序列具有低信噪比、非平稳、厚尾分布和波动聚集等特征，通用 TSFM 并不一定能直接迁移到股票收益率预测。近期金融任务评估表明，预训练可以提升小样本场景下的样本效率，但通用 TSFM 未必稳定优于传统金融模型。因此，金融专用基础模型成为新的研究方向。

Kronos 将 OHLCV K-line 视为金融市场语言，先学习金融 tokenizer 将多维 K-line 离散化为层级 token，再在大规模多市场 K-line 数据上训练 decoder-only Transformer。FinCast 则在多金融域、多频率数据上训练 decoder-only sparse MoE 模型，并使用频率 embedding 和 Point-Quantile Loss 处理频率异质性和概率预测需求。基于这些工作，本文比较通用 TSFM 与金融专用模型在股票和加密货币预测中的表现，并分析金融域预训练是否带来额外收益。
```

## 12. 参考链接

- Chronos: https://arxiv.org/abs/2403.07815
- Chronos GitHub: https://github.com/amazon-science/chronos-forecasting
- TimesFM: https://arxiv.org/abs/2310.10688
- TimesFM GitHub: https://github.com/google-research/timesfm
- Kronos: https://arxiv.org/abs/2508.02739
- Kronos GitHub: https://github.com/shiyu-coder/Kronos
- Kronos-small: https://huggingface.co/NeoQuasar/Kronos-small
- FinCast: https://arxiv.org/abs/2508.19609
- FinCast GitHub: https://github.com/vincent05r/FinCast-fts
- FinCast checkpoint: https://huggingface.co/Vincent05R/FinCast
- Multivariate Financial TSFM evaluation: https://arxiv.org/abs/2507.07296
- Realized volatility with TimesFM: https://arxiv.org/abs/2505.11163
- Re(Visiting) TSFM in Finance: https://arxiv.org/abs/2511.18578
- Moirai: https://arxiv.org/abs/2402.02592
