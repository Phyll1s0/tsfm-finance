# TSFM / Kronos / FinCast 论文精读与实验路线

说明：这份文档不是论文全文逐字翻译，而是面向大作业的中文精读笔记。重点是解释论文要解决什么问题、方法怎么做、实验说明了什么、你可以怎样借鉴。

更新时间：2026-04-27

## 1. 先回答你的路线问题

可以先下载并跑通通用 TSFM，再做 Kronos 对比。这个路线是合理的，而且比一开始就只做金融专用模型更稳。

推荐主线：

```text
Step 1: Chronos-tiny / Chronos-small 跑通单变量 zero-shot
Step 2: TimesFM 200M 作为另一个通用 TSFM 对照
Step 3: Kronos-small / Kronos-base 跑金融 K-line/OHLCV zero-shot
Step 4: 用同一套金融 benchmark 比较通用 TSFM 与金融专用模型
Step 5: 时间允许再尝试 LoRA/fine-tuning 或 FinCast
```

这样设计的好处：

1. Chronos / TimesFM 是通用 TSFM，适合当 baseline。
2. Kronos 是金融专用 foundation model，适合当主模型或重点比较对象。
3. 如果 FinCast 跑起来困难，也不会影响项目主体。
4. 最终报告可以回答一个清晰问题：

```text
金融专用 foundation model 是否比通用时间序列 foundation model 更适合股票/加密货币预测？
```

## 2. 推荐论文阅读顺序

第一梯队，必须读：

1. Chronos: Learning the Language of Time Series
2. TimesFM: A decoder-only foundation model for time-series forecasting
3. Kronos: A Foundation Model for the Language of Financial Markets

第二梯队，写 related work 和讨论时读：

4. FinCast: A Foundation Model for Financial Time-Series Forecasting
5. Time Series Foundation Models for Multivariate Financial Time Series Forecasting
6. Foundation Time-Series AI Model for Realized Volatility Forecasting
7. Re(Visiting) Time Series Foundation Models in Finance

第三梯队，可选：

8. Moirai: Unified Training of Universal Time Series Forecasting Transformers
9. GIFT-Eval benchmark

## 3. 实验路线

### 3.1 第一阶段：通用 TSFM baseline

目标：

- 先把模型推理跑通。
- 不做微调。
- 用很小的数据跑出预测图和误差表。

建议模型：

```text
amazon/chronos-t5-tiny
amazon/chronos-t5-small
google/timesfm-2.0-500m-pytorch 或 TimesFM 2.5 200M，按官方仓库当前支持情况选择
```

建议数据：

```text
AAPL, NVDA, MSFT, TSLA, BTC-USD, ETH-USD
```

建议目标：

```text
log close price
log return
```

建议 horizon：

```text
1, 5, 20 个交易日
```

第一阶段验收标准：

- 能输入过去 252 或 512 天数据。
- 能输出未来 1/5/20 天预测。
- 能和 Random Walk 比 MAE、RMSE、MASE、Directional Accuracy。

### 3.2 第二阶段：Kronos 金融专用模型

Kronos 不只吃 close price，而是面向 K-line/OHLCV：

```text
open, high, low, close, volume
```

如果有 amount，可以加；如果没有，可以先不加。Kronos 官方说明中 `open/high/low/close` 是必需列，`volume/amount` 是可选列。

建议模型：

```text
NeoQuasar/Kronos-mini
NeoQuasar/Kronos-small
NeoQuasar/Kronos-base
```

推荐先用：

```text
NeoQuasar/Kronos-small
```

原因：

- 参数量约 24.7M，比较适合笔记本。
- Hugging Face 上公开。
- context length 为 512，和你股票日频实验很匹配。

Kronos-base 约 102.3M，也可以尝试，但不建议作为第一步。

第二阶段验收标准：

- 同一批股票/加密货币数据。
- Kronos 输出未来 OHLCV 或至少 close。
- 用同一套 rolling evaluation 和 Chronos / TimesFM 比较。

### 3.3 第三阶段：统一 benchmark

核心原则：所有模型都用同一套测试窗口。

推荐设置：

```text
context length = 252 或 512
horizon = 1, 5, 20
step = 5 或 20
test period = 2023-01-01 到 2025-12-31
```

模型比较表：

| 类型 | 模型 | 输入 | 任务 |
|---|---|---|---|
| Naive baseline | Random Walk | close/log close | price forecast |
| Traditional | ARIMA | log close | price forecast |
| General TSFM | Chronos-small | log close / return | univariate forecast |
| General TSFM | TimesFM | log close / return | univariate forecast |
| Financial FM | Kronos-small | OHLCV | K-line forecast |
| Financial FM | FinCast | financial series | optional |

关键指标：

```text
MAE
RMSE
MASE
Directional Accuracy
RankIC，可选
Realized Volatility MAE/RMSE，可选
```

## 4. 关键论文中文精读

## 4.1 Chronos: Learning the Language of Time Series

原文链接：

- https://arxiv.org/abs/2403.07815
- https://github.com/amazon-science/chronos-forecasting

### 论文要解决的问题

传统时间序列预测通常是一类数据训练一个模型，换数据集就重新训练。Chronos 想把大语言模型的预训练范式迁移到时间序列：先在大量不同领域的时间序列上预训练，然后在未见过的新序列上 zero-shot 预测。

论文的核心问题是：

```text
能不能把数值时间序列转换成类似语言 token 的形式，然后用已有 Transformer 语言模型架构做预测？
```

### 方法中文意译

Chronos 的关键想法是“把时间序列变成语言”。

原始时间序列是连续数值，例如：

```text
x_1, x_2, ..., x_t
```

模型不能直接把每个连续值当成词，因此 Chronos 做了两步：

1. Scaling：先把序列按尺度归一化，减少不同序列量纲差异。
2. Quantization：把连续数值离散化到固定 vocabulary 中，变成 token。

这样，时间序列就变成：

```text
token_1, token_2, ..., token_t
```

接下来 Chronos 使用 T5 系列 Transformer，在 token 序列上训练 cross-entropy loss。预测未来时，模型不是直接输出一个点预测，而是生成未来 token，再通过反量化和反缩放还原成数值预测。

### 重要实验结论

论文在 42 个数据集上比较 Chronos 与传统模型、深度学习模型。核心结论是：

1. 如果测试数据属于训练语料相近的分布，Chronos 表现明显好。
2. 在未见过的数据集上，Chronos 的 zero-shot 结果也能接近甚至超过为该数据集专门训练的模型。
3. 预训练时间序列模型可以简化预测流程，不必每个数据集都从头训练。

### 对你项目的启发

Chronos 是很好的通用 TSFM baseline，但它不是金融专用模型。

你可以这样使用它：

```text
用 Chronos-tiny/small 在股票 close price 或 log return 上做 zero-shot。
再用 Kronos 在 OHLCV/K-line 上做同样 horizon 的预测。
比较通用 TSFM 和金融专用模型的差异。
```

写报告时可以强调：

```text
Chronos 提供了“通用预训练时间序列模型”的参照；如果 Kronos 更好，可能说明金融市场数据需要专门 tokenizer 和金融域预训练。
```

### 局限

Chronos 的输入通常是单变量序列。股票市场中的 OHLCV、成交量、横截面关系、市场 regime change 并没有被充分显式建模。因此它在金融收益率预测上不一定强。

## 4.2 TimesFM: A decoder-only foundation model for time-series forecasting

原文链接：

- https://arxiv.org/abs/2310.10688
- https://github.com/google-research/timesfm

### 论文要解决的问题

TimesFM 也是通用时间序列基础模型。它想回答：

```text
能不能训练一个 decoder-only 模型，让它在不同 history length、forecast horizon 和时间频率下都能直接 zero-shot 预测？
```

它和 Chronos 的共同点是都强调预训练和 zero-shot。区别是 TimesFM 更明确采用 decoder-only forecasting 架构，并用 patch 方式处理时间序列。

### 方法中文意译

TimesFM 把时间序列分成 patch。每个 patch 包含一段连续数值，模型不是逐点看序列，而是按块处理。这样做的好处是：

1. 降低序列长度，提升计算效率。
2. 保留局部时间模式。
3. 更适合长历史窗口和多 horizon 预测。

模型使用 decoder-only Transformer。给定历史 patch，模型预测未来 patch。

可以理解为：

```text
历史序列 -> patch embedding -> decoder-only Transformer -> 未来序列
```

### 重要实验结论

论文报告 TimesFM 在多种公共时间序列数据集上的 zero-shot 表现接近针对单个数据集训练的 supervised SOTA 模型。它强调模型能跨预测长度、历史长度和时间粒度泛化。

### 对你项目的启发

TimesFM 适合作为第二个通用 TSFM baseline。

建议用法：

```text
Chronos = tokenization + T5 路线
TimesFM = patch + decoder-only 路线
Kronos = financial K-line tokenizer + decoder-only 路线
```

这样你的 related work 很清楚：从通用模型到金融专用模型。

### 局限

TimesFM 原本不是专门为金融市场训练。金融收益率具有强噪声、非平稳、厚尾、波动聚集等特征，zero-shot 不一定能稳定超过金融专用 baseline。

## 4.3 Kronos: A Foundation Model for the Language of Financial Markets

原文链接：

- https://arxiv.org/abs/2508.02739
- 
- https://huggingface.co/NeoQuasar/Kronos-small

### 论文要解决的问题

Kronos 的出发点比 Chronos / TimesFM 更贴近你的题目。

它认为，通用 TSFM 直接用于金融 K-line 数据时存在两个问题：

1. 金融数据高噪声、非平稳，通用模型不一定学到了金融市场结构。
2. 许多 TSFM 只关注普通 forecast，没有充分覆盖 volatility prediction、synthetic K-line generation 等金融任务。

因此 Kronos 的问题设定是：

```text
能否为金融 K-line 数据训练一个专门的 foundation model，使其能统一处理价格预测、波动率预测和金融序列生成？
```

### 方法中文意译

Kronos 使用两阶段框架。

第一阶段：金融 tokenizer。

普通时间序列 tokenizer 可能只处理单变量数值，但 K-line 是多维的：

```text
open, high, low, close, volume, amount
```

Kronos 设计专门 tokenizer，把连续的多维市场信息离散化成 token，同时尽量保留：

1. 价格动态。
2. 交易活跃度。
3. 多变量之间的关系。

第二阶段：自回归 Transformer。

K-line 被 token 化之后，Kronos 使用 decoder-only Transformer 做自回归预训练。它的学习目标类似：

```text
给定过去 K-line token，预测下一个 K-line token。
```

因此它可以生成未来 K-line 序列，也可以用于价格预测、波动率预测和合成数据生成。

### 数据和模型规模

论文和官方仓库说明 Kronos 使用超过 12B 条 K-line 记录，覆盖 45 个全球交易所。

公开模型包括：

| 模型 | 参数量 | context length | 是否公开 |
|---|---:|---:|---|
| Kronos-mini | 4.1M | 2048 | 是 |
| Kronos-small | 24.7M | 512 | 是 |
| Kronos-base | 102.3M | 512 | 是 |
| Kronos-large | 499.2M | 512 | 暂未公开 |

### 重要实验结论

论文报告 Kronos 在多个金融任务中表现强于通用 TSFM 和非预训练模型：

1. 价格预测中，RankIC 相比领先 TSFM 提升 93%。
2. 相比最佳非预训练 baseline，RankIC 提升 87%。
3. 波动率预测中，MAE 降低 9%。
4. 合成 K-line 生成中，fidelity 提升 22%。

这些数字说明 Kronos 论文声称的优势不只是点预测误差，而是包括横截面排序、波动率和生成质量。

### 对你项目的启发

Kronos 非常适合做你的主模型。

你可以把研究问题写成：

```text
金融专用 tokenizer 和金融域预训练是否能让 foundation model 在股票/加密货币预测上优于通用 TSFM？
```

建议实验设计：

1. 用 Chronos/TimesFM 预测 close 或 log close。
2. 用 Kronos 预测 OHLCV/K-line。
3. 用统一 horizon 比较 close price forecast。
4. 再比较 return direction、RankIC 和 volatility。

### 注意

Kronos 的官方 fine-tuning 示例偏 A 股和 Qlib。如果你做美股/加密货币，第一步应该先做 zero-shot 对比，不要一上来就微调。微调可以作为加分项。

## 4.4 FinCast: A Foundation Model for Financial Time-Series Forecasting

原文链接：

- https://arxiv.org/abs/2508.19609
- https://github.com/vincent05r/FinCast-fts
- https://huggingface.co/Vincent05R/FinCast

### 论文要解决的问题

FinCast 也是金融专用 foundation model，但范围更宽。它关注的问题是：

```text
金融序列跨股票、商品、期货、外汇、加密货币，并且有秒级、分钟级、日频、周频等不同时间分辨率，能否用一个统一模型做预测？
```

论文认为金融预测难点主要来自：

1. 时间非平稳。
2. 多金融域之间差异大。
3. 时间频率不同。
4. 深度学习模型容易过拟合，常常需要大量领域微调。

### 方法中文意译

FinCast 是 decoder-only Transformer，并引入了两个重要设计：

1. PQ-Loss：同时考虑点预测和分位数/概率预测。
2. MoE：使用 mixture-of-experts，让不同专家适配不同金融域或模式。

直观理解：

```text
输入金融时间序列 + 频率/资产类型信息
-> decoder-only Transformer
-> MoE 专家分工
-> 输出点预测与概率预测
```

### 数据和效果

论文和官方仓库说明 FinCast 使用超过 20B 个金融时间点，覆盖多个金融域和时间分辨率。

论文报告：

1. 在 zero-shot benchmark 上，平均 MSE 降低约 20%，MAE 降低约 10%。
2. 在 supervised benchmark 上，zero-shot 版本也能超过部分 supervised SOTA。
3. fine-tuned 版本进一步提升。

### 对你项目的启发

FinCast 很适合放在 related work，因为它说明金融专用 foundation model 是最新趋势。

但我不建议你把 FinCast 作为大作业主模型，原因是：

1. 模型规模更大，工程复杂度高于 Kronos。
2. 官方仓库说明 PEFT/LoRA 还在测试和更新。
3. Hugging Face 页面相对简略，复现风险更高。

更稳妥的定位：

```text
Kronos = 主金融专用模型
FinCast = related work / optional demo
```

## 4.5 Time Series Foundation Models for Multivariate Financial Time Series Forecasting

原文链接：

- https://arxiv.org/abs/2507.07296

### 论文要解决的问题

这篇文章不是提出一个新模型，而是评估已有 TSFM 在金融多变量时间序列上的效果。

它研究的问题是：

```text
通用 TSFM 在真实金融任务上到底有没有用？
```

### 方法与任务

论文评估了 TTM 和 Chronos，任务包括：

1. 美国 10 年期国债收益率变化。
2. EUR/USD 波动率。
3. equity spread prediction。

它同时比较了：

1. zero-shot。
2. fine-tuning。
3. 未预训练但架构相同的模型。
4. 传统金融/统计 baseline。

### 重要结论

论文的结论比较克制，对你很有用：

1. TSFM 在小数据场景有明显样本效率优势。
2. 预训练模型比同架构未预训练模型需要更少数据。
3. 但传统专门模型在部分任务上仍能匹配或超过 TSFM。
4. 金融领域要取得竞争力，可能需要金融域预训练和架构调整。

### 对你项目的启发

这篇论文可以帮你避免过度承诺。

你可以在报告里写：

```text
已有研究表明，通用 TSFM 在金融任务中有一定迁移能力，但并不稳定优于传统专门模型。因此本文进一步比较通用 TSFM 与金融专用模型 Kronos。
```

## 4.6 Foundation Time-Series AI Model for Realized Volatility Forecasting

原文链接：

- https://arxiv.org/abs/2505.11163

### 论文要解决的问题

这篇论文把重点放在 realized volatility forecasting，而不是直接预测价格或收益率。

它的问题是：

```text
TimesFM 这样的通用 foundation model 能不能用于金融风险管理中的波动率预测？
```

### 方法中文意译

作者先测试 TimesFM 的 zero-shot 能力，再提出 incremental fine-tuning。所谓 incremental fine-tuning，可以理解为让模型随着新的金融收益率数据逐步适配市场变化。

比较对象包括传统计量模型，例如波动率预测常见 baseline。

### 重要结论

论文认为：

1. TimesFM zero-shot 可以作为合理 baseline。
2. 但要有效学习金融波动率模式，targeted / incremental fine-tuning 很关键。
3. 微调后模型在统计检验中优于传统模型。

### 对你项目的启发

如果你担心价格预测效果不好，可以加入 realized volatility。

推荐把它作为加分任务：

```text
任务：预测未来 5 日或 20 日 realized volatility
模型：Chronos / TimesFM / Kronos
baseline：historical volatility / GARCH
```

这比直接预测明天涨跌更容易得到稳定结论。

## 4.7 Re(Visiting) Time Series Foundation Models in Finance

原文链接：

- https://arxiv.org/abs/2511.18578

### 论文要解决的问题

这篇文章做的是更系统的金融市场评估。

核心问题：

```text
通用 off-the-shelf TSFM 在全球金融市场预测中是否真的有效？
```

### 重要结论

论文的结论偏谨慎：

1. 现成通用 TSFM 在金融 zero-shot 和 fine-tuning 设置下表现有限。
2. 从金融数据上重新预训练的模型能带来更明显的预测和经济收益。
3. 金融领域的 domain-specific adaptation 很关键。

### 对你项目的启发

这篇论文可以成为你选择 Kronos 的动机：

```text
如果通用 TSFM 在金融市场上迁移有限，那么金融专用 foundation model 值得被单独评估。
```

也可以作为结果解释：

```text
若 Chronos/TimesFM 打不过 Random Walk 或 Kronos，这与已有研究中“通用 TSFM 金融 zero-shot 有限”的发现一致。
```

## 4.8 Moirai: Unified Training of Universal Time Series Forecasting Transformers

原文链接：

- https://arxiv.org/abs/2402.02592

### 论文要解决的问题

Moirai 关注 universal forecasting，即一个模型适配多领域、多频率、多变量的时间序列预测。

它要解决三类挑战：

1. 跨频率学习。
2. 多变量数量不固定。
3. 大规模时间序列数据的分布差异。

### 方法中文意译

Moirai 使用 masked encoder-based Transformer，并在 LOTSA 大规模开放时间序列数据上训练。与 Chronos/TimesFM 相比，Moirai 对 multivariate forecasting 更友好。

### 对你项目的定位

Moirai 可作为扩展模型，但不是第一优先级。

如果你的项目只做日频股票和加密货币：

```text
Chronos + TimesFM + Kronos 已经足够。
```

Moirai 可放在 related work 或 optional experiment。

## 5. 你可以怎样写 Related Work

建议写成三段。

第一段：通用时间序列基础模型。

```text
Chronos, TimesFM 和 Moirai 表明，大规模预训练可以让单个模型在多个时间序列数据集上进行 zero-shot forecasting。这些模型通常通过 tokenization、patching 或 universal transformer 结构，将不同领域的序列统一建模。
```

第二段：金融领域的挑战。

```text
金融时间序列具有低信噪比、非平稳、厚尾分布、波动聚集和跨资产异质性。已有金融评估研究表明，通用 TSFM 虽有迁移潜力，但并不稳定优于传统金融模型，尤其是在收益率预测等高噪声任务上。
```

第三段：金融专用 foundation model。

```text
Kronos 和 FinCast 代表了金融专用预训练方向。Kronos 针对 OHLCV/K-line 设计 tokenizer，并在大规模多市场 K-line 数据上自回归预训练；FinCast 使用金融多域、多频率数据训练 decoder-only MoE 模型。本文以 Kronos 为金融专用模型代表，并与 Chronos/TimesFM 等通用 TSFM 对比。
```

## 6. 最推荐的最终题目

如果你决定加入 Kronos，推荐题目改成：

**通用与金融专用时间序列基础模型在股票和加密货币预测中的比较研究**

英文：

**General-purpose vs Financial Time Series Foundation Models for Stock and Cryptocurrency Forecasting**

更偏研究型的标题：

**Are Financial Foundation Models Better Forecasters? A Comparative Study of Chronos, TimesFM, and Kronos on Equity and Crypto Time Series**

## 7. 最小可行实验

如果只做一个可交版本：

数据：

```text
AAPL, MSFT, NVDA, TSLA, BTC-USD, ETH-USD
2018-01-01 到 2025-12-31
daily OHLCV
```

模型：

```text
Random Walk
ARIMA
Chronos-small
TimesFM
Kronos-small
```

任务：

```text
close price forecasting
return direction forecasting
realized volatility forecasting，可选
```

指标：

```text
MAE
RMSE
MASE
Directional Accuracy
RankIC，可选
```

结论目标：

```text
验证金融专用模型 Kronos 是否在金融数据上比通用 TSFM 更稳定；
如果没有明显优势，则分析任务、数据频率、horizon、指标和金融市场噪声对结果的影响。
```

## 8. 下载和实现建议

不要一开始下载所有模型。建议按顺序来：

### 8.1 先跑 Chronos

```bash
pip install chronos-forecasting
```

或按官方 GitHub 安装。

先用：

```text
amazon/chronos-t5-tiny
```

再试：

```text
amazon/chronos-t5-small
```

### 8.2 再跑 Kronos

```bash
git clone https://github.com/shiyu-coder/Kronos.git
cd Kronos
pip install -r requirements.txt
```

模型：

```text
NeoQuasar/Kronos-small
NeoQuasar/Kronos-Tokenizer-base
```

### 8.3 FinCast 放到后面

FinCast 可以先不跑。等你完成 Chronos / TimesFM / Kronos 的结果表之后，再决定是否加入 FinCast。

原因：

```text
FinCast 论文很新，模型大，仓库还在持续更新；
Kronos 更适合作为课程项目的金融专用主模型。
```

## 9. 参考资料

- Chronos paper: https://arxiv.org/abs/2403.07815
- Chronos GitHub: https://github.com/amazon-science/chronos-forecasting
- TimesFM paper: https://arxiv.org/abs/2310.10688
- TimesFM GitHub: https://github.com/google-research/timesfm
- Kronos paper: https://arxiv.org/abs/2508.02739
- Kronos GitHub: https://github.com/shiyu-coder/Kronos
- Kronos small checkpoint: https://huggingface.co/NeoQuasar/Kronos-small
- FinCast paper: https://arxiv.org/abs/2508.19609
- FinCast GitHub: https://github.com/vincent05r/FinCast-fts
- FinCast checkpoint: https://huggingface.co/Vincent05R/FinCast
- Time Series Foundation Models for Multivariate Financial Time Series Forecasting: https://arxiv.org/abs/2507.07296
- Foundation Time-Series AI Model for Realized Volatility Forecasting: https://arxiv.org/abs/2505.11163
- Re(Visiting) Time Series Foundation Models in Finance: https://arxiv.org/abs/2511.18578
- Moirai paper: https://arxiv.org/abs/2402.02592
