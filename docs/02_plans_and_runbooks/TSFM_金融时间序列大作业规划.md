# TSFM 在金融时间序列预测中的大作业规划

## 1. 推荐题目

推荐题目：

**面向金融时间序列的 Time Series Foundation Models 零样本预测与领域适配研究**

英文题目：

**Financial Domain Adaptation of Time Series Foundation Models: Zero-shot Forecasting and LoRA Fine-tuning on Equity and Crypto Time Series**

这个题目比“用大模型预测股票”更合适。它强调的是机器学习问题：通用时间序列基础模型在金融域是否能迁移、是否需要领域适配、适配后在哪些指标上改善。

## 2. 核心研究问题

建议围绕三个问题展开：

1. 通用 TSFM 在金融时间序列上 zero-shot 表现如何？
2. 使用少量金融序列做 LoRA / 参数高效微调后，是否优于 zero-shot？
3. TSFM 更适合预测价格水平、收益率方向，还是波动率/不确定性？

推荐把主线定为：

**先做可复现 benchmark，再比较 zero-shot 与金融域微调。**

不建议把重点放在真实交易收益。股票预测很容易被质疑数据泄漏、交易成本、幸存者偏差和过拟合。交易回测可以作为附加分析，但不要作为核心指标。

## 3. 可执行项目范围

### 最低可交版本

- 数据：
  - Monash Bitcoin 数据集。
  - 自建 10 只美股数据集，例如 AAPL、MSFT、NVDA、GOOGL、AMZN、META、TSLA、JPM、XOM、UNH。
- 模型：
  - Chronos-tiny / Chronos-small。
  - TimesFM 2.5 200M，如果环境能跑。
- baseline：
  - Naive / Random Walk。
  - ARIMA 或 ETS。
- 预测任务：
  - 价格或 log price 的短期预测。
  - log return 的方向预测。
- 指标：
  - MAE、RMSE、MASE。
  - Directional Accuracy。

### 推荐完成版本

- 数据：
  - Monash Bitcoin。
  - 20-50 只美股。
  - BTC-USD、ETH-USD。
- 模型：
  - Chronos-tiny / small。
  - TimesFM 2.5 200M。
  - Moirai-small 作为扩展。
- 预测 horizon：
  - 1、5、20 个交易日。
- 评估方式：
  - rolling-origin evaluation。
- 微调：
  - 只选择一个模型做 LoRA，例如 TimesFM 2.5 或 Chronos-small。

### 加分版本

- 加入 volatility 预测任务，例如 5 日或 20 日 realized volatility。
- 加入概率预测指标，例如 pinball loss、coverage、CRPS。
- 做跨资产泛化实验：
  - 一部分股票参与微调。
  - 留出另一部分股票完全不参与微调。
  - 测试模型是否学到金融域共性，而不只是记住单个股票。

## 4. Benchmark 设计

### 4.1 数据集 1：Monash Bitcoin

Monash Time Series Forecasting Repository 中包含 Bitcoin 数据集，领域是 Economic，包含 18 条序列，长度约 2659 到 4581。这个数据集的优势是公开、标准化、可复现，而且 Monash 本身提供传统模型和部分新模型的 benchmark 结果。

用途：

- 作为公开 benchmark。
- 用来证明你的实验不是只在自建数据上跑。
- 可与 Monash 的 MASE 等指标对齐。

### 4.2 数据集 2：自建股票/加密货币 benchmark

建议使用 daily adjusted close。股票可以先从美股大市值公司开始：

```text
AAPL, MSFT, NVDA, GOOGL, AMZN, META, TSLA, JPM, XOM, UNH,
AVGO, ORCL, COST, HD, MA, V, PG, JNJ, NFLX, AMD
```

加密货币：

```text
BTC-USD, ETH-USD
```

建议时间范围：

```text
2015-01-01 到 2025-12-31
```

如果课程时间紧，可以缩小为：

```text
2018-01-01 到 2025-12-31
```

### 4.3 数据切分

推荐按时间切分，避免未来信息泄漏：

```text
Train: 2015-01-01 到 2021-12-31
Validation: 2022-01-01 到 2022-12-31
Test: 2023-01-01 到 2025-12-31
```

如果只做 zero-shot，也仍然使用这个切分方式。zero-shot 模型不在 train 上训练，但 baseline 和 scaler/调参需要严格只用历史数据。

### 4.4 Rolling-origin evaluation

不要只预测一次未来。建议在测试集上滚动评估：

```text
context window = 252 或 512 个交易日
horizon = 1, 5, 20 个交易日
step = 5 或 20 个交易日
```

每个评估点：

1. 取过去 context window 作为输入。
2. 预测未来 horizon。
3. 记录预测误差。
4. 向前滚动 step。

这样可以得到稳定的平均指标，而不是某一次预测的偶然结果。

## 5. 预测目标

### 5.1 价格预测

推荐输入：

```text
log_adjusted_close = log(adjusted_close)
```

优点：

- 比原始价格尺度更稳定。
- 可反变换回价格。
- 与 Random Walk baseline 对比清晰。

评价指标：

- MAE
- RMSE
- MASE
- sMAPE，作为附加即可

### 5.2 收益率预测

推荐定义：

```text
return_t = log(price_t / price_{t-1})
```

可做任务：

- 预测未来 1 日收益率。
- 预测未来 5 日累计收益率。
- 预测未来 20 日累计收益率。

评价指标：

- MAE
- RMSE
- Directional Accuracy：预测涨跌方向是否正确
- Spearman rank correlation：如果做横截面排序

金融预测中收益率往往信噪比很低。TSFM 未必能显著提升 MAE/RMSE，但如果方向准确率或排序相关性略有改善，也可以作为讨论点。

### 5.3 波动率预测，可作为加分项

定义 realized volatility：

```text
RV_{t,h} = sqrt(sum_{i=1}^h return_{t+i}^2)
```

推荐 horizon：

```text
h = 5 或 20
```

baseline：

- Historical volatility。
- GARCH。
- HAR-RV，如果你愿意多做一点金融计量。

波动率预测比价格收益率预测更适合金融时间序列模型，因为 volatility clustering 更明显。

## 6. 模型选择

### 6.1 Chronos

Chronos 把连续时间序列数值经过 scaling 和 quantization 转成离散 token，然后使用 T5 系列语言模型架构做概率预测。它适合做你的第一个模型，因为 tiny / small checkpoint 较轻，推理成本低。

建议使用：

```text
amazon/chronos-t5-tiny
amazon/chronos-t5-small
```

用途：

- zero-shot 主力模型。
- 如果资源允许，可尝试 PEFT/LoRA 微调。

### 6.2 TimesFM

TimesFM 是 Google Research 的 decoder-only 时间序列基础模型。当前仓库显示 TimesFM 2.5 为 200M 参数，支持更长 context，并且仓库中已经加入 HuggingFace Transformers + PEFT/LoRA 的 fine-tuning 示例。

建议使用：

```text
TimesFM 2.5 200M
```

用途：

- zero-shot 对比模型。
- 推荐作为 LoRA 微调候选，因为官方仓库已有 PEFT/LoRA 示例。

### 6.3 Moirai

Moirai 是 Salesforce 的通用时间序列基础模型。原始 Moirai 使用 masked encoder 结构，支持任意变量数的 multivariate forecasting，并使用 LOTSA 大规模开放时间序列数据预训练。

建议使用：

```text
Salesforce/moirai-1.0-R-small
```

用途：

- 作为第三个 zero-shot 模型。
- 如果项目时间紧，可以只在 Monash Bitcoin 上跑。

## 7. Baseline 设计

金融预测必须有强 baseline，否则模型结果没有说服力。

### 7.1 必做 baseline

Naive / Random Walk：

```text
price_{t+h} = price_t
```

Zero Return：

```text
return_{t+h} = 0
```

Historical Mean：

```text
return forecast = 过去 N 天平均收益率
```

这些 baseline 很强。特别是在股票价格预测中，Random Walk 经常很难被稳定击败。

### 7.2 推荐 baseline

- ARIMA：价格/log price。
- ETS：价格/log price。
- GARCH：波动率。
- PatchTST / DLinear：如果你想和深度学习专用模型比较。

### 7.3 结果解释策略

如果 TSFM 没有打败 Random Walk，不要把它视为项目失败。金融市场本来就是低信噪比场景。可以把结论写成：

> 通用 TSFM 在标准时间序列 benchmark 上有明显迁移能力，但在金融收益率预测上 zero-shot 效果受限；领域微调和波动率任务比直接预测价格/收益率更有潜力。

这反而是合理、可信的结论。

## 8. 微调方案

### 8.1 推荐微调对象

优先级：

1. TimesFM 2.5 + LoRA，如果环境允许。
2. Chronos-small + LoRA/PEFT。
3. 不做微调，只做 zero-shot + 系统 benchmark。

大作业不建议从零预训练。成本太高，而且不符合 laptop-friendly scope。

### 8.2 微调任务

推荐微调目标：

```text
输入：过去 252 或 512 天 log price / return
输出：未来 1、5、20 天
```

更稳妥的选择：

```text
输入：过去 252 天 return
输出：未来 5 或 20 天 realized volatility
```

原因：

- 收益率方向很难预测。
- 波动率有更强时间依赖。
- 金融风险管理中 volatility forecasting 是经典任务，更容易对照 GARCH 等 baseline。

### 8.3 微调/测试拆分

建议同时做两个测试：

Test A：seen assets, future time

```text
微调使用 AAPL/MSFT/NVDA 等股票的 2015-2021
测试同一批股票的 2023-2025
```

Test B：unseen assets, future time

```text
微调使用 80% 股票
测试剩余 20% 从未参与训练的股票
```

Test B 更能证明模型是否学到金融域共性。

## 9. 实验矩阵

建议最终报告至少包含下表。

| 实验 | 数据 | 模型 | 是否微调 | 目标 | 指标 |
|---|---|---|---|---|---|
| E1 | Monash Bitcoin | Naive / ARIMA / Chronos / TimesFM | 否 | price/log price | MASE, MAE, RMSE |
| E2 | 10-20 只美股 | Naive / Chronos / TimesFM | 否 | log price | MAE, RMSE, MASE |
| E3 | 10-20 只美股 | Naive / Chronos / TimesFM | 否 | return direction | Directional Accuracy |
| E4 | 20-50 只股票 + BTC/ETH | TimesFM 或 Chronos | LoRA | log price 或 return | MAE, RMSE, DA |
| E5 | 20-50 只股票 | GARCH / TSFM | LoRA 可选 | realized volatility | RMSE, MAE |
| E6 | 20-50 只股票 | Chronos / TimesFM / Kronos | 否或 LoRA | selective prediction | hit rate, coverage, conditional return |

如果时间有限，完成 E1-E3 就足够构成一个完整项目。E4/E5 是加分。

## 9.1 选择性预测：只在模型“足够有把握”时出手

你提出的“给下一次预测设置一个预期值，当预期值达到某个程度后，希望成功率足够高”可以正式定义为 **selective prediction** 或 **confidence-thresholded forecasting**。

它的思想不是要求模型每一天都预测正确，而是回答：

```text
当模型给出足够强的上涨/下跌信号时，这些高置信度样本的成功率是否显著高于普通样本？
```

这比单纯看 MAE/RMSE 更符合金融场景，因为真实交易中可以选择不出手。

### 9.1.1 预测目标

以未来 h 日收益率为例：

```text
r_{t,h} = log(close_{t+h} / close_t)
```

模型输出未来价格或收益率后，得到预测收益：

```text
\hat r_{t,h}
```

如果模型能输出多条 sample path 或分位数预测，还可以估计不确定性：

```text
\hat \sigma_{t,h}
```

### 9.1.2 三种可用的“预期值/信号分数”

第一种：预测收益率阈值。

```text
score_t = |\hat r_{t,h}|
```

只在模型预测涨幅或跌幅足够大时出手：

```text
trade if |\hat r_{t,h}| >= tau
```

第二种：风险调整后的预测收益。

```text
score_t = |\hat r_{t,h}| / \hat \sigma_{t,h}
```

这比直接用预测收益更合理。因为预测涨 2%，如果不确定性很大，并不一定可靠；预测涨 1%，但模型分布很集中，反而可能更可信。

第三种：上涨概率。

如果模型能给出多条未来路径：

```text
p_t = P(r_{t,h} > 0)
```

只在上涨概率足够高时做多：

```text
long if p_t >= tau
```

或者只在下跌概率足够高时看空：

```text
short / avoid if p_t <= 1 - tau
```

课程项目里最推荐第二种或第三种：

```text
score = |\hat r| / \hat \sigma
```

或：

```text
score = max(P(up), P(down))
```

### 9.1.3 成功率定义

如果只做方向预测：

```text
success_t = 1(sign(\hat r_{t,h}) == sign(r_{t,h}))
```

高置信度样本成功率：

```text
HitRate(tau) = mean(success_t | score_t >= tau)
```

覆盖率：

```text
Coverage(tau) = count(score_t >= tau) / count(all samples)
```

这两个指标必须一起看。因为阈值越高，成功率通常越高，但样本数会减少。

理想结果是：

```text
tau 提高 -> hit rate 提高
但 coverage 不至于低到没有实际意义
```

### 9.1.4 结果表应该长什么样

可以设置几个分位数阈值：

```text
top 50% confidence
top 30% confidence
top 20% confidence
top 10% confidence
```

结果表：

| 模型 | Horizon | Confidence subset | Coverage | Hit Rate | Avg True Return | Sharpe 可选 |
|---|---:|---:|---:|---:|---:|---:|
| Random Walk | 5 | all | 100% | 50.1% | 0.02% | - |
| Chronos | 5 | top 30% | 30% | 53.0% | 0.08% | 0.12 |
| TimesFM | 5 | top 30% | 30% | 52.5% | 0.06% | 0.10 |
| Kronos | 5 | top 30% | 30% | 57.8% | 0.15% | 0.21 |

图可以画：

```text
x 轴: coverage 或 confidence threshold
y 轴: hit rate
```

如果 Kronos 的曲线在高置信度区域明显高于 Chronos / TimesFM，这就是一个很好的项目亮点。

### 9.1.5 评价时要避免的问题

第一，阈值不能在测试集上调。

推荐：

```text
Validation set: 2024-07 到 2024-12，用来选 tau
Test set: 2025-01 到 2026-04，用来最终报告
```

如果你在 test set 上挑最好的阈值，会产生数据窥探。

第二，不能只报告成功率。

必须同时报告：

```text
hit rate
coverage
average realized return
sample count
```

否则模型可能只在极少数样本上看起来很准。

第三，金融中 51%-55% 的方向准确率已经可能有意义。

不要期待 70%-80%。如果覆盖率合理、交易成本后仍有正收益，略高于 50% 就已经值得讨论。

### 9.1.6 可以写成一个独立研究问题

可以在报告中加入：

```text
RQ3: Can foundation models identify high-confidence financial forecasts?
```

中文：

```text
研究问题 3：基础模型能否识别高置信度金融预测样本？
```

对应结论可以写：

```text
虽然所有模型在全样本方向预测上提升有限，但在高置信度子集上，金融专用模型的 hit rate 和 realized return 更高，说明模型的置信度或信号强度具有一定筛选价值。
```

## 10. 具体工作路线

### 第 1 阶段：复现实验环境

目标：

- 能下载模型。
- 能跑一个样例序列的 zero-shot forecast。

任务：

1. 建立 Python 环境。
2. 安装基础库：
   - pandas
   - numpy
   - matplotlib
   - scikit-learn
   - statsmodels
   - torch
   - transformers
3. 跑通 Chronos tiny 的单序列预测。
4. 跑通 TimesFM 的单序列预测。

验收：

- 输入一条 AAPL log price。
- 输出未来 20 步预测。
- 画出真实值和预测值。

### 第 2 阶段：数据集构建

目标：

- 得到干净、固定、可复现的数据。

任务：

1. 下载 Monash Bitcoin。
2. 下载股票和加密货币 daily adjusted close。
3. 保存原始 CSV。
4. 生成 processed 数据：
   - log price
   - log return
   - realized volatility
5. 写数据说明：
   - 股票列表
   - 时间范围
   - 缺失值处理
   - train/valid/test split

验收：

- `data/raw/` 中有原始数据。
- `data/processed/` 中有统一格式 parquet/csv。
- 每条序列有 asset_id、date、target。

### 第 3 阶段：实现 rolling evaluation

目标：

- 建立统一评估框架。

任务：

1. 输入任意模型预测函数。
2. 按 context/horizon/step 生成滚动窗口。
3. 计算 MAE、RMSE、MASE、DA。
4. 保存每次预测结果。

验收：

- Random Walk baseline 可跑完整测试集。
- 输出每个 asset、每个 horizon 的指标表。

### 第 4 阶段：zero-shot 对比

目标：

- 得到 TSFM 在金融数据上的基本表现。

任务：

1. 跑 Chronos-tiny。
2. 跑 Chronos-small。
3. 跑 TimesFM 2.5。
4. 可选：跑 Moirai-small。
5. 与 baseline 比较。

验收：

- 生成总表：
  - model
  - dataset
  - horizon
  - MAE
  - RMSE
  - MASE
  - DA
- 生成至少 3 张预测可视化图。

### 第 5 阶段：LoRA 微调

目标：

- 判断金融域适配是否有效。

任务：

1. 选择一个模型：TimesFM 2.5 或 Chronos-small。
2. 构建训练样本：
   - context window
   - prediction window
   - target transform
3. 使用 2015-2021 数据微调。
4. 使用 2022 validation 选择 checkpoint。
5. 在 2023-2025 test 上评估。
6. 比较：
   - zero-shot
   - LoRA fine-tuned
   - Random Walk / ARIMA / GARCH

验收：

- 微调曲线。
- zero-shot vs fine-tuned 对比表。
- seen assets 和 unseen assets 的结果分开报告。

### 第 6 阶段：写报告

推荐报告结构：

1. Introduction
2. Related Work
3. Dataset and Benchmark
4. Methods
5. Experimental Setup
6. Results
7. Analysis and Discussion
8. Conclusion

重点不是宣称“预测股价很准”，而是解释：

- 哪些任务 TSFM 有用。
- 哪些任务 TSFM 不稳定。
- 金融域微调是否必要。
- 金融时间序列和通用时间序列 benchmark 的差异是什么。

## 11. 建议代码结构

```text
project/
  data/
    raw/
    processed/
  notebooks/
    01_data_exploration.ipynb
    02_single_series_demo.ipynb
    03_results_analysis.ipynb
  src/
    data/
      download_finance.py
      preprocess.py
      load_monash.py
    models/
      naive.py
      arima.py
      chronos_model.py
      timesfm_model.py
      moirai_model.py
    evaluation/
      rolling.py
      metrics.py
    finetune/
      train_lora_timesfm.py
  results/
    forecasts/
    metrics/
    figures/
  report/
    paper.md
```

## 12. 前人工作整理

### 12.1 通用 TSFM

Chronos: Learning the Language of Time Series

- arXiv: 2403.07815。
- 核心思想：把数值时间序列缩放、量化成 token，再用 T5 架构做概率预测。
- 与本项目关系：适合作为轻量 zero-shot baseline，尤其是 tiny/small checkpoint。

TimesFM: A decoder-only foundation model for time-series forecasting

- arXiv: 2310.10688。
- 核心思想：decoder-only patched attention 模型，在多种历史长度、预测长度、频率下做 zero-shot forecasting。
- 与本项目关系：适合与 Chronos 对比；当前 TimesFM 2.5 200M 还有 LoRA fine-tuning 示例，适合做领域适配实验。

Moirai: Unified Training of Universal Time Series Forecasting Transformers

- arXiv: 2402.02592。
- 核心思想：基于 LOTSA 大规模开放时间序列数据训练 universal forecaster，支持多频率、多变量、概率预测。
- 与本项目关系：适合做 multivariate / probabilistic zero-shot 对比。

Monash Time Series Forecasting Repository

- 包含 30 个数据集和 58 个 dataset variations。
- Bitcoin 是 Economic domain，包含 18 条序列。
- 提供 MASE、sMAPE、MAE、RMSE 等指标和传统/深度模型 baseline。
- 与本项目关系：可作为公开 benchmark 锚点。

GIFT-Eval

- 新一代通用时间序列模型评估 benchmark。
- 与本项目关系：可以借鉴其统一 zero-shot/full-shot 评估思想，但不建议完整复现，工作量较大。

### 12.2 TSFM 在金融领域的前人工作

Time Series Foundation Models for Multivariate Financial Time Series Forecasting, 2025

- arXiv: 2507.07296。
- 评估了 TTM 和 Chronos 在多个金融任务上的表现，包括美国 10 年期国债收益率变化、EUR/USD volatility、equity spread prediction。
- 重要结论：TSFM 在低数据量场景有样本效率优势，但传统专门模型在部分任务上仍然可以匹配或超过 TSFM。
- 对你的启发：
  - 不要只看 zero-shot。
  - 要比较 fine-tuning。
  - 要保留传统金融 baseline。

Foundation Time-Series AI Model for Realized Volatility Forecasting, 2025

- arXiv: 2505.11163。
- 研究 TimesFM 在 realized volatility forecasting 上的效果。
- 先测 zero-shot，再做 incremental fine-tuning，并与传统计量模型比较。
- 重要结论：zero-shot 可作为 baseline，但面向金融收益率数据的持续微调对捕捉波动模式很关键。
- 对你的启发：
  - volatility forecasting 是比直接预测收益率更合理的金融任务。
  - 可以把 LoRA / incremental fine-tuning 作为主要创新点。

Re(Visiting) Time Series Foundation Models in Finance, 2025

- arXiv: 2511.18578。
- 大规模研究 TSFM 在全球金融市场日度超额收益上的 zero-shot、fine-tuning 和从零预训练。
- 重要结论：通用 off-the-shelf TSFM 在金融 zero-shot / fine-tuning 中表现有限；金融域预训练或更强领域适配更重要。
- 对你的启发：
  - 如果你的 zero-shot 结果不强，这是有前人依据的。
  - 你的项目可以聚焦于“通用 TSFM 是否需要金融域适配”。
  - 报告中应强调金融序列的 noisy、non-stationary、low signal-to-noise 特点。

FinCast: A Foundation Model for Financial Time-Series Forecasting, 2025

- arXiv: 2508.19609。
- 专门面向金融时间序列的大规模基础模型，覆盖股票、商品、期货等多金融域和不同时间分辨率。
- 重要结论：金融专用 foundation model 的 zero-shot 表现更有潜力。
- 对你的启发：
  - 你不需要重做 FinCast。
  - 但可以把它作为动机：通用 TSFM 不一定适配金融，金融域数据/任务需要特殊处理。

Kronos: A Foundation Model for the Language of Financial Markets, 2025

- arXiv: 2508.02739。
- 面向金融 K-line/candlestick 数据，设计专门 tokenizer，并用大规模多市场 K-line 数据自回归预训练。
- 覆盖价格预测、波动率预测和合成 K-line 生成等任务。
- 对你的启发：
  - 金融市场数据不是普通单变量时间序列，OHLCV/K-line 结构可以被专门 token 化。
  - 如果你想做进阶版，可以从 adjusted close 扩展到 OHLCV 多变量输入。

## 13. 你的项目和前人工作的差异点

你的项目不需要重新训练一个金融基础模型，而是做一个更适合课程大作业的缩小版：

```text
前人工作：大规模金融数据 + 大模型/预训练 + 多任务
你的项目：公开小数据 + 通用 TSFM + zero-shot + LoRA 微调 + 严格 benchmark
```

可以把创新点写成：

1. 构建了股票和加密货币的统一 rolling benchmark。
2. 比较通用 TSFM 在金融价格、收益率、波动率任务上的迁移能力。
3. 评估 LoRA 金融域适配对 zero-shot TSFM 的提升。
4. 分析 seen assets 与 unseen assets 的泛化差异。

## 14. 主要风险与应对

### 风险 1：TSFM 打不过 Random Walk

这是正常风险。应对方式：

- 把结论转向“金融域 zero-shot 迁移有限”。
- 加入 volatility 预测任务。
- 加入 LoRA 微调。
- 报告中引用金融 TSFM 前人工作的类似发现。

### 风险 2：LoRA 微调跑不动

应对方式：

- 只微调 tiny/small。
- 减少股票数量。
- 减小 context length，例如 252。
- 只做 1 个 horizon。
- 如果仍然跑不动，把 LoRA 改成 optional，并把 zero-shot benchmark 做扎实。

### 风险 3：数据泄漏

应对方式：

- scaler 只在训练/历史窗口上 fit。
- rolling evaluation 中每个预测点只能看过去。
- 不使用未来调整后的标签或未来窗口统计量作为输入。
- 股票池固定，避免事后挑选表现好的股票。

### 风险 4：金融数据太少

应对方式：

- 增加股票数量。
- 使用滑动窗口产生训练样本。
- 加入 ETF，例如 SPY、QQQ、DIA、IWM。
- 加入 crypto。

## 15. 最建议的最终方案

如果只能选一个合理难度版本，我建议这样做：

题目：

**通用时间序列基础模型在金融预测中的零样本能力与 LoRA 领域适配**

数据：

- Monash Bitcoin。
- 20 只美股。
- BTC-USD、ETH-USD。

模型：

- Chronos-tiny。
- Chronos-small。
- TimesFM 2.5 200M。
- LoRA 微调 TimesFM 或 Chronos-small 二选一。

任务：

- log price forecasting。
- return direction forecasting。
- realized volatility forecasting 作为加分。

指标：

- MAE。
- RMSE。
- MASE。
- Directional Accuracy。

baseline：

- Random Walk。
- Zero Return。
- ARIMA。
- GARCH，如果做 volatility。

最终报告结论可以围绕：

```text
通用 TSFM 在金融价格序列上可以产生合理预测，但 zero-shot 很难稳定击败强 naive baseline；
金融域微调在部分 horizon 或 volatility 任务上更有希望；
金融时间序列的低信噪比和非平稳性使得领域适配比直接套用通用 TSFM 更关键。
```

## 16. 参考资料

- Chronos paper: https://arxiv.org/abs/2403.07815
- Chronos GitHub: https://github.com/amazon-science/chronos-forecasting
- Chronos tiny checkpoint: https://huggingface.co/amazon/chronos-t5-tiny
- Chronos small checkpoint: https://huggingface.co/amazon/chronos-t5-small
- TimesFM paper: https://arxiv.org/abs/2310.10688
- TimesFM GitHub: https://github.com/google-research/timesfm
- Moirai paper: https://arxiv.org/abs/2402.02592
- Moirai blog: https://www.salesforce.com/blog/moirai
- Moirai small checkpoint: https://huggingface.co/Salesforce/moirai-1.0-R-small
- Monash Time Series Forecasting Repository: https://forecastingdata.org/
- GIFT-Eval: https://www.salesforce.com/blog/gift-eval-time-series-benchmark/
- Time Series Foundation Models for Multivariate Financial Time Series Forecasting: https://arxiv.org/abs/2507.07296
- Foundation Time-Series AI Model for Realized Volatility Forecasting: https://arxiv.org/abs/2505.11163
- Re(Visiting) Time Series Foundation Models in Finance: https://arxiv.org/abs/2511.18578
- FinCast: A Foundation Model for Financial Time-Series Forecasting: https://arxiv.org/abs/2508.19609
- Kronos: A Foundation Model for the Language of Financial Markets: https://arxiv.org/abs/2508.02739
