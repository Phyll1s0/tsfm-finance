# 有限算力金融专用 TSFM 调研与方案

更新时间：2026-05-15

## 1. 我们的新目标

原来的目标偏向：

```text
通用 TSFM / Kronos 在金融预测上的 zero-shot 对比
```

现在可以升级为：

```text
在计算资源有限的情况下，训练一个更专注于金融时间序列的小模型，
使其在金融 benchmark 上超过通用基础模型 baseline，
并在训练策略或模型设计上有自己的创新点。
```

更适合课程大作业的题目可以是：

```text
FinLite-TSFM: A Resource-efficient Financial Time-Series Model with Market-aware Pretraining and Rank-aware Fine-tuning
```

中文题目：

```text
FinLite-TSFM：面向有限算力的金融时间序列轻量预训练模型
```

这个目标很稳，因为它不要求超过 Kronos/Kronos-base 这类大规模金融基础模型，而是要求：

1. 比通用 TSFM zero-shot 更适合金融任务。
2. 比 naive baseline 有更清楚的金融信号价值。
3. 有可以解释的金融归纳偏置和训练创新。

## 2. 相关工作地图

### 2.1 通用时间序列基础模型

#### Chronos

Chronos 把数值时间序列缩放、量化成离散 token，再用 T5 系列模型做概率预测。它的价值是提供了一个强通用 baseline：如果我们的金融专用小模型能在金融 benchmark 上超过 Chronos zero-shot，就能说明金融域适配是有意义的。

对我们项目的用法：

```text
baseline: amazon/chronos-t5-tiny
optional stronger baseline: amazon/chronos-t5-small
输入: close / log_close / log_return 单变量
```

参考来源：[Chronos arXiv](https://arxiv.org/abs/2403.07815)

#### TimesFM

TimesFM 是 decoder-only patched time-series foundation model，强调大规模真实 + 合成数据预训练，在 zero-shot 场景下接近 supervised 模型表现。对我们最重要的启发不是模型大小，而是：

```text
patching + synthetic data + context/horizon flexible training
```

这三点都能借鉴到有限算力方案。

参考来源：[TimesFM arXiv](https://arxiv.org/abs/2310.10688)

#### Tiny Time Mixers / TTM

TTM 对我们的启发最大。它不是追求超大 Transformer，而是用轻量 TSMixer 架构、adaptive patching、多分辨率采样和 prefix tuning 做小模型预训练。论文强调模型从约 1M 参数起步，并且适合 CPU-only 或资源受限环境。

对我们项目的直接启发：

```text
不要从 100M+ Transformer 起步；
用 0.5M 到 3M 参数的 TSMixer/PatchTST 类模型；
把创新放在金融特征、金融预训练任务和 rank-aware loss 上。
```

参考来源：[TTM arXiv](https://arxiv.org/abs/2401.03955)

### 2.2 金融专用基础模型

#### Kronos

Kronos 是当前最相关的金融 K-line 基础模型工作。它把 OHLCV/K-line 离散成金融 token，用自回归 Transformer 预测未来 K-line。论文报告了 price forecasting RankIC、volatility forecasting MAE、synthetic K-line fidelity 等任务。

对我们项目的启发：

```text
金融数据不应只喂 close；
OHLCV/K-line 本身是金融归纳偏置；
评价指标不能只看 MAE/RMSE，还要看 RankIC、volatility、signal/backtest。
```

我们已经把官方 Kronos 仓库接入到本项目，并跑通了 `NeoQuasar/Kronos-mini`。

参考来源：[Kronos arXiv](https://arxiv.org/abs/2508.02739)，[Kronos GitHub](https://github.com/shiyu-coder/Kronos)

#### FinCast

FinCast 强调金融时间序列存在 temporal non-stationarity、multi-domain diversity 和多时间分辨率差异，因此需要金融专用 foundation model。它对我们的论证很有用：通用模型未必适合金融，金融预训练和金融任务设计是合理动机。

参考来源：[FinCast arXiv](https://arxiv.org/abs/2508.19609)

#### LENS

LENS 的核心论点是金融系统有强随机性和低信噪比，通用预训练方式会失效，因此需要更适合金融噪声结构的 embedding / architecture。它对我们的小模型设计很有启发：不用追求大模型，可以在输入表示和噪声鲁棒性上做创新。

参考来源：[LENS arXiv](https://arxiv.org/abs/2408.10111)

### 2.3 金融 TSFM 经验性评估

两篇评估类工作对我们的报告很关键：

1. `Time Series Foundation Models for Multivariate Financial Time Series Forecasting`
2. `Re(Visiting) Time Series Foundation Models in Finance`

前者显示 TTM/Chronos 在金融任务中有一定迁移价值，尤其在有限数据下预训练模型更省数据；但专业模型仍可能匹配或超过 TSFM。

后者更直接：off-the-shelf 通用 TSFM 在金融 zero-shot / fine-tuning 中表现不稳定，而从金融数据上重新预训练的小模型可以带来预测和经济收益改善。它还指出数据规模、合成数据增强和超参调优都重要。

这正好支持我们的目标：

```text
不做大规模 SOTA；
做金融域小规模预训练 + 任务特化 fine-tuning；
目标是超过通用 foundation baseline。
```

参考来源：

- [Multivariate Financial TSFM arXiv](https://arxiv.org/abs/2507.07296)
- [Re(Visiting) TSFM in Finance arXiv](https://arxiv.org/abs/2511.18578)

## 3. Benchmark 选择

### 3.1 主 benchmark：yfinance stock-only daily OHLCV

这是最适合我们当前进度的主 benchmark。

优点：

```text
数据已经下载；
OHLCV 完整；
可以扩展资产池；
训练、验证、测试切分容易控制；
可以跑 Chronos、Kronos、我们自己的小模型。
```

建议正式版本：

```text
资产池: 50 只美股，优先 S&P 500 / Nasdaq 大中盘
时间: 2010-01-01 到 2026-05-15
频率: daily
任务: horizon = 1, 5, 20
```

当前仓库已经有小版本：

```text
10 只美股 + 2 个加密货币
2018-01-01 到 2026-05-15
```

建议正式报告先用 stock-only，因为 RankIC 需要同交易日横截面。BTC/ETH 可以作为跨市场泛化附录。

### 3.2 标准金融 benchmark：Qlib Alpha158 / Alpha360

Qlib 是更像“正规量化研究”的 benchmark。它支持 Alpha158、Alpha360 数据配置，也有 IC/RankIC、portfolio/backtest 工作流。

优点：

```text
金融机器学习味道更正；
适合报告里写 benchmark validity；
RankIC / ICIR / long-short portfolio 都有行业标准意义。
```

缺点：

```text
环境和数据准备更重；
课程项目时间有限时，可能拖慢实现。
```

建议：

```text
主实验仍用 yfinance；
Qlib 作为增强版 benchmark 或 future work；
如果时间够，再接 Qlib Alpha158。
```

参考来源：[Microsoft Qlib GitHub](https://github.com/microsoft/qlib)

### 3.3 Monash Bitcoin

Monash Forecasting Repository 有 Bitcoin 经济类数据集，并且是很多 TSFM 论文会使用的通用 forecasting benchmark。

优点：

```text
标准化；
适合和通用 TSFM 论文叙事连接；
仓库中已经下载了 Monash Bitcoin 数据。
```

缺点：

```text
偏单变量 forecasting；
不适合展示 OHLCV 金融模型创新；
不能很好评价横截面 RankIC。
```

建议：

```text
作为 sanity check；
不要作为最终主 benchmark。
```

参考来源：[Monash Forecasting Repository](https://forecastingdata.org/)，[Monash Archive arXiv](https://arxiv.org/abs/2105.06643)

### 3.4 FI-2010 / LOB benchmark

FI-2010 是限价订单簿 benchmark，适合高频 mid-price movement prediction。

优点：

```text
金融机器学习很标准；
有 DeepLOB / TransLOB 等强 baseline。
```

缺点：

```text
数据结构和 daily OHLCV 完全不同；
实现成本高；
偏高频微观结构，不适合我们现在已有代码。
```

建议：

```text
不作为本项目主线。
```

## 4. 我们的模型方案：FinLite-TSFM

### 4.1 核心想法

我们不训练大模型，而训练一个“小而金融化”的模型：

```text
FinLite-TSFM = 金融特征表示 + 轻量 backbone + 自监督预训练 + rank-aware fine-tuning
```

目标不是超过 Kronos-base，而是超过：

```text
Chronos zero-shot
Kronos-mini zero-shot
random walk / zero return
historical mean return
普通监督 PatchTST/MLP baseline
```

### 4.2 输入表示创新：Market-aware OHLCV features

不要直接用原始 open/high/low/close/volume。我们使用更稳定的金融特征：

```text
r_close = log(close_t / close_{t-1})
r_open  = log(open_t / close_{t-1})
r_high  = log(high_t / close_{t-1})
r_low   = log(low_t / close_{t-1})
body    = log(close_t / open_t)
range   = log(high_t / low_t)
upper_shadow = log(high_t / max(open_t, close_t))
lower_shadow = log(min(open_t, close_t) / low_t)
volume_z = rolling_zscore(log1p(volume))
rv_5 / rv_20 = rolling realized volatility
```

再加入市场相对特征：

```text
market_return = 同日资产池平均收益或 SPY/QQQ return
excess_return = asset_return - market_return
```

这就是第一个创新点：

```text
把金融 K-line 归一化为“形态 + 相对市场状态”，减少价格尺度和市场整体涨跌带来的噪声。
```

### 4.3 Backbone 选择

推荐优先顺序：

#### 方案 A：TSMixer / TTM-inspired

最推荐。原因：

```text
参数少；
训练快；
适合多变量输入；
和 TTM 相关工作自然衔接；
课程项目可控。
```

结构：

```text
Input: [batch, context, features]
Patch embedding
Temporal mixing MLP
Feature/channel mixing MLP
Residual + LayerNorm
Prediction heads
```

参数量控制：

```text
0.3M - 2M
```

#### 方案 B：PatchTST-small

也可行。优点是时间序列论文接受度高；缺点是 Transformer 比 MLP-mixer 更吃算力。

#### 方案 C：iTransformer-small

适合多变量相关性，但对横截面资产建模未必自然。可以作为 ablation 或 future work。

### 4.4 训练任务创新：三阶段训练

#### Stage 1: Financial self-supervised pretraining

在所有资产的历史窗口上做自监督，不需要标签以外的数据。

任务 1：masked patch reconstruction

```text
随机 mask 一段 OHLCV-derived feature patch，
模型重构被 mask 的金融特征。
```

任务 2：next-patch prediction

```text
给定过去 context，预测下一段 return / range / volume_z。
```

任务 3：denoising augmentation

```text
对输入收益率加入轻微噪声、随机 drop volume、随机 mask 某些特征；
要求模型恢复稳定表示。
```

对应论文动机：

```text
金融序列低信噪比；
预训练目标不能只记价格路径，需要学稳定结构。
```

#### Stage 2: Supervised multi-task fine-tuning

预测未来 horizon 的：

```text
cum_return_h
direction_h
realized_volatility_h
```

loss：

```text
L_reg = Huber(pred_return, true_return)
L_dir = BCEWithLogits(pred_direction, true_direction)
L_vol = MAE(pred_vol, true_vol)
```

#### Stage 3: Rank-aware fine-tuning

在同一预测日期的资产横截面上加入排序损失：

```text
L_rank = pairwise ranking loss
```

直觉：

```text
金融投资更关心“哪只股票相对更强”，不只是每条序列 RMSE。
```

总 loss：

```text
L = L_reg + lambda_dir * L_dir + lambda_vol * L_vol + lambda_rank * L_rank
```

这就是第二个创新点：

```text
把 forecasting loss 和金融横截面 ranking loss 结合。
```

### 4.5 可选创新：Foundation residual adapter

如果想更贴近“超过基础模型”，可以加一个很聪明但不重的设计：

```text
final_pred = base_model_pred + FinLite_residual
```

其中 `base_model_pred` 可以来自：

```text
Chronos-t5-tiny zero-shot return prediction
Kronos-mini OHLCV prediction implied return
zero_return
```

FinLite 不必从零学所有东西，只学金融数据中 foundation model 没学好的残差。

这可以写成：

```text
Foundation-guided residual adaptation
```

优点：

```text
计算很省；
创新点清楚；
容易证明是否有效：比较 with/without residual adapter。
```

## 5. 实验设计

### 5.1 数据切分

必须用时间切分，不能随机切分：

```text
train: 2010-01-01 到 2020-12-31
val:   2021-01-01 到 2022-12-31
test:  2023-01-01 到 2026-05-15
```

如果只用当前已下载数据：

```text
train: 2018-01-01 到 2021-12-31
val:   2022-01-01 到 2023-12-31
test:  2024-01-01 到 2026-05-15
```

### 5.2 预测任务

主任务：

```text
horizon = 5
target = future cumulative log return
```

扩展任务：

```text
horizon = 1, 20
target = direction / volatility
```

### 5.3 Baseline

必须包含：

```text
zero_return
historical_mean_return
random_walk
Chronos-t5-tiny zero-shot
Kronos-mini zero-shot
```

建议再加：

```text
MLP supervised baseline
TSMixer supervised baseline without pretraining
FinLite with pretraining
FinLite with pretraining + rank loss
FinLite residual adapter
```

### 5.4 指标

预测误差：

```text
MAE
RMSE
MASE
```

方向：

```text
directional_accuracy
balanced_accuracy
F1 for up/down
```

金融横截面：

```text
RankIC
ICIR
positive_rank_ic_rate
long-short spread
top-k hit rate
```

风险/波动率：

```text
realized_volatility MAE
```

### 5.5 关键 ablation

最终报告要有消融，否则“创新点”站不稳：

```text
A0: MLP on raw log_return
A1: TSMixer on financial OHLCV features
A2: A1 + self-supervised pretraining
A3: A2 + multi-task direction/volatility
A4: A3 + rank-aware fine-tuning
A5: A4 + foundation residual adapter
```

目标不是每一步都提升，而是要解释：

```text
哪些金融归纳偏置真的有用？
```

## 6. 当前已有实验对新目标的启发

我们已经跑过：

```text
10 只美股
horizon = 5
Chronos-t5-tiny
Kronos-mini
zero_return / historical_mean_return
```

初步结果：

```text
Chronos-t5-tiny MAE = 0.015300
Kronos-mini MAE = 0.019616
Chronos-t5-tiny directional_accuracy = 0.700000
Kronos-mini directional_accuracy = 0.550000
Chronos-t5-tiny mean_rank_ic = 0.106061
Kronos-mini mean_rank_ic = 0.163636
```

解释：

```text
Chronos 在误差和方向上更好；
Kronos-mini 在横截面 RankIC 上更好；
说明不同模型优势不一样，金融任务不能只看 RMSE。
```

这也给我们自己的模型目标定了一个合理门槛：

```text
FinLite 只要在 test set 上达到：
MAE <= Chronos-t5-tiny
或 RankIC >= Kronos-mini
或 high-threshold signal success 更高
就可以形成课程项目亮点。
```

更理想的目标：

```text
MAE 接近/超过 Chronos；
RankIC 超过 Kronos-mini；
并且训练成本远小于 Kronos/Chronos 大模型。
```

## 7. 推荐实现路线

### Week 1: 数据和 supervised 小模型

1. 扩展 yfinance 到 50 只美股。
2. 构造金融 OHLCV features。
3. 实现 rolling / chronological train-val-test dataset。
4. 实现 MLP baseline 和 TSMixer baseline。

交付：

```text
results/metrics/finlite_supervised_summary.csv
```

### Week 2: 自监督预训练

1. masked patch reconstruction。
2. next-patch prediction。
3. supervised fine-tuning。

交付：

```text
pretrain loss curve
pretraining vs from-scratch comparison
```

### Week 3: Rank-aware fine-tuning 和 residual adapter

1. 加 pairwise rank loss。
2. 加 Chronos/Kronos prediction as base signal。
3. 做 ablation。

交付：

```text
ablation table
RankIC table
threshold signal table
```

### Week 4: 报告和图表

1. 主表：MAE/RMSE/DA/RankIC。
2. 图：不同阈值下 signal success。
3. 图：RankIC over time。
4. 图：long-short cumulative return，可选。

## 8. 最终推荐方案

如果只选一条最可控、最容易成功的路线，我建议：

```text
模型: TSMixer-small
输入: market-aware OHLCV-derived features
预训练: masked patch reconstruction + next patch prediction
微调: return regression + direction classification + pairwise rank loss
对比: Chronos-t5-tiny, Kronos-mini, zero_return, historical_mean_return
主指标: MAE, directional accuracy, RankIC, threshold signal success
```

论文式贡献可以写成三点：

1. We propose a resource-efficient financial time-series model that injects OHLCV candlestick structure and market-relative normalization.
2. We introduce a lightweight financial pretraining strategy combining masked patch reconstruction and next-patch prediction under noisy market augmentations.
3. We optimize the model with rank-aware fine-tuning, aligning forecasting with cross-sectional investment signals rather than only pointwise error.

中文：

1. 提出一个适合有限算力的金融时间序列小模型，引入 K-line 形态特征和市场相对归一化。
2. 设计轻量金融自监督预训练任务，用 masked patch 和 next-patch prediction 学习稳定金融表示。
3. 在微调阶段加入横截面排序损失，使模型优化目标更贴近金融信号评价。

## 9. 风险与规避

风险 1：收益率太噪，MAE 很难超过 zero_return。

规避：

```text
同时报告 RankIC、directional accuracy、threshold success；
不要只押宝 MAE。
```

风险 2：小数据训练模型容易过拟合。

规避：

```text
扩大资产池；
使用时间切分；
加 self-supervised pretraining；
用 early stopping；
报告 out-of-sample test。
```

风险 3：模型创新太像堆 loss。

规避：

```text
用清楚消融证明每个模块的作用；
把主创新凝练成 market-aware representation + rank-aware fine-tuning。
```

风险 4：Kronos-small 太慢。

规避：

```text
Kronos-mini 作为已跑通 baseline；
Kronos-small 作为可选 stronger baseline；
我们的主贡献不依赖跑大模型。
```

## 10. 下一步代码任务

最建议马上做：

1. 新建 `src/tsfm_finance/data/features.py`：生成 market-aware OHLCV features。
2. 新建 `src/tsfm_finance/models/finlite.py`：实现 TSMixer-small。
3. 新建 `scripts/train_finlite_supervised.py`：先跑 supervised baseline。
4. 新建 `scripts/train_finlite_pretrain.py`：再加入 masked patch pretraining。
5. 新建 `scripts/evaluate_finlite.py`：输出和 Chronos/Kronos 相同格式的 metrics/directions/rankic。

第一版不用追求完美，目标是：

```text
让 FinLite supervised 跑通，并和 Chronos/Kronos-mini 放进同一张表。
```
