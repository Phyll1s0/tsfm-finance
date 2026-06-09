# 金融 TSFM 机器学习大作业执行方案

## 1. 最终题目

中文题目：

**通用时间序列基础模型在金融时间序列预测中的零样本迁移与信号阈值评估**

升级版中文题目：

**有限算力下金融专用轻量时间序列模型的预训练与横截面信号评估**

英文题目：

**Zero-shot Transfer of Time Series Foundation Models to Financial Forecasting with Threshold-conditioned Signal Evaluation**

升级版英文题目：

**Resource-efficient Financial Time-Series Pretraining with Rank-aware Signal Evaluation**

这个题目比“用大模型预测股票”更稳，因为它强调机器学习中的迁移能力、基准评估和预测信号可靠性，而不是承诺真实交易盈利。

如果课程要求必须有“自己训练的模型”和“自己的创新点”，建议采用升级版题目。详细调研和实现路线见：

```text
有限算力金融专用TSFM调研与方案.md
```

## 2. 核心研究问题

本文围绕三个问题展开：

1. 通用时间序列基础模型 Chronos 在股票和加密货币日频数据上是否能 zero-shot 迁移？
2. 它相对于金融中很强的朴素 baseline，例如 random walk 和 zero return，有没有稳定改善？
3. 当模型预测的未来收益幅度超过某个阈值时，方向预测成功率是否更高？

第三个问题对应你的想法：不是每一天都做预测决策，而是只在模型“更有把握”时评价信号。

## 3. 数据集设计

### 3.1 当前已跑通数据

当前仓库中已有：

```text
AAPL
NVDA
BTC-USD
```

时间范围大约为：

```text
2024-07 到 2026-04
```

这适合作为 smoke test 和第一版小实验，但不足以作为最终报告主实验。

### 3.2 推荐正式数据

正式实验建议扩展为：

```text
AAPL, MSFT, NVDA, GOOGL, AMZN,
META, TSLA, JPM, XOM, UNH,
BTC-USD, ETH-USD
```

推荐时间范围：

```text
2018-01-01 到最新可下载日期
```

如果时间允许，再扩展到 20 只美股。

## 4. 预测任务

### 4.1 价格水平预测

目标变量：

```text
log_close_t = log(close_t)
```

用途：

- 与 Chronos/TimesFM 论文中的单变量 forecasting 设定最接近。
- random walk baseline 很自然。
- MAE、RMSE、MASE 解释清楚。

### 4.2 收益率方向预测

目标变量：

```text
log_return_t = log(close_t / close_{t-1})
```

用途：

- 更贴近金融预测问题。
- 可以评价方向正确率。
- 可以做阈值信号评估。

注意：收益率信噪比很低，模型预测接近 0 是正常现象，不应只用 RMSE 判断项目失败。

## 5. 模型与 baseline

### 5.1 主模型

第一阶段使用：

```text
amazon/chronos-t5-tiny
```

正式表格可以尝试：

```text
amazon/chronos-t5-small
```

### 5.2 baseline

对 `log_close` / `close`：

```text
random_walk
```

对 `log_return`：

```text
zero_return
historical_mean_return
```

原因：

- 金融收益率中 zero return 是非常强的 baseline。
- random walk 对价格水平很强，但不适合作为收益率目标的唯一 baseline。

## 6. Rolling-origin Evaluation

所有模型使用同一套滚动窗口：

```text
context_length = 252 或 512
horizon = 1, 5, 20
step = 5 或 20
```

每个窗口：

1. 用过去 context window 作为输入。
2. 预测未来 horizon。
3. 记录预测误差和最终 horizon return。
4. 向前滚动。

这样避免只选某一天预测造成偶然性。

## 7. 评价指标

### 7.1 误差指标

用于价格水平和收益率序列本身：

```text
MAE
RMSE
MASE
```

### 7.2 方向指标

对最终 horizon 的累计收益：

```text
directional_accuracy = sign(pred_return) == sign(true_return)
```

### 7.3 阈值信号指标

只在模型预测幅度足够大时评价：

```text
abs(pred_return) >= threshold
```

报告：

```text
coverage: 触发信号比例
success_rate: 信号方向成功率
avg_strategy_return: 按预测方向做多/做空后的平均收益
long_success_rate
short_success_rate
```

这个指标可以回答：

```text
模型预测幅度越大，信号是否更可靠？
```

### 7.4 Kronos 风格横截面指标：RankIC

Kronos 论文不是只看单条序列的 RMSE，也强调金融场景里的横截面排序能力。也就是说，在同一个预测时点，如果模型认为某些资产未来收益更高，它是否真的能把未来收益更高的资产排在前面。

本文加入：

```text
RankIC = corr(rank(pred_return), rank(true_return))
```

并报告：

```text
mean_rank_ic
median_rank_ic
positive_rank_ic_rate
rank_ic_ir
mean_long_short_spread
```

实现脚本：

```bash
conda run -n ml-py312 python scripts/summarize_rank_ic.py \
  --directions results/metrics/yfinance_log_return_h5_directions.csv \
  --exclude-symbols BTC-USD ETH-USD \
  --group-by auto \
  --min-assets 5 \
  --long-short-fraction 0.2
```

这里建议 stock-only 计算 RankIC，因为美股交易日历一致；BTC/ETH 是自然日交易，适合单独做 crypto universe 或方向评估。

## 8. 当前仓库新增脚本

### 8.1 Chronos rolling eval

脚本：

```bash
scripts/run_yfinance_chronos_eval.py
```

现在支持：

```text
close
log_close
log_return
```

### 8.2 阈值信号评估

脚本：

```bash
scripts/summarize_signal_thresholds.py
```

示例：

```bash
conda run -n ml-py312 python scripts/summarize_signal_thresholds.py \
  --directions results/metrics/yfinance_log_close_h5_directions.csv \
  --thresholds 0 0.0025 0.005 0.01 0.02
```

### 8.3 横截面 RankIC 评估

脚本：

```bash
scripts/summarize_rank_ic.py
```

用途：

```text
把每个 rolling window 内不同资产的 pred_return 和 true_return 做横截面 rank correlation。
```

这一步是根据 Kronos 论文补上的金融专用评价，不要求先跑官方 Kronos 模型，现有 Chronos 结果也可以直接分析。

### 8.4 官方 Kronos OHLCV 入口

脚本：

```bash
scripts/run_yfinance_kronos_eval.py
```

用途：

```text
使用官方 KronosPredictor 读取 yfinance OHLCV 数据，输出与 Chronos 脚本一致的 forecasts / metrics / directions。
```

准备方式：

```bash
git clone https://github.com/shiyu-coder/Kronos external/Kronos
conda run -n ml-py312 pip install -r external/Kronos/requirements.txt
```

运行示例：

```bash
conda run -n ml-py312 python scripts/run_yfinance_kronos_eval.py \
  --symbols AAPL MSFT NVDA GOOGL AMZN META TSLA JPM XOM UNH \
  --model NeoQuasar/Kronos-mini \
  --tokenizer NeoQuasar/Kronos-Tokenizer-2k \
  --target log_return \
  --context-length 253 \
  --prediction-length 5 \
  --step 120 \
  --max-windows 4 \
  --device cpu \
  --sample-count 1 \
  --local-files-only \
  --output-prefix yfinance_kronos_stock_log_return_h5
```

注意：当 Chronos 使用 `log_return` 且 `context_length=252` 时，它的 252 个收益率实际对应 253 个 close 观测。因此 Kronos 为了对齐同一个预测起点，OHLCV context 建议设为 `253`。

这会把项目从“通用 TSFM zero-shot 是否有效”升级为：

```text
通用 TSFM Chronos vs 金融专用 TSFM Kronos
```

其中 Chronos 输入单变量 close/log_return，Kronos 输入多变量 OHLCV/K-line。

## 9. 下一轮实验命令

### 9.1 价格水平任务

```bash
conda run -n ml-py312 python scripts/run_yfinance_chronos_eval.py \
  --symbols AAPL NVDA BTC-USD \
  --target log_close \
  --context-length 252 \
  --prediction-length 5 \
  --step 20 \
  --max-windows 10 \
  --num-samples 20 \
  --device cpu \
  --local-files-only
```

### 9.2 收益率任务

```bash
conda run -n ml-py312 python scripts/run_yfinance_chronos_eval.py \
  --symbols AAPL NVDA BTC-USD \
  --target log_return \
  --context-length 252 \
  --prediction-length 5 \
  --step 20 \
  --max-windows 10 \
  --num-samples 20 \
  --device cpu \
  --local-files-only
```

### 9.3 阈值评估

```bash
conda run -n ml-py312 python scripts/summarize_signal_thresholds.py \
  --directions results/metrics/yfinance_log_return_h5_directions.csv \
  --thresholds 0 0.0025 0.005 0.01 0.02
```

## 10. 报告结构

1. Introduction
   - TSFM 背景
   - 金融时间序列预测难点
   - 本文问题定义

2. Related Work
   - Chronos
   - TimesFM
   - 金融 TSFM / Kronos / FinCast

3. Method
   - 数据集
   - rolling-origin evaluation
   - Chronos zero-shot inference
   - Kronos OHLCV inference
   - baseline
   - threshold-conditioned signal evaluation
   - RankIC cross-sectional evaluation

4. Experiments
   - log_close 预测结果
   - log_return 预测结果
   - threshold success rate
   - stock-only RankIC
   - Kronos OHLCV 对比

5. Discussion
   - 通用 TSFM 对金融数据的迁移限制
   - random walk / zero return baseline 为什么强
   - 阈值信号是否有意义

6. Conclusion
   - 当前发现
   - 后续可做 LoRA fine-tuning 或金融专用模型 Kronos 对比

## 11. 最近三步任务

当前已完成：

1. 扩展 yfinance 数据到 10 只美股 + 2 个加密货币，时间从 2018-01-01 到 2026-05-15。
2. 跑通 `log_close` 与 `log_return` 两套 rolling evaluation。
3. 生成阈值信号表。
4. 增加 Kronos 风格 RankIC 指标。
5. 增加官方 Kronos OHLCV 评估入口。
6. 拉取官方 Kronos 仓库，并跑通 `NeoQuasar/Kronos-mini` 的 stock-only OHLCV 小实验。

下一步建议：

1. 若算力允许，把 `NeoQuasar/Kronos-mini` 升级为 `NeoQuasar/Kronos-small`，并保持同样的 rolling 设置。
2. 把 Chronos 与 Kronos 的 `summary.csv`、`directions_thresholds.csv`、`stock_rankic_summary.csv` 合成最终表格。
3. 增加 `horizon = 1, 20`，形成短期/中期对比。

## 12. 当前可写进报告的初步发现

在 `log_return, horizon=5`，资产池为 10 只美股、每个资产 4 个 rolling window 的初步实验中：

```text
Chronos-t5-tiny MAE = 0.015300
zero_return MAE = 0.015741
historical_mean_return MAE = 0.015731
Kronos-mini MAE = 0.019616

Chronos-t5-tiny directional_accuracy = 0.700000
Kronos-mini directional_accuracy = 0.550000
```

Chronos 阈值信号结果显示：

```text
threshold = 0      -> coverage = 1.0000, success_rate = 0.7000
threshold = 0.005  -> coverage = 0.8000, success_rate = 0.7188
threshold = 0.020  -> coverage = 0.1500, success_rate = 0.5000
```

Kronos-mini 阈值信号结果显示：

```text
threshold = 0      -> coverage = 1.0000, success_rate = 0.5500
threshold = 0.010  -> coverage = 0.8000, success_rate = 0.6250
threshold = 0.020  -> coverage = 0.6750, success_rate = 0.7037
```

这说明当前小样本下，Chronos 的整体方向正确率更高；但 Kronos-mini 的高幅度信号在较高阈值下方向成功率上升更明显。

stock-only RankIC 结果显示：

```text
Chronos-t5-tiny mean_rank_ic = 0.106061
historical_mean_return mean_rank_ic = 0.133333
Kronos-mini mean_rank_ic = 0.163636
zero_return 无有效 RankIC，因为所有预测收益相同
```

可以形成一个比较稳的讨论点：

```text
Chronos-t5-tiny 在该小样本下有更好的误差和方向指标；
Kronos-mini 虽然点预测误差更大，但 RankIC 更高，说明其 OHLCV/K-line 表示可能更适合横截面排序。
这正好支撑本文主线：通用 TSFM 和金融专用 TSFM 不能只用单一 RMSE 判断，需要同时比较误差、方向、阈值信号和 RankIC。
```
