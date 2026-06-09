# 论文 Benchmark 对齐路线

更新时间：2026-06-05

## 0. 核心结论

我们后续不能再把所有结果混成一个“模型强弱表”。三篇论文的 benchmark 其实回答的是三类问题：

| 论文 | 原始 benchmark 主要问题 | 主指标 | 和我们项目的关系 |
|---|---|---|---|
| TimesFM | 一个通用 TSFM 能不能 zero-shot 做单变量/多领域预测 | scaled MAE / MAE | 用来做通用 forecasting baseline，不适合直接评价股票横截面排序 |
| Chronos | 把时间序列离散成 token 后，概率预测是否更强 | WQL / MASE | 用来补 probabilistic benchmark 和 return-bin CE 思路 |
| Kronos | 金融 K-line foundation model 是否能做价格、收益、波动、生成和回测 | IC / RankIC / MAE / R2 / AER / IR | 是我们金融方向最应该靠拢的 benchmark |

正式报告中的比较规则：

```text
Card A 只比较 forecasting 误差。
Card B/C 只比较金融横截面 RankIC / IC。
Card D 只比较交易成本、换手、回撤、风险约束。
不能把 MAE、RankIC、净收益混成一个总分来声称超过某篇论文。
```

## 1. TimesFM 的 benchmark 是什么

论文：A decoder-only foundation model for time-series forecasting  
链接：https://arxiv.org/html/2310.10688

TimesFM 的主评估是 zero-shot forecasting，分成三组公开数据：

| benchmark | 数据 | 预测设置 | 指标 | 主要 baseline |
|---|---|---|---|---|
| Monash Archive | 论文从 Monash 30 个数据集中筛掉 missing value，保留 18 个数据集 | 使用官方/常用 test split | MAE，再按 naive last-value baseline 缩放，聚合用 geometric mean | ETS、ARIMA、CatBoost、DeepAR、WaveNet、N-BEATS、llmtime |
| Darts | 8 个单变量数据集 | Darts 官方任务 | scaled MAE / MAE | ARIMA、TCN、N-HiTS、N-BEATS、llmtime |
| Informer / ETT | ETTm1、ETTm2、ETTh1、ETTh2 | context=512，horizon=96/192，共 8 个任务 | 平均 MAE | PatchTST、FEDformer 等长周期 forecasting 模型 |

对我们项目的启发：

1. 我们已经做了 Card A Monash Bitcoin，这就是 TimesFM/Chronos 风格的通用 forecasting benchmark。
2. Card A 不能拿来证明股票排序强，只能证明“通用 TSFM baseline 有多强/我们的金融任务边界在哪里”。
3. 如果继续靠拢 TimesFM，应新增 ETT 小 benchmark 或至少保留 Monash Bitcoin 的同窗口 common-window 比较。

## 2. Chronos 的 benchmark 是什么

论文：Chronos: Learning the Language of Time Series  
链接：https://arxiv.org/html/2403.07815

Chronos 的核心评估不是单点 MAE，而是概率预测 + 点预测的双指标：

| benchmark | 数据 | 预测设置 | 指标 | 主要 baseline |
|---|---|---|---|---|
| Benchmark I | 15 个 in-domain 数据集 | 数据在训练语料域内，但 test window held-out | WQL、MASE，均按 Seasonal Naive 归一化后 geometric mean 聚合 | AutoETS、AutoARIMA、DeepAR、WaveNet、TFT、N-BEATS、N-HiTS、PatchTST、GPT4TS、Moirai、Lag-Llama |
| Benchmark II | 27 个 zero-shot 数据集 | 训练未见数据集 | WQL、MASE，同样归一化聚合 | 同上 |

关键指标：

```text
WQL = weighted quantile loss，用 9 个分位数评价预测分布。
MASE = mean absolute scaled error，用历史 seasonal naive error 缩放点预测误差。
```

对我们项目的启发：

1. P18/P51 里的 return-bin cross entropy 只是借鉴 Chronos 的“离散 token / 概率目标”，还不是完整 Chronos 式 WQL benchmark。
2. 如果要更像 Chronos，下一步应该让模型输出收益分位数或样本路径，在 Card A 或金融收益任务上计算 WQL/coverage。
3. 对老师讲时应说：我们复用了 Chronos 的概率建模思想，但目前主任务仍然是金融排序，不是完整概率 forecasting。

## 3. Kronos 的 benchmark 是什么

论文：Kronos: A Foundation Model for the Language of Financial Markets  
链接：https://arxiv.org/html/2508.02739

Kronos 是最贴近我们项目的金融 benchmark。它不只看价格误差，而是覆盖五类金融任务：

| task | 数据/资产 | 输入 | 指标 | 我们当前覆盖情况 |
|---|---|---|---|---|
| Price Series Forecasting | 多交易所股票、加密货币、外汇等 | OHLC/K-line 多步预测 | IC、RankIC，价格通道 Open/High/Low/Close 平均 | 部分覆盖：我们主要是 close/return RankIC，还缺 OHLC 四通道 price-series IC |
| Return Forecasting | 同上 | 由预测 close path 计算未来收益 | IC、RankIC | 已覆盖较多：P51/P52/P53 的 h1/h5/h20/h30 RankIC |
| Realized Volatility Forecasting | 高频/多频 K-line | 预测 future close path 后计算 realized volatility | MAE、R2 | 基本缺失：我们只做了风险/波动特征，还没有正式 volatility benchmark |
| Synthetic K-line Generation | XSHG、XTAI、crypto、forex | 生成 K-line path | discriminative score、TSTR usefulness | 当前不做主线，可作为 future work |
| Investment Simulation | 中国 A 股 Qlib，CSI300/CSI800 | 多步预测 path 转 expected return signal | AER、IR，含交易成本 | 部分覆盖：P53/P54/P26/P48 有成本、换手、回撤、paper ledger，但还没有 Qlib 标准回测 |

Kronos 的 baseline 分组也很重要：

| baseline group | 例子 | 我们应如何对齐 |
|---|---|---|
| Full-shot TS models | TimeXer、TimesNet、TimeMixer、PatchTST、NSTransformer、DLinear、FEDformer、iTransformer | 至少保留 Ridge/Patch Transformer/P51，后续可补 PatchTST/DLinear 轻量实现 |
| Zero-shot TSFMs | TimeMOE、Moirai、TimesFM、Moment、Chronos | 已跑 TimesFM/Chronos 的 Bitcoin；金融单资产 zero-shot 可作为辅助，不作为主胜负 |
| Econometric volatility | ARCH、GARCH | P56 应补 GARCH/rolling volatility baseline |
| Generative TS models | DiffusionTS、TimeVAE、TimeGAN | 暂不作为本课程主线 |

Kronos 的日频 forecasting 设置里，daily look-back window=40、forecast horizon=12。投资模拟里使用 daily K-line、90 日 look-back、多步价格 path 生成 expected return signal，并在 CSI300/CSI800 上做 top/drop portfolio、交易成本 0.15%。

## 4. 我们项目应升级成的标准 benchmark 矩阵

| card | 名称 | 论文对齐 | 主任务 | 当前状态 | 下一步 |
|---|---|---|---|---|---|
| A1 | Monash Bitcoin Forecasting | TimesFM / Chronos | 单变量 forecasting | 已完成 Chronos-small、TimesFM、random walk common-window 对照 | 保留为通用 TSFM baseline，不追求在这里超过 Chronos |
| A2 | Probabilistic Forecasting | Chronos | WQL / MASE / coverage | 未完成 | 给 return path 或 price path 加 quantile head，先在 Bitcoin 做小样本 |
| B1 | Kronos h12 Same-window | Kronos | final-return RankIC | 已有 personal stocks/ETF h12 对 Kronos-mini/small | 重跑到全 A/更宽股票池，并固定窗口协议 |
| B2 | All-A Return Forecasting | Kronos | h1/h5/h20/h30 RankIC | P51/P52/P53 已大量覆盖 | 用同一日期、同一 universe 汇总 zero-return、Ridge、P51、P52、P53、Kronos-mini/small |
| B3 | OHLC Price-Series Forecasting | Kronos | OHLC 四通道 IC/RankIC | 未完成 | 让 P51/P53 输出 OHLC path 或至少 close path，补 price-series 表 |
| B4 | Realized Volatility | Kronos | volatility MAE / R2 | 未完成 | 用 daily close 的 realized-vol proxy 先补，再考虑高频数据 |
| D1 | Investment Simulation | Kronos | AER / IR / cost / turnover / drawdown | P53/P54 已有 paper ledger，P48 有 rolling cost-aware | 补 Qlib-like top/drop 回测或用我们 all-A 数据实现同规则 |
| D2 | Robustness Audit | Ours | frozen / purged / board-neutral / theme-neutral | 已完成多轮 | 保留为最终答辩严谨性核心 |

## 5. P56 具体推进计划

| 步骤 | 状态 | 内容 | 验收 |
|---|---|---|---|
| P56.1 | done | 明确 TimesFM / Chronos / Kronos 三篇论文原始 benchmark | 本文档 |
| P56.2 | done | 生成 `paper_benchmark_matrix` 汇总表 | `configs/p56_paper_benchmark_matrix.csv` |
| P56.3 | done_mixed | 做 all-A same-date model table | `results/metrics/p56_same_date_return_benchmark_report.md`；已完成同日期比较，但 P52/P53 仍是 sampled probe/cache，不是严格同 universe |
| P56.3b | done_negative | 做 P53 full-universe same-date 复测 | full-test P53 rank ensemble h5=0.067735、h20=0.079889、h30=0.088785，仍低于 Ridge/P51；证明 sampled cache 没有明显虚高，但 P53 不是当前全股票池最强 |
| P56.4 | done_mixed | 补 Kronos-style volatility task | `results/metrics/p56_kronos_style_volatility_benchmark_report.md`；P51 vol head 好过 rolling naive，但输给 Ridge K-line vol baseline，P53 当前无 vol head |
| P56.4b | done_negative | 训练 dedicated Transformer volatility objective | vol-only Transformer 优于旧 P51 辅助 vol head，但 h5/h20/h30 MAE 仍输给 Ridge K-line vol |
| P56.4c | done_positive | 做 volatility residual/calibration | val-linear stack 在 MAE 上小幅超过 Ridge：h5=0.023648、h20=0.041759、h30=0.048575；但 R2 仍低于 Ridge |
| P56.4d | done_positive | 做正则化 volatility calibration audit | 限制 stack alpha>0 后仍保持 MAE 优势，三个 horizon 均选 alpha=0.01 |
| P56.4e | done_mixed | 做 rolling/frozen volatility calibration audit | `results/metrics/p56e_volatility_frozen_slice_audit_report.md`；`val_linear_stack` 平均 MAE lift 为正，h5/h20/h30 半年度胜率为 4/5、3/5、3/5，但 2024H1/2026H1 有失效段 |
| P56.4f | done_negative | 做 regime-aware volatility calibration | `results/metrics/p56f_volatility_regime_gate_report.md`；h5/h20 validation 选择 `always_stack`，h30 简单 gate 在 test 上低于 unconditional stack 与 Ridge，不作为主模型 |
| P56.5 | done_mixed | 补 Chronos-style probabilistic score | `results/metrics/p56_5_chronos_style_probabilistic_benchmark_report.md`；FinLiteAdaptive rel WQL vs random walk=0.8216，但 drift_30 更强，且这是统一 residual quantile wrapper，不是原生 sample-path WQL |
| P56.6 | done | 更新 demo/PPT benchmark 页 | `demo/p56_benchmark_dashboard.html`；已挂到 P53 demo 侧栏，用于答辩展示 benchmark 分层、关键结果和保守结论 |

## 6. 当前可写进报告的克制表述

```text
我们没有声称超过 TimesFM、Chronos 或完整 Kronos SOTA。
我们将 benchmark 拆成通用 forecasting、金融收益排序、金融实盘审计三类。
在通用 forecasting 上，Chronos-small 仍是强 baseline。
在金融 K-line 排序上，我们复现并靠拢 Kronos 的 IC/RankIC 评估方式，
并在有限算力下用 P51/P52/P53 验证了 patch Transformer、token LM、return-aware tokenizer adapter 三条路线。
下一步的关键不是继续堆模型，而是补齐 Kronos 式 volatility 和 investment simulation benchmark，
让最终成果更像一篇严谨金融 TSFM 实验报告。
```
