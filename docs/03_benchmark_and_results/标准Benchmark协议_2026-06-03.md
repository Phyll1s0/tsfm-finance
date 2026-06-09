# 标准 Benchmark 协议

更新时间：2026-06-03

## 0. 总原则

这个项目不能只用一个指标证明所有事情。标准 benchmark 分成四张卡，每张卡回答一个不同问题：

| card | 问题 | 任务类型 | 主要指标 | 论文参照 |
|---|---|---|---|---|
| A | 通用 TSFM baseline 到底有多强？ | 单变量 forecasting | scaled MAE / MASE | TimesFM / Chronos |
| B | 金融 K-line foundation model 同窗口下表现如何？ | 多资产横截面排序 | RankIC / long-short | Kronos |
| C | 我们自己的 FinLite 神经适配器是否真的提升？ | h5/h20/h30 排序 | 多 seed mean RankIC | Ours |
| D | 金融结果是否可信、可解释、不过拟合？ | 稳健性审计 | frozen / theme-neutral / cost | Ours |

正式报告中只能在同一张卡内部横向比较，不能把 Card A 的 MAE 和 Card B/C 的 RankIC 混在一起说胜负。

## 1. Card A: Monash Bitcoin 通用 TSFM Forecasting

目标：给 TimesFM / Chronos 一个标准 forecasting benchmark，说明我们尊重通用 TSFM 的论文评估口径。

| item | protocol |
|---|---|
| dataset | Monash Bitcoin without_missing |
| series | 18 条 Bitcoin 相关日频单变量序列 |
| input | 单变量历史值 |
| context | 512 |
| horizon | 30 |
| windows | tail 4 / series，共 72 个窗口；公平比较使用 common valid windows |
| baselines | random walk, Chronos-small, TimesFM 1.0 200M |
| optional models | Chronos tiny, FinLite adaptive, price-only variants |
| primary metric | mean scaled MAE vs random walk |
| secondary metrics | median scaled MAE, MASE, MAE, RMSE |
| strict comparison rule | 只在 common valid windows 比较；raw MAE 不作为主结论 |

当前记录结果：

| model | common windows | mean scaled MAE vs random walk | improvement vs random walk | 结论 |
|---|---:|---:|---:|---|
| Chronos-small | 69 | 0.9053 | +9.47% | 当前最强通用 TSFM baseline |
| random walk | 69 | 1.0000 | 0.00% | 强 naive baseline |
| TimesFM 1.0 200M | 69 | 1.0722 | -7.22% | mean 被部分窗口拖累，median 接近 random walk |

对应脚本和结果：

```text
scripts/run_monash_bitcoin_full_benchmark_uv.sh
scripts/run_monash_bitcoin_chronos_eval.py
scripts/run_monash_bitcoin_timesfm_eval.py
scripts/compare_monash_window_metrics_aligned.py
results/metrics/monash_bitcoin_chronos_small_vs_timesfm_1p0_h30_tail4_common_summary.csv
```

写报告时的标准表述：

```text
我们没有在通用 forecasting benchmark 上超过 Chronos-small。
Monash Bitcoin 用于证明通用 TSFM baseline 很强，也用于约束我们的结论边界。
```

## 2. Card B: Kronos Paper-Aligned H12 Same-Window

目标：在金融 K-line 任务上，与 Kronos-mini / Kronos-small 做同窗口横截面排序对照。

| item | protocol |
|---|---|
| dataset | Yahoo Finance personal watchlist OHLCV |
| universe | personal stocks 与 personal ETFs 分开 |
| input | OHLCV / K-line features |
| Kronos context | 40 |
| horizon | 12 trading days |
| target | final 12-day log return |
| windows | 主表 24 windows；稳健性扩展 48 windows |
| baselines | Kronos-mini, Kronos-small, zero_return |
| candidates | FinLite kline v2 Ridge, FinLite kline residual Ridge |
| primary metric | target_end grouped mean RankIC |
| secondary metrics | median RankIC, positive RankIC rate, RankIC IR, long-short spread, directional accuracy |
| robustness | paired block bootstrap, HAC t, paired win rate |
| strict comparison rule | Kronos path MAE 不和 FinLite final-return MAE 比；主比较只看 final-return RankIC |

24-window 当前结果：

| universe | model | windows | mean RankIC | positive rate | long-short spread | 结论 |
|---|---|---:|---:|---:|---:|---|
| stocks | Kronos-mini | 24 | 0.0600 | 58.33% | 0.0266 | weak positive baseline |
| stocks | FinLite kline residual | 24 | 0.0987 | 62.50% | 0.0099 | 平均提升，但 CI 跨 0 |
| ETFs | Kronos-mini | 24 | -0.0136 | 41.67% | -0.0014 | ETF 池失效 |
| ETFs | FinLite kline v2 | 24 | 0.0697 | 58.33% | 0.0046 | bootstrap CI 为正，当前最稳创新结果 |

48-window 扩展结果：

| universe | model | windows | mean RankIC | positive rate | long-short spread | 结论 |
|---|---|---:|---:|---:|---:|---|
| stocks | Kronos-mini | 48 | 0.0436 | 58.33% | 0.0041 | 扩展后仍为正 |
| stocks | Kronos-small | 48 | 0.0258 | 58.33% | -0.0060 | 不稳定优于 mini |
| stocks | FinLite kline v2 | 48 | 0.0495 | 60.42% | 0.0044 | 均值领先但 CI 跨 0 |
| ETFs | Kronos-mini | 48 | -0.0047 | 47.92% | -0.0021 | 接近 0 |
| ETFs | Kronos-small | 48 | -0.0108 | 52.08% | 0.0007 | 接近 0 |
| ETFs | FinLite kline v2 | 48 | 0.0470 | 56.25% | 0.0050 | 均值领先但 CI 跨 0 |

对应脚本和结果：

```text
scripts/run_kronos_paper_aligned_h12_personal_split_uv.sh
scripts/run_kronos_paper_aligned_h12_personal_split_param_uv.sh
scripts/evaluate_finlite_paper_aligned_h12.py
scripts/compare_paper_aligned_h12_robustness.py
results/metrics/paper_aligned_h12_finlite_vs_kronos_summary.md
results/metrics/paper_aligned_h12_finlite_vs_kronos_robustness.md
results/metrics/p0_p1_kronos_small_expanded_h12_report.md
```

写报告时的标准表述：

```text
在与 Kronos-mini/small 同窗口的 h12 RankIC 任务上，FinLite K-line adapter 保持均值领先；
其中 24-window ETF 对 Kronos-mini 的提升 bootstrap CI 为正。
但扩大到 48-window 后置信区间变宽，因此不能声称显著超过完整 Kronos SOTA。
```

## 3. Card C: FinLite Horizon Suite

目标：评估我们自己的神经 adapter 在不同预测周期上的稳定性，防止只挑一个好看的 horizon。

| item | protocol |
|---|---|
| dataset | personal watchlist ETF features |
| feature file | `data/processed/p15_finlite_personal_watchlist_etf_features_h5_h20_h30.csv` |
| input | OHLCV-derived Kline v2 features + theme bucket |
| horizons | h5, h20, h30 |
| split | 使用特征文件内固定 train / val / test |
| context | context20 主表；context60 可作为 P15 辅助 |
| seeds | 7, 42, 2026 |
| baselines | P15 plain TSMixer, P16 theme residual TSMixer |
| candidates | P18 probabilistic auxiliary, P18b selector, P19 path head, P20 token gate, P21c seed-rank ensemble, P25 frozen-aware calibration |
| primary metric | 每个 horizon 的 multi-seed mean RankIC；ranking/calibration ensemble 用 locked RankIC |
| secondary metrics | std RankIC, positive rate, long-short spread, directional accuracy |
| strict comparison rule | 单 seed 最高分只能用于诊断，不能作为主结论 |

当前主表：

| model | h5 RankIC | h20 RankIC | h30 RankIC | 结论 |
|---|---:|---:|---:|---|
| P15 plain TSMixer | 0.044832 | 0.025106 | 0.034614 | h5/h30 较强 |
| P16 theme residual | 0.036774 | 0.032842 | 0.034029 | h20 更稳 |
| P18 probabilistic auxiliary | 0.020342 | 0.034052 | 0.024164 | 只在 h20 小幅正结果 |
| P18b horizon selector | 0.044832 | 0.034052 | 0.034614 | 早期组合基线 |
| P19 TimesFM path full | 0.024136 | 0.049953 | 0.046613 | 单体 h20/h30 强，但 h5 明显弱 |
| P19c horizon selector | 0.044832 | 0.049953 | 0.046613 | horizon 专家选择基线 |
| P21c locked seed-rank ensemble | 0.054990 | 0.059457 | 0.049334 | 固定 P19c 选择，只做 seed rank 集成 |
| P25 frozen-aware calibration | 0.053265 | 0.089170 | 0.071126 | 当前 Card C 最强组合；P21c 专家 + horizon-specific theme calibration |

P18b 预注册选择规则：

| horizon | selected model | 理由 |
|---:|---|---|
| h5 | P15 plain TSMixer 或 P12 probability branch | P18 h5 多 seed 失败，不能用 seed42 单次高分 |
| h20 | P18 ce0.01 return head | 多 seed mean RankIC 0.034052，略高于 P16 |
| h30 | P16 或 P19 path head | P18 h30 失败，P16/P15 更稳 |

P18b 已按上面规则生成，P19 full 后进一步升级为 P19c；P21c 在固定 P19c 专家选择上做 seed-rank variance reduction；P25 进一步在 P21c 专家上做 pseudo-frozen 选择的 horizon-specific calibration：

```text
P18b macro mean RankIC = 0.037833
P19c macro mean RankIC = 0.047133
P21c locked seed-rank ensemble macro RankIC = 0.054593
P25 frozen-aware calibration macro RankIC = 0.071187
P15 macro mean RankIC = 0.034850
P16 macro mean RankIC = 0.034548
P18 macro mean RankIC = 0.026186
```

对应脚本和结果：

```text
scripts/train_p16_theme_conditioned_tsmixer.py
scripts/train_p18_probabilistic_theme_tsmixer.py
scripts/build_p18b_benchmark_driven_selector.py
scripts/train_p19_timesfm_path_tsmixer.py
scripts/build_p19c_benchmark_driven_selector.py
scripts/build_p21c_rank_ensemble_benchmark.py
scripts/build_p25_frozen_aware_calibration.py
results/metrics/p16_vs_p15_context20_report.md
results/metrics/p18_probabilistic_theme_tsmixer_full_report.md
results/metrics/p18b_benchmark_driven_selector_report.md
results/metrics/p19c_benchmark_driven_selector_report.md
results/metrics/p21c_rank_ensemble_benchmark_report.md
results/metrics/p25_frozen_aware_calibration_report.md
```

写报告时的标准表述：

```text
P18 证明 Chronos 式概率辅助目标对 h20 有小幅帮助；
P19 证明 TimesFM 式 return path 对 h20/h30 有明显帮助；
但 P19 h5 是负结果，所以主模型不能写成单模型全周期胜出。
最终主结果应写成 P25 frozen-aware calibration：
它固定 P21c 的 horizon-specialist experts，不重新扩大模型；
再用 development + pseudo-frozen validation 选择每个 horizon 的主题校准方式。
h5 回退 raw，h20 使用 theme-only，h30 使用 theme-regime guarded blend。
```

## 4. Card D: Frozen / Theme-Neutral / Cost Audit

目标：证明金融结果不是后验挑窗口、不是只押主题、也不是不考虑交易摩擦的纸面分数。

### D1. Frozen Holdout

| item | protocol |
|---|---|
| frozen_start | 2025-10-01 |
| horizon | h20 |
| markets | personal ETF P21c tail, China personal ETF, US ETF, China AI extended sanity check |
| rule | development windows 选择模型，frozen windows 只评估一次 |
| primary metric | frozen raw RankIC |
| secondary metrics | frozen theme-neutral RankIC, theme-selection RankIC, positive rate, long-short spread |

当前结果：

| market | frozen dates | final model | frozen raw RankIC | positive rate | long-short spread | 结论 |
|---|---:|---|---:|---:|---:|---|
| Personal ETF P21c h5 | 124 | P21c locked seed-rank | 0.08897 | 58.06% | -0.00079 | frozen tail RankIC 为正，但 h5 long-short 弱 |
| Personal ETF P21c h20 | 114 | P21c locked seed-rank | 0.09454 | 66.67% | 0.00446 | 当前中线 frozen 最稳 |
| Personal ETF P21c h30 | 114 | P21c locked seed-rank | 0.06468 | 70.18% | 0.01897 | 长线 spread 最强 |
| China personal ETF | 134 | flat kline direct | 0.05049 | 58.96% | 0.01253 | final ranking 为正，但 neutral 降低 |
| US ETF | 147 | theme-from-flat | 0.11936 | 59.86% | 0.01835 | 外部 ETF theme selection 明显 |
| China AI extended h5 | 133 | TSMixer seed-rank ensemble | -0.00624 | 47.37% | -0.00190 | AI 股票池 frozen 转负，作为 regime shift 负结果 |
| China AI extended h20 | 133 | Ridge kline sanity | -0.11079 | 36.84% | -0.03528 | 不能泛化成所有 AI 股票可预测 |
| China AI extended h30 | 103 | Ridge kline sanity | -0.06664 | 41.75% | -0.03473 | 单一拥挤主题池风险高 |

### D2. Theme-Neutral RankIC

| item | protocol |
|---|---|
| target | 区分真正组内排序和主题暴露 |
| raw_asset | 普通横截面 RankIC |
| theme_neutral_asset | 按 origin_date x theme_bucket 去均值后的 RankIC |
| theme_selection | 主题桶均值之间的 RankIC |

关键结果：

| horizon | model | raw RankIC | theme-neutral RankIC | retention | 结论 |
|---:|---|---:|---:|---:|---|
| h20 | single kline direct | 0.06496 | 0.05676 | 87.38% | strong within-theme signal |
| h30 | P7 shared adapter | 0.05872 | 0.05558 | 94.65% | strong within-theme signal |

### D3. Trading Cost / Turnover / Drawdown

| item | protocol |
|---|---|
| portfolio | long-only Top-5、top/bottom rank spread 或 guarded policy |
| costs | 至少 10 bps |
| metrics | turnover, mean net holding return, annualized approx, Sharpe approx, max drawdown, cost-adjusted long-short |
| strict rule | 不能把 RankIC 直接说成可实盘收益 |

P26/P26b 新增实际盘风格离线测试：

| item | protocol |
|---|---|
| type | no-lookahead historical paper trading，不是真实下单实盘 |
| rebalance | 每个 origin_date 生成组合；non-overlap 作为 h20/h30 主读数 |
| cost-aware selector | 只在 pseudo-frozen 的 10 bps non-overlap long-only Top-5 有足够窗口和净收益提升时采用 P25 |
| frozen rule | frozen tail 只审计，不参与选择 |
| current selected | h5=P21c raw, h20=P25 frozen-aware, h30=P21c raw |
| reproducibility rule | score 同分时按 symbol 升序稳定 tie-break，避免不同平台 Top-K 持仓不一致 |

对应脚本和结果：

```text
scripts/evaluate_p14_frozen_holdout.py
scripts/build_p22_frozen_external_validation.py
scripts/evaluate_p8_etf_theme_neutralization.py
scripts/evaluate_p26_p25_actual_style_backtest.py
scripts/build_p26b_cost_aware_deployment_selector.py
results/metrics/p14_frozen_holdout_report.md
results/metrics/p22_frozen_external_validation_report.md
results/metrics/p8_etf_theme_neutralization_purged_embargo_report.md
results/metrics/p3_transaction_cost_turnover_drawdown_report.md
results/metrics/p26_p25_actual_style_backtest_report.md
results/metrics/p26b_cost_aware_deployment_report.md
```

写报告时的标准表述：

```text
我们的金融 benchmark 不只看 RankIC，还要求 frozen holdout、theme-neutral retention、外部市场 sanity check 和交易成本审计。
P26b 进一步要求 deployment selector 经受 10 bps cost-aware paper-trading audit。
P22 显示 ETF/主题轮动方向更稳，但 China AI extended frozen 明显转负；这应作为结论边界，而不是被藏起来。
```

## 5. 最终主 Benchmark 排名

如果最终报告只能放一页 benchmark，建议放这个表：

| slot | benchmark card | primary metric | current best | current limitation |
|---|---|---|---|---|
| 1 | Monash Bitcoin TSFM | mean scaled MAE | Chronos-small = 0.9053 | 我们没有赢通用 TSFM |
| 2 | Kronos h12 same-window | RankIC lift | FinLite ETF +0.0833 vs Kronos-mini | 24-window 较强，48-window CI 跨 0 |
| 3 | FinLite horizon suite | frozen-aware calibrated RankIC | P25 macro = 0.071187 | deployment calibration，不是单一新训练模型 |
| 4 | Frozen/theme/cost audit | frozen RankIC / retention / cost-aware paper trading | P25 frozen macro 0.09134, P26b h20 frozen long-only net 0.011322 | China AI frozen 转负；h30 actual-style 样本小，不能声称所有主题泛化 |

## 6. 通过标准

一个新模型只有同时满足以下条件，才可以写成“升级成功”：

```text
1. 在 Card C 对应 horizon 的 multi-seed mean RankIC 或 locked seed-rank RankIC 超过当前 best。
2. positive RankIC rate 不低于当前 best 太多，long-short spread 不能明显恶化。
3. 如果声称金融可解释，必须通过 Card D 的 theme-neutral 或 frozen 审计。
4. 如果声称接近论文方法，必须说明它对应 TimesFM / Chronos / Kronos 的哪一个思想，而不是只说用了 Transformer。
5. 如果声称接近实际盘，必须通过 P26/P26b 的 10 bps cost-aware paper-trading audit，并说明这仍不是严格实盘。
6. 如果只是在 Card B 上赢 Kronos-mini，要写成“超过 zero-shot Kronos-mini 同窗口 baseline”，不能写成超过 Kronos SOTA。
```

## 7. 下一步工程化

P21b/P21c/P25 已经写成统一 benchmark report generator、seed-rank ensemble builder 与 frozen-aware calibration builder：

```text
输入：
- Monash common summary
- paper-aligned h12 robustness summary
- P15/P16/P18/P19/P21c/P25 horizon reports
- P14/P22/P8/P3 audit reports

输出：
- results/metrics/unified_benchmark_cards_2026-06-03.md
- results/metrics/unified_benchmark_cards_2026-06-03_summary.csv
- results/metrics/p21c_rank_ensemble_benchmark_report.md
- results/metrics/p22_frozen_external_validation_report.md
- demo benchmark panel data
```
