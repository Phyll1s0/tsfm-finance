# P75 Result Visualization Pack

更新时间：2026-06-06

本文数据截止：2026-06-05。

本文件用于论文和答辩的结果展示。它把 P74 中要求展示的证据整理成可直接放入论文的图表、图注和解释边界。

## Figure 1. System Framework

```mermaid
flowchart LR
    A["A-share OHLCV data<br/>cutoff 2026-06-05"] --> B["K-line feature builder<br/>returns, volatility, themes"]
    B --> C1["Continuous TSFM branch<br/>PatchTST / Patch Transformer"]
    B --> C2["Token branch<br/>Kronos-style tokenizer adapter"]
    B --> C3["Strong baselines<br/>Ridge / DLinear / reversal"]
    C1 --> D["Same-date RankIC benchmark<br/>h5 / h20 / h30"]
    C2 --> D
    C3 --> D
    D --> E["Horizon selector<br/>dev-locked model and policy"]
    E --> F["Qlib-style simulation<br/>top20, long-short, cost, drawdown"]
    D --> G["Kronos h12 direct-transfer audit"]
    D --> H["WQL / OHLC / volatility appendix"]
    F --> I["Final paper claims<br/>positive evidence + failure boundaries"]
    G --> I
    H --> I
```

论文图注建议：

```text
Figure 1: Project pipeline. We evaluate continuous PatchTST-style models, Kronos-style token adapters, and strong linear/reversal baselines under one A-share benchmark. The final evidence is not a single score, but a set of RankIC, probabilistic, price-channel, volatility and investment-simulation audits.
```

## Table 1. Benchmark Alignment

| 来源 | 原始任务 | 原始核心指标 | 本文对齐方式 | 论文含义 |
|---|---|---|---|---|
| TimesFM | 通用 time-series forecasting | MAE / scaled MAE | Monash Bitcoin, Patch/continuous TSFM 思路 | 通用预测能力参照，不直接证明选股 |
| Chronos | tokenized probabilistic forecasting | WQL / MASE | P52 token LM, P60.3 WQL/quantile head | 概率预测和 tokenization 参照 |
| Kronos | 金融 K-line foundation model | return RankIC, price, volatility, investment simulation | P53 tokenizer, P56/P60/P63/P64/P70 | 最接近本文的金融 TSFM 参照 |
| 本文主 benchmark | A 股横截面收益排序 | same-date RankIC | all-A 300, common dates, h5/h20/h30 | 课程算力下最公平的主比较 |
| 本文补充 benchmark | 金融可用性审计 | WQL, OHLC RankIC, volatility MAE, AER/IR/drawdown | P60.3/P60.4/P56.4/P60.5 | 防止只看单一 RankIC |

## Table 2. Main Same-Date RankIC Results

口径：all-A 300，552 common test dates，约 299 assets/date，daily cross-sectional RankIC。

| rank | model | h5 | h20 | h30 | paper note |
|---:|---|---:|---:|---:|---|
| 1 | P60 PatchTST dm32 rank-mean ensemble | 0.108277 | 0.134906 | 0.139007 | h20/h30 and macro best |
| 2 | P60 PatchTST tiny rank-mean ensemble | 0.110129 | 0.130091 | 0.127746 | h5 best |
| 3 | P60 PatchTST tiny single seed | 0.104281 | 0.124948 | 0.126427 | strong single-seed TSFM |
| 4 | P51 Patch Transformer context60 no-CE | 0.098576 | 0.121893 | 0.126279 | earlier continuous Transformer baseline |
| 5 | Ridge K-line | 0.099169 | 0.118418 | 0.114400 | strong tabular K-line baseline |
| 6 | DLinear | 0.097202 | 0.108891 | 0.115999 | strong paper baseline |
| 7 | P53 token adapter ensemble | 0.067735 | 0.079889 | 0.088785 | token branch positive but weaker |
| 8 | P58 horizon-specific gate | 0.063604 | 0.069442 | 0.076854 | improves P53 single branch |
| 9 | P52 Kronos-style token LM probe | 0.038162 | 0.037824 | 0.036783 | pure token LM ranking is weak |
| 10 | P57 long context direct | 0.048805 | 0.060629 | 0.063648 | direct long context degrades |

论文图注建议：

```text
Table 2: Same-date RankIC comparison on all-A 300. PatchTST rank-mean ensembles are strongest under the unified h5/h20/h30 A-share benchmark, while token adapters remain positive but below continuous K-line Transformers.
```

## Figure 2. Horizon Capacity Pattern

图表数据：

| horizon | best low-capacity model | RankIC | best higher-capacity model | RankIC | interpretation |
|---:|---|---:|---|---:|---|
| h5 | tiny rank-mean ensemble | 0.110129 | dm32 rank-mean ensemble | 0.108277 | short horizon prefers smaller capacity |
| h20 | tiny rank-mean ensemble | 0.130091 | dm32 rank-mean ensemble | 0.134906 | medium horizon benefits from dm32 |
| h30 | tiny rank-mean ensemble | 0.127746 | dm32 rank-mean ensemble | 0.139007 | longer horizon benefits most from dm32 |

论文图注建议：

```text
Figure 2: Horizon-specific capacity. The strongest h5 result comes from the tiny PatchTST ensemble, while h20/h30 favor the dm32 ensemble. This supports a horizon-aware model selection strategy rather than a single model for every forecasting horizon.
```

## Table 3. Kronos Direct-Transfer Comparison

### Table 3a. P64 h12 n24 same-window leaderboard

口径：all-A 300, h12, 23 effective windows, same-window RankIC。

| model | windows | mean RankIC | positive rate | long-short spread | note |
|---|---:|---:|---:|---:|---|
| reversal_40 | 23 | 0.081169 | 60.87% | 0.011031 | strongest simple factor, failure boundary |
| Ridge h12 | 23 | 0.065556 | 60.87% | 0.004420 | above Kronos-base/small |
| reversal_5 | 23 | 0.063333 | 69.57% | 0.012801 | strong short reversal |
| DLinear h12 | 23 | 0.060017 | 56.52% | 0.004168 | above Kronos-base/small |
| Kronos-small | 23 | 0.057195 | 69.57% | 0.007953 | positive direct transfer |
| PatchTST seed2026 h12 | 23 | 0.056216 | 69.57% | 0.005749 | slightly below small in n24 |
| Kronos-base | 23 | 0.052138 | 60.87% | 0.008523 | positive but not best |

### Table 3b. P70 residual adapter post-lock and exact-common check

| scope | model | RankIC / net | comparison | interpretation |
|---|---|---:|---|---|
| post-lock 214 dates | residual-DLinear | 0.094046 RankIC | DLinear=0.086123 | training-level residual improves h12 |
| post-lock 214 dates | residual-Ridge long-short | 0.017485 net | Ridge=0.014482 | improves investment-style spread |
| exact common 11 windows | residual-Ridge | 0.103189 RankIC | Kronos-small=0.052370, Kronos-base=0.033989 | above public direct transfer on common subset |
| exact common 11 windows | residual-reversal40 | 0.098657 RankIC | reversal_5=0.084424 | residual branch beats strong short reversal here |
| exact common 11 windows | residual-DLinear | 0.097392 RankIC | Kronos-small/base lower | also above direct transfer |

论文图注建议：

```text
Table 3: Kronos direct-transfer benchmark. Public Kronos-small/base models have positive h12 RankIC after direct transfer, but they are not unconditionally strongest on A-share h12. The P70 residual adapter further improves local h12 signals, although the last20 period remains a failure boundary.
```

## Table 4. Token Adapter Ablation

| branch | h1 | h5 | h20 | h30 | weighted | key lesson |
|---|---:|---:|---:|---:|---:|---|
| P52 deterministic token LM probe | n/a | 0.038162 | 0.037824 | 0.036783 | n/a | pure next-token LM is weak for ranking |
| P53.4 reconstruction-only tokenizer | 0.033039 | 0.031124 | 0.024332 | 0.019156 | n/a | reconstruction-only tokenization misses return signal |
| P53.11 return-aware cached adapter | 0.033185 | 0.067748 | 0.064642 | 0.071511 | 0.066711 | return-aware token cache contains ranking signal |
| P53.5 official Kronos tokenizer adapter | 0.011936 | 0.041259 | 0.053370 | 0.061770 | 0.054244 | official tokenizer is informative but not task-aligned enough |
| P53.13.7 adapted 1000 rank-mean ensemble | 0.023063 | 0.051495 | 0.079434 | 0.081938 | 0.075281 | multi-seed adapted token ensemble is strongest token branch |

论文图注建议：

```text
Table 4: Tokenization ablation. The results suggest a mismatch between generic next-token objectives and A-share return ranking. Adding return-aware and horizon-aware adaptation improves the token branch, but continuous PatchTST remains stronger in the main benchmark.
```

## Figure 3. Dev-Locked Investment Simulation

口径：P60.2m dev-locked selector，top20 / top-bottom20，10 bps transaction cost，nonoverlap。

| scope | horizon | selected model | selected strategy | AER | IR | max drawdown | windows |
|---|---:|---|---|---:|---:|---:|---:|
| all | h5 | date-rank fine-tune ensemble | long-short top/bottom20 | 0.457981 | 7.107912 | -0.058262 | 114 |
| all | h20 | dm32 ensemble | long-short top/bottom20 | 0.273528 | 11.012202 | -0.025512 | 30 |
| all | h30 | date-rank fine-tune ensemble | long-only top20 | 0.307421 | 5.246482 | -0.217990 | 20 |
| frozen_tail_120 | h5 | date-rank fine-tune ensemble | long-short top/bottom20 | 0.036715 | 0.534390 | -0.058262 | 24 |
| frozen_tail_120 | h20 | dm32 ensemble | long-short top/bottom20 | 0.188319 | 6.651194 | -0.009430 | 6 |
| frozen_tail_120 | h30 | date-rank fine-tune ensemble | long-only top20 | 0.268033 | 8.357206 | -0.056797 | 4 |

论文图注建议：

```text
Figure 3: Investment-style audit. The dev-locked selector converts RankIC signals into positive historical research portfolios after transaction costs, but frozen h20/h30 have only 6 and 4 nonoverlap windows, so these are not live trading claims.
```

## Figure 4. Short-Leg Failure and Asymmetric Loss

### Figure 4a. Short-leg failure diagnosis

| scope | horizon | mean net | mean long leg | mean short leg | short positive | bad short fail rate |
|---|---:|---:|---:|---:|---:|---:|
| frozen_tail_120 | h5 | 0.000728 | 0.002600 | -0.000938 | 50.00% | 91.67% |
| frozen_tail_120 | h20 | 0.014946 | 0.012649 | 0.003647 | 50.00% | 66.67% |
| frozen_tail_120 | h30 | 0.008601 | 0.016692 | -0.006703 | 25.00% | 100.00% |

### Figure 4b. Asymmetric short-leg improvement

| model | h5 frozen LS net | h20 frozen LS net | h30 frozen LS net | interpretation |
|---|---:|---:|---:|---|
| date-rank fine-tune ensemble | 0.000728 | 0.015702 | 0.008601 | original stability branch |
| dm32 ensemble | 0.002760 | 0.014946 | -0.011085 | h30 short leg fails |
| asym-short ensemble | 0.000980 | 0.016827 | 0.013800 | improves h20/h30 short-leg behavior |

论文图注建议：

```text
Figure 4: Short-leg diagnostics. Recent long-short failures are mainly driven by unstable bottom baskets. The asymmetric short-leg loss improves frozen h20/h30 long-short behavior, but it does not replace the default selector because its frozen mean net is slightly lower than P60.2m.
```

## Table 5. Supplementary Benchmarks

### Table 5a. Chronos-style probabilistic metrics

| task | model / selector | h5 WQL | h20 WQL | h30 WQL | macro / relative result | note |
|---|---|---:|---:|---:|---:|---|
| all-A return quantile | P60.3e hybrid selector | 0.678089 | 0.680481 | 0.676110 | macro=0.678227 | validation-locked, not test oracle |
| all-A return quantile | residual calibration best per horizon | 0.691836 | 0.680373 | 0.676110 | n/a | h20/h30 calibration still strong |
| Monash Bitcoin WQL | finlite_adaptive | n/a | n/a | n/a | rel WQL=0.8216 | improves RW by 17.84% |
| Monash Bitcoin WQL | drift_30 | n/a | n/a | n/a | rel WQL=0.7257 | strongest simple WQL baseline |

### Table 5b. Kronos-style OHLC price-channel benchmark

| horizon | point MAE best | relative MAE vs current price | price RankIC best | OHLC date RankIC |
|---:|---|---:|---|---:|
| h5 | Ridge K-line | 0.965243 | PatchTST tiny rank ensemble | 0.112136 |
| h20 | Ridge K-line | 0.972384 | PatchTST dm32 rank ensemble | 0.134946 |
| h30 | Ridge K-line | 0.977961 | PatchTST dm32 rank ensemble | 0.139424 |

### Table 5c. Kronos-style realized-volatility benchmark

| model | h5 MAE | h20 MAE | h30 MAE | interpretation |
|---|---:|---:|---:|---|
| Ridge K-line vol | 0.023938 | 0.042168 | 0.048768 | strong volatility baseline |
| P51 joint vol head | 0.027475 | 0.046747 | 0.053586 | return objective does not learn volatility automatically |
| regularized Ridge + Transformer stack | 0.023648 | 0.041759 | 0.048575 | small MAE improvement over Ridge |

论文图注建议：

```text
Table 5: Supplementary benchmarks. The project adds Chronos-style probabilistic evaluation and Kronos-style OHLC/volatility tasks. The results show that ranking, probability calibration, point price forecasting and volatility prediction are different capabilities.
```

## Table 6. Innovation Evidence Matrix

| innovation | main evidence | strongest allowed claim | boundary |
|---|---|---|---|
| Layered benchmark | P56/P60/P63/P64/P70/P71 | fair A-share TSFM comparison | not original paper SOTA |
| PatchTST rank ensemble | h5=0.110129, h20=0.134906, h30=0.139007 | strongest main RankIC branch | frozen tail declines |
| Horizon selector | P60.2m frozen mean net=0.015861, negative horizons=0 | horizon matters | not live trading |
| Return-aware tokenizer | P53.13.7 weighted=0.075281 | token branch improves after task adaptation | below PatchTST main branch |
| Multi-resolution gate | P58.1 weighted=0.070514 | long context useful as gate | not global best |
| Investment simulation | all/frozen AER positive under locked policy | RankIC can map to research portfolios | small frozen windows |
| Asymmetric short-leg loss | h20/h30 frozen LS net improves | loss can target financial failure mode | not default policy |
| H12 residual adapter | exact common residual-Ridge=0.103189 vs Kronos-small=0.052370 | direct transfer needs adaptation | last20 still fails |
| ETF scorer | purged h5/h20/h30=0.034743/0.078112/0.070948 | ETF coverage layer works | not full token retrain |
| Correctness audit | 17 PASS / 1 WARN / 0 FAIL | benchmark is reproducible | disclose train/val crossing WARN |

## Final Paper Display Order

建议论文实验章节按这个顺序展示：

1. Benchmark alignment and main RankIC table.
2. Horizon capacity and PatchTST ensemble.
3. Tokenization ablation against Chronos/Kronos-style ideas.
4. Kronos direct-transfer h12 benchmark and residual adaptation.
5. Investment simulation and short-leg failure diagnosis.
6. Supplementary WQL/OHLC/volatility tasks.
7. ETF scorer as application coverage.
8. Benchmark correctness appendix and claim-control table.

这个顺序的好处是先证明主任务强，再说明和论文思想的关系，最后讲金融严谨性和边界。
