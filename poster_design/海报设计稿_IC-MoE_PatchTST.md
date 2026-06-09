# IC-MoE PatchTST 海报设计稿

用途：这是给你手动制作 poster 用的设计蓝图。你可以用 PPT、Keynote、Canva、LaTeX beamerposter 或者其他工具照着排。内容建议使用英文，因为论文和参考海报都是英文；本设计稿用中文解释排版逻辑，并提供可以直接复制到海报上的英文文字。

## 0. 海报主线

海报只讲一个清楚故事：

**Stock selection should be evaluated as same-date ranking, not ordinary point forecasting. We build a controlled all-A 300 RankIC benchmark and propose IC-MoE PatchTST, a shared PatchTST Transformer with industry-conditioned residual adaptation and soft expert heads. The model improves the strongest non-adapter PatchTST branch while retaining most signal after sector-neutral auditing.**

不要在海报里放太多内部编号，如 P51/P60/P96/P102。老师不认识这些编号，会觉得项目很乱。可以在表格小字里写 “PatchTST baseline / IC-MoE PatchTST / sector-neutral audit”，不要写一堆 Pxx。

## 1. 整体版式

建议采用参考图的结构：**紫色横向标题栏 + 左右两栏正文 + 底部紫色细条**。

尺寸可以用课程模板原尺寸，也可以用 A0 portrait。排版比例建议：

- 顶部标题栏：全宽，高度约 10%。
- 正文左栏：宽 47%，放背景、术语、任务、挑战。
- 正文右栏：宽 49%，放方法、公式、实验表格、结论。
- 中间栏距：约 4%。
- 底部紫色条：高度 2% 到 3%。

参考视觉：

```text
┌──────────────────────────────────────────────┐
│ purple header: title + author + SJTU logo     │
├──────────────────────┬───────────────────────┤
│ Background           │ Our Approach            │
│ Terminologies        │ architecture + formulas │
│ Task / Benchmark     │ Experiments             │
│ Challenges           │ paper tables + figure   │
│ Key Takeaways        │ Final Claim             │
└──────────────────────┴───────────────────────┘
```

## 2. 字体与颜色

尽量贴近参考海报：

- 标题栏背景：`#652D89` 或课程模板紫色。
- 大标题：白色，Arial/Helvetica Bold，建议 58-72 pt。
- 作者：白色，Arial/Helvetica Bold 或 Semibold，建议 30-36 pt。
- 分节标题：紫色 `#652D89`，Arial/Helvetica Bold，建议 38-48 pt。
- 正文：黑色，Arial/Helvetica，建议 24-30 pt。不要用太浅的灰色。
- 公式：Cambria Math / Times New Roman Math，黑色，建议 24-30 pt。
- 表格：直接用论文表格截图或论文同款 LaTeX 表格，不要重新画成很空的 PPT 表格。

视觉原则：

- 少用装饰卡片，重点区域可以用细边框白底框。
- 图片和表格要大，不要留大块空白。
- 文字要短句、黑字、密度适中。
- 海报不是论文全文，最多呈现 5 个核心信息块。

## 3. 顶部标题栏

标题栏左侧放题目和作者，右侧放 SJTU logo。

### Title

```text
IC-MoE PatchTST: Industry-Conditioned TSFM Adaptation
for A-Share Return Ranking
```

如果一行太长，可以断成两行：

```text
IC-MoE PatchTST: Industry-Conditioned TSFM Adaptation
for A-Share Return Ranking
```

### Author

```text
Hao Lou, Shanghai Jiao Tong University
CS3308 Machine Learning Final Project
```

## 4. 左栏 Section A: Background

位置：左栏顶部。这里不要急着讲模型，而是先让老师理解：金融市场为什么不是一个普通的时间序列预测问题。配图建议放一张正式但干净的市场截图，例如上证指数 K-line、A 股市场热力图、或者“指数 + 成交量”的截图。不要放券商软件里很花的界面，也不要让画面像荐股。

### 直接放的英文文字

```text
Financial markets are noisy, non-stationary, and strongly affected by regime shifts, liquidity, industry rotation, and market-wide sentiment. A single price curve cannot fully describe the decision problem.

For stock selection, the useful question is often not "what is the exact next price?", but "which assets should be ranked higher than others under the same market date?" This motivates a same-date cross-sectional benchmark rather than only ordinary point forecasting.
```

### 图片建议

放一张大的市场背景图即可，建议三选一：

1. 上证指数 K-line + 成交量。
2. A 股市场行业热力图。
3. 一张简洁的“指数走势 + 不同行业涨跌分化”图。

推荐 caption：

```text
Market context: noisy index movement, volume changes, and sector rotation make financial forecasting different from generic time-series prediction.
```

如果放上证指数，caption 可以更短：

```text
SSE Composite as market context: financial series contain trend, volatility, liquidity, and regime changes.
```

## 5. 左栏 Section B: Terminologies

位置：Background 下方。这里帮助非金融老师读懂你的任务。

### 直接放的英文文字

```text
Future return:  y_{i,t,h} = log C_{i,t+h} - log C_{i,t}

Ranking score:  s_{i,t,h} is used to order stocks on the same date, not as an exact price forecast.

RankIC:  Spearman correlation between predicted ranks and realized future-return ranks.

Sector-neutral RankIC:  recompute ranks inside industries to check whether the signal is only a broad sector bet.

Top-k audit:  convert scores into research baskets with turnover, cost, drawdown, and industry-cap checks.
```

排版建议：每个术语加粗，解释放同一行或下一行。这里要像参考海报的 Terminologies，不要太花。

## 6. 左栏 Section C: Task / Benchmark

位置：Terminologies 下方。这里解释为什么我们的 benchmark 合理。

### 标题

```text
Task and Benchmark
```

### 直接放的英文文字

```text
Input: daily OHLCV/K-line context and industry metadata.

Output: h5, h20, and h30 ranking scores for each stock.

Main benchmark: all-A 300 same-date RankIC, with 300 A-share assets, 552 common test dates, and approximately 299 assets per date.

Why this benchmark? Same-date comparison prevents models from benefiting from easier calendar windows. Same-universe comparison prevents cherry-picking liquid or easy assets. Multi-horizon evaluation reveals that h5, h20, and h30 are different tasks.
```

### 可放一个小流程图

```text
OHLCV window -> PatchTST backbone -> IC-MoE adapter -> h5/h20/h30 ranking scores -> RankIC audit
```

## 7. 左栏 Section D: Challenges

位置：左栏下半部分。这个部分体现项目严谨性，不要写成自夸。

### 直接放的英文文字

```text
1. Strong simple baselines.
Ridge K-line features, DLinear, and reversal factors are competitive. A Transformer must beat more than weak toy baselines.

2. Industry exposure.
An industry-aware model may look strong by over-weighting one sector. Sector-neutral and industry-capped audits are therefore necessary.

3. Scale is not automatically signal.
Expanding from 300 to 1000 assets under fixed compute decreases macro RankIC. Larger universes require better routing, liquidity filters, and validation.
```

### 图片建议

放两个小图：

- `Scale stress test`: all-A 300 macro 0.142 vs all-A 1000 macro about 0.112，强调 negative result。
- `Industry exposure audit`: raw signal vs sector-neutral signal, 写 `retains 95.6% of raw signal`。

这两个图不需要复杂，参考图里下方的游戏截图位置可以换成这两个 audit mini-figures。

## 8. 右栏 Section E: Our Approach

这是海报最重要的部分。右栏顶部放大模型结构图，中间放核心公式。

### 标题

```text
Our Approach
```

### 直接放的英文文字

```text
IC-MoE PatchTST keeps one shared patched Transformer backbone for all stocks. Instead of training isolated per-industry Transformers, it injects industry information as a lightweight hidden-state residual and then uses soft expert heads to produce horizon-specific ranking scores.

The design is still a TSFM-style continuous-input Transformer: K-line windows are embedded as temporal patches, passed through a shared PatchTST encoder, and optimized for same-date return ranking rather than generic next-point forecasting.
```

### 模型结构图内容

建议画成横向流程图：

```text
OHLCV/K-line window
        ↓
Patch embedding / channel sharing
        ↓
Shared PatchTST Transformer backbone
        ↓
hidden representation z_{i,t}
        ↓           industry label c_i
        ↓                  ↓
        └──── z~ = z + alpha A(E(c_i)) ────┐
                                            ↓
                                  soft MoE expert heads
                                            ↓
                          h5 score / h20 score / h30 score
```

图上要标出这句话：

```text
Not separate industry Transformers: one shared backbone + lightweight industry-conditioned residual.
```

## 9. 右栏 Section F: Core Formulas

位置：模型结构图下方。放公式可以让海报更学术、更像论文，而不是项目展示页。

### 直接放的公式

```latex
y_{i,t,h} = \log C_{i,t+h} - \log C_{i,t}
```

```latex
z_{i,t} = F_{\theta}(X_{i,t})
```

```latex
e_i = E_c(c_i), \qquad
a_i = W_2 \sigma(W_1 e_i + b_1) + b_2
```

```latex
\tilde z_{i,t} = z_{i,t} + \alpha a_i
```

```latex
g_{i,t,h} =
\operatorname{softmax}\left(
\frac{W_g[\tilde z_{i,t}; e_i; e_h]}{\tau}
\right)
```

```latex
s_{i,t,h}
=
\sum_{k=1}^{K} g_{i,t,h,k}
\left(w_{k,h}^{\top}\tilde z_{i,t}+b_{k,h}\right)
```

```latex
\operatorname{RankIC}_h =
\frac{1}{|\mathcal T_h|}
\sum_{t \in \mathcal T_h}
\operatorname{Spearman}
\left(
\{s_{i,t,h}\}_{i\in U_t},
\{y_{i,t,h}\}_{i\in U_t}
\right)
```

### 公式旁边解释文字

```text
The adapter scale alpha controls how strongly industry information shifts the shared TSFM representation.

The soft expert weights g allow each stock to use a mixture of experts instead of a hard industry route.

The final metric is RankIC, so the model is judged by same-date ordering rather than absolute price error.
```

## 10. 右栏 Section G: Experiments

这是右栏下半部分。表格要用论文原表格截图，最好和论文里完全一致。

### 标题

```text
Experiments
```

### Setup 文字

```text
Dataset: daily Chinese A-share OHLCV/K-line data, fixed cutoff at 2026-06-05.

Main split: chronological train/validation/test. Hyperparameters and horizon selectors are chosen on validation dates only.

Metric: date-wise Spearman RankIC for h5, h20, and h30 future returns. Higher is better.
```

### 必放表格 1: 主结果表

用论文 Table 3 / main compact results。海报里建议标题写：

```text
Main all-A 300 RankIC results
```

核心信息：

```text
IC-MoE PatchTST reaches 0.1166 / 0.1549 / 0.1549 RankIC on h5 / h20 / h30.
It improves the strongest non-adapter PatchTST by 5.9%, 14.8%, and 11.5%.
```

如果用当前论文裁剪图，可以使用：

```text
outputs/019e07e2-1ebf-7a51-83cf-f76cab030a10/presentations/tsfm-finance-poster/assets/paper_tables/table3_main_rankic.png
```

或者从论文 PDF 重新裁一张主结果表。

### 必放表格 2: Methodological gains

用论文 Table 4。海报里建议标题写：

```text
Relative methodological gains
```

核心信息：

```text
The improvement is methodological, not just a raw score. IC-MoE gives +11.1% macro RankIC over the strongest PatchTST branch, +32.4% over DLinear, and +28.5% over Ridge K-line features.
```

当前裁剪图：

```text
outputs/019e07e2-1ebf-7a51-83cf-f76cab030a10/presentations/tsfm-finance-poster/assets/paper_tables/table4_relative_gains.png
```

### 必放表格 3: Transformer-MoE / capacity

用论文 Table 6。海报里建议标题写：

```text
Transformer-MoE and capacity ablations
```

核心信息：

```text
Increasing Transformer width helps h20/h30 but not h5. The final adapter adds only a small number of parameters over no-condition MoE, so the gain is better explained by financial conditioning than by raw model size.
```

当前裁剪图：

```text
outputs/019e07e2-1ebf-7a51-83cf-f76cab030a10/presentations/tsfm-finance-poster/assets/paper_tables/table6_capacity.png
```

### 必放表格 4: Sector-neutral audit

用论文 Table 7。海报里建议标题写：

```text
Sector-neutral RankIC audit
```

核心信息：

```text
Sector-neutral scoring retains 95.6% of the raw IC-MoE signal, indicating that the improvement is not only a broad industry bet.
```

当前裁剪图：

```text
outputs/019e07e2-1ebf-7a51-83cf-f76cab030a10/presentations/tsfm-finance-poster/assets/paper_tables/table7_sector_neutral.png
```

## 11. 右栏 Section H: Final Claim / Takeaways

放在右栏底部，像参考海报最下面的实验总结。

### 直接放的英文文字

```text
Key takeaways.

1. Same-date RankIC is a more task-aligned benchmark for stock selection than ordinary price MAE.

2. IC-MoE PatchTST improves the strongest retrained PatchTST baseline by 11.1% macro RankIC.

3. The gain survives sector-neutral auditing, retaining 95.6% of the raw ranking signal.

4. More data and larger models are not automatically better under fixed compute; financial conditioning and validation matter.

5. Public Kronos transfer is positive but not enough in this local A-share setting, which supports the need for local task/domain adaptation.
```

## 12. 最推荐的海报内容顺序

如果你只想做一版最清楚的 poster，按这个顺序放：

1. Header: title + Hao Lou + SJTU logo。
2. Left top: Background + two K-line images。
3. Left middle: Terminologies + Task and Benchmark。
4. Left bottom: Challenges + scale/sector audit mini-figures。
5. Right top: Our Approach + architecture diagram。
6. Right middle: Core Formulas。
7. Right bottom: Experiments with Table 3, Table 4, Table 6, Table 7。
8. Bottom: Key takeaways + “Academic use only; not investment advice.”

## 13. 不建议放的内容

这些内容论文里可以有，海报里不要占太多空间：

- 不要列太多 Pxx 实验编号。
- 不要把 Bitcoin / TimesFM / Chronos 写成主结果，只作为 external reference 小字提一下。
- 不要写“我们打败 Kronos”这种话。更严谨的说法是：public Kronos direct transfer is positive but weaker than local task adaptation on the matched A-share h12 check。
- 不要放过多内部失败路线，如 HGB、ETF 推荐、实盘选股等；这会让老师误解项目目标。
- 不要把 RankIC 当成“明天涨跌准确率”；它是同一天横截面排序质量。

## 14. 一段可以放在 poster 摘要位置的短文

如果你需要一个非常短的 poster abstract，可以放这个：

```text
We study financial time-series foundation model adaptation for Chinese A-share return ranking. Instead of evaluating ordinary price forecasting error, we build an all-A 300 same-date RankIC benchmark and propose IC-MoE PatchTST, a shared patched Transformer with an industry-conditioned residual adapter and soft expert heads. The model improves the strongest non-adapter PatchTST baseline by 11.1% macro RankIC and retains 95.6% of its raw signal after sector-neutral scoring. The result suggests that task-aligned ranking objectives and lightweight financial conditioning can materially improve TSFM performance under limited compute.
```

## 15. 一句话答辩版本

如果老师问“你的创新点是什么”，可以这样说：

```text
Our main innovation is not simply making the Transformer bigger. We adapt a shared PatchTST time-series backbone to stock ranking by injecting industry information as a lightweight hidden-state residual and using soft expert heads for different horizons. The benchmark is also designed around same-date RankIC, so all baselines are compared under the same dates, assets, and return labels.
```
