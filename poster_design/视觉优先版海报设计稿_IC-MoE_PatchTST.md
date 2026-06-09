# 视觉优先版海报设计稿：IC-MoE PatchTST

这个版本按“少文字、多图表”的 poster 思路来设计。原则是：**老师远看先看到图，近看再读少量解释**。每个 section 最多 1-3 行文字，核心信息用图片、表格、公式和箭头表达。

## 0. 总体布局

参考你给的例子，建议仍然用紫色标题栏 + 左右两栏，但每一块都要有视觉主体。

```text
┌──────────────────────────────────────────────┐
│ Title + Hao Lou + SJTU logo                  │
├──────────────────────┬───────────────────────┤
│ Background            │ Our Approach           │
│ 大市场截图             │ 模型结构图              │
│ Terminologies / Inputs│ 核心公式条              │
│ K-line/OHLCV小图标      │                       │
│ Task                  │                       │
│ ranking 示意图         │ Experiments            │
│                       │ 主结果表 + 提升图        │
│ Challenges            │ sector audit + scale图  │
│ 3个小图标/小图          │                       │
└──────────────────────┴───────────────────────┘
```

建议比例：

- 顶部标题栏：10% 高度。
- 左栏：45% 宽度。
- 右栏：50% 宽度。
- 左栏图片多，右栏方法图和表格多。

## 0.1 参考海报每个部分到底在写什么

我重新看了课程模板和你发的参考海报。它们的 section 不是随便起标题，而是有固定功能：

| 参考海报 section | 它实际在写什么 | 我们应该对应写什么 |
|---|---|---|
| Background | 先介绍问题所在的环境/系统是什么，再配一张直观场景图 | 介绍金融市场/金融时间序列是什么，配上证指数 K-line + 成交量图 |
| Terminologies | 解释读者不一定懂的领域词，保证后面能看懂 | 解释 K-line、OHLCV、future return、RankIC、industry group |
| Task | 用一句话定义项目目标 | 给定同一天多个股票的 K-line，输出 h5/h20/h30 ranking scores |
| Challenges | 解释为什么这个任务不简单，一般 2-3 个困难 | 非平稳噪声、强 baseline、行业暴露/过拟合、规模不一定带来提升 |
| Our Approach | 画方法框架图，然后说明训练/算法设计 | IC-MoE PatchTST: shared PatchTST backbone + industry residual + soft MoE heads |
| Experiments | 先写 setup，再放 results 表格/图 | all-A 300 benchmark、RankIC 指标、DLinear/Ridge/PatchTST/Kronos 对照、主结果表 |

所以我们的海报不要把 Background 写成“为什么选 RankIC”，也不要把 Task 写成论文摘要。参考海报的逻辑是：

```text
Background: 这个领域/系统是什么？
Terminologies: 有哪些专有名词？
Task: 我们要解决什么任务？
Challenges: 为什么难？
Our Approach: 我们怎么做？
Experiments: 怎么验证，结果如何？
```

按这个逻辑，我们的左栏应该更像“问题介绍”，右栏更像“方法和证据”。

## 1. 标题栏

主标题建议别太长：

```text
IC-MoE PatchTST for Financial Time-Series Modeling
```

副标题小一号：

```text
Industry-Conditioned Transformer Adaptation with Same-Date RankIC Evaluation
```

作者：

```text
Hao Lou, Shanghai Jiao Tong University
CS3308 Machine Learning Final Project
```

## 2. Background：只介绍金融市场复杂性，不展开 K-line

### 视觉主体

放一张大的金融市场图，占 Background 区域 60%-70%：

首选：

- 上证指数 K-line + 成交量，最好是自己画的干净图。

备选：

- A 股行业热力图。
- 指数走势 + 多行业涨跌分化图。

### 图片上或旁边放 3 个短标签

用小标签贴在图周围：

```text
Non-stationary regimes
```

```text
Noisy price-volume signals
```

```text
Industry rotation
```

### Background 文字只放这一句

```text
Financial markets are noisy, non-stationary systems shaped by price, volume, liquidity, sentiment, and industry cycles.
```

### 如果要和参考海报更像，Background 推荐写这一版

参考海报的 Background 是“先定义游戏是什么，再解释它为什么难”。我们这里也应该是“先定义金融时间序列是什么，再解释它为什么难”，不要一上来讲我们的模型。

可以直接放这段，长度和参考海报接近：

```text
Financial markets are dynamic systems where prices evolve through the interaction of supply, demand, liquidity, investor sentiment, and macroeconomic events. Each trading day produces K-line records that summarize open, high, low, close, and volume information.

Unlike many regular time series, market behavior changes across regimes. Similar price patterns may imply different outcomes under different volatility, volume, and industry conditions, making financial time-series modeling a challenging prediction problem.
```

如果版面太挤，就用短版：

```text
Financial markets are dynamic systems shaped by liquidity, investor sentiment, macro events, and industry cycles. Daily K-line records summarize open, high, low, close, and volume information.

Market behavior is noisy and non-stationary: similar price patterns may have different meanings under different volatility, volume, and regime conditions.
```

### Caption

```text
Market context: trend, volatility, volume, and regime shifts interact in financial time series.
```

### 这里到底要不要介绍 K-line？

**不要在 Background 里正式介绍 K-line。** Background 的作用是让老师先理解“金融市场为什么复杂”，所以这里只放市场截图和 1 句背景文字。

如果你用的背景图本身是 K-line，可以在图边上放一个很小的 callout，但不要展开讲：

```text
K-line view: price movement + moving averages + trading volume
```

真正的 K-line / OHLCV 概念放在下一块 `Terminologies / Inputs` 里。不要在 Background 里讲 benchmark、RankIC、stock ranking。这些放到 Task。

## 3. Terminologies / Inputs：用小图标解释必要概念

这一块很小，放在 Background 下面。它的作用是让不懂金融的老师能看懂后面的模型输入和指标。不要解释“股票是什么”，只解释和我们模型直接相关的概念。

参考海报的 Terminologies 会解释游戏里的 `General / Army / Land / City / Turn`。我们这里也应该解释“后面反复出现、老师不一定懂、并且和我们方法强相关”的术语。原来只写 K-line、OHLCV、Future return、RankIC 还不够，因为没有解释我们自己的 benchmark 语言。

### 视觉主体

建议做成 6 个小图标或小卡片，2x3 排列：

```text
[candlestick icon] K-line / OHLCV
[calendar icon]    Horizon
[formula icon]     Future return
[rank icon]        Same-date ranking
[correlation icon] RankIC
[sector icon]      Sector-neutral audit
```

### 可以直接放的文字

```text
K-line / OHLCV: daily candlestick record with open, high, low, close, and volume.
```

```text
Horizon h: future window to evaluate; we use h5, h20, and h30 trading days.
```

```text
Future return: log C_{t+h} - log C_t, the target used for ranking.
```

```text
Same-date ranking: compare many stocks on the same market date, not one isolated price curve.
```

```text
RankIC: Spearman correlation between predicted ranks and realized future-return ranks.
```

```text
Sector-neutral audit: recompute ranks inside industries to check whether the signal is only a sector bet.
```

### 这一块的排版建议

每个概念只保留一行，图标比文字更重要。你可以用 2x2 小格子放，不要写成一段。

如果版面还够，可以在这一块角落加 2-3 个小号 optional terms：

```text
All-A 300: the fixed 300-stock benchmark universe.
```

```text
Industry group: sector metadata used by IC-MoE.
```

```text
Macro RankIC: average RankIC over h5, h20, and h30.
```

这些 optional terms 不一定要放进主 2x3 术语块；如果空间紧张，把它们放到 Task / Experiments 里更自然。

## 4. Task：一句话定义任务 + ranking 流程图

参考海报的 Task 写法很短：它不是讲方法，也不是讲实验，而是直接说“我要 build 一个什么系统”。我们这里也应该这样写。

### Task 主文字，直接放这版

```text
Build a finance-aware time-series model that ranks A-share stocks on the same trading date by future relative return.
```

下面可以加一行更具体的输入输出：

```text
Input: OHLCV/K-line windows and industry metadata.
Output: h5 / h20 / h30 ranking scores for each stock.
```

如果想更像参考海报的简洁风格，可以只放这一版：

```text
Build a financial TSFM that compares many A-share K-line windows on the same date and ranks stocks by future relative return.
```

### 视觉主体

画一个流程图，不用真实股票截图。这个图比文字重要：

```text
Same date t

Stock windows:
X_A,t   X_B,t   X_C,t
  ↓       ↓       ↓
Shared model scores:
s_A=0.82  s_B=0.31  s_C=0.57
  ↓
Ranking:
A > C > B
  ↓
RankIC with future returns
```

### 图旁边的小标签

```text
same market date
```

```text
multi-stock comparison
```

```text
future-return ranking
```

这块要用图讲清楚“不是预测一条价格线，而是同一天给很多股票排序”。不要在 Task 里讲 IC-MoE 结构，也不要在这里列 DLinear/Kronos 结果；那些属于 Our Approach 和 Experiments。

我已经按这个目标画了一个可直接放进 poster 的 SVG 流程图：

```text
poster_design/task_same_date_ranking_flowchart.svg
```

如果你手动排版，Task 区域可以这样放：

```text
Build a financial TSFM that compares many A-share K-line windows on the same date and ranks stocks by future relative return.

[放 task_same_date_ranking_flowchart.svg]
```

## 5. Challenges：三个小图标 + 一行解释

不要写长段落。用三列小块：

### Challenge 1

图标/小图：一团噪声曲线或波动 K-line。

```text
Noisy labels
```

```text
Future returns are weak and unstable signals.
```

### Challenge 2

图标/小图：行业色块/热力图。

```text
Sector exposure
```

```text
A model may look strong by betting on one industry.
```

### Challenge 3

图标/小图：300 -> 1000 的箭头，但旁边下降。

```text
Scale is not free
```

```text
More assets can add regimes, liquidity noise, and validation risk.
```

## 6. Our Approach：最大的一张模型图

这块是海报视觉中心。图要占右栏上半部分的 45%-55%。

### 模型结构图

建议画成横向：

```text
OHLCV/K-line window
        ↓
Patch embedding
        ↓
Shared PatchTST Transformer
        ↓
hidden state z
        ↓
Industry-conditioned residual
z~ = z + alpha A(E(c))
        ↓
Soft MoE heads
        ↓
h5 score / h20 score / h30 score
```

### 图里必须突出三个创新标签

```text
Shared PatchTST backbone
```

```text
Industry-conditioned residual
```

```text
Soft MoE horizon heads
```

### Approach 文字只放两行

```text
IC-MoE PatchTST keeps one shared Transformer backbone and injects industry information as a lightweight hidden-state residual.
```

```text
Soft expert heads produce horizon-specific ranking scores without training isolated per-industry Transformers.
```

## 7. Core Formulas：做成一条公式带

不要放太多公式。最多 4 个，横向排列。

```latex
y_{i,t,h} = \log C_{i,t+h} - \log C_{i,t}
```

```latex
z_{i,t}=F_\theta(X_{i,t})
```

```latex
\tilde z_{i,t}=z_{i,t}+\alpha A(E(c_i))
```

```latex
s_{i,t,h}=\sum_k g_{i,t,h,k} f_{h,k}(\tilde z_{i,t})
```

公式下面用一句话：

```text
Industry metadata shifts the hidden representation; soft experts convert it into multi-horizon ranking scores.
```

## 8. Experiments：表格截图 + 提升图

这块不要写太多解释，直接放论文里的表和图。

### 必放视觉 1：主结果表

放论文主结果表截图。表格旁边放一个醒目的数字：

```text
+11.1%
macro RankIC over best PatchTST
```

小字：

```text
IC-MoE: 0.1166 / 0.1549 / 0.1549 on h5 / h20 / h30.
```

### 必放视觉 2：条形图

画 h5/h20/h30 三组柱状图：

- Best PatchTST
- IC-MoE PatchTST
- Sector-neutral IC-MoE

柱状图标题：

```text
Main RankIC Comparison
```

### 必放视觉 3：Relative gains 表

放论文 Table 4 截图，或者只做成小表：

```text
vs PatchTST: +11.1% macro
vs DLinear: +32.4% macro
vs Ridge: +28.5% macro
sector-neutral retained: 95.6%
```

## 9. Audits：用两个小图说明我们严谨

### Audit 1: Sector-neutral

放一个小表格或小色块图：

```text
Sector-neutral audit
retains 95.6% of raw signal
```

说明：

```text
The gain is not only a broad industry bet.
```

### Audit 2: Scale stress

放一个小横向 bar chart：

```text
all-A 300  macro 0.142
all-A 1000 macro 0.112
```

说明：

```text
More data is not automatically better under fixed compute.
```

## 10. Final Takeaway：底部只放三句话

放在右下角或底部横条上。

```text
Task-aligned ranking matters more than generic price forecasting.
```

```text
Industry-conditioned adaptation improves a shared PatchTST backbone.
```

```text
Sector-neutral and scale audits define the boundary of the claim.
```

底部红色小字：

```text
Academic research only; not investment advice.
```

## 11. 你实际制作时需要准备的图片清单

最少需要 6 个视觉对象：

1. **市场背景图**：上证指数 K-line + 成交量。
2. **Task ranking 示意图**：同一天多个股票窗口 -> scores -> ranking。
3. **模型结构图**：IC-MoE PatchTST architecture。
4. **公式带**：4 个核心公式。
5. **主结果表/论文截图**：Main all-A 300 RankIC results。
6. **结果柱状图**：PatchTST vs IC-MoE vs sector-neutral。

如果还有空间，再加：

7. Sector-neutral audit 小表。
8. Scale stress 小图。
9. Relative gains 小表。

## 12. 最终海报文字总量控制

整张 poster 的正文不要超过大约 220-300 个英文词。

每个 section 控制成：

- 标题：2-5 个词。
- 主解释：1-2 行。
- 图注：1 行。
- 数据结论：一个醒目的数字或短句。

也就是说，海报应该像：

```text
图 + 标签 + 公式 + 表格 + 关键数字
```

而不是：

```text
大段论文摘要 + 小图
```
