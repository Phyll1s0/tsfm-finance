# P79 Paper Claim Control Table

更新时间：2026-06-06

数据截止：2026-06-05。

本表用于控制论文、答辩和 demo 中的表述边界。核心原则是：可以强硬地展示同 benchmark 下的正结果，但不能把局部同测试集优势写成完整 TimesFM / Chronos / Kronos SOTA。

## A. Claim Control Summary

| claim id | 允许写的结论 | 证据 | 推荐表述 | 禁止外推 |
|---|---|---|---|---|
| C1 | 本文构建了统一 A 股金融 TSFM benchmark | P73/P75/P78；all-A 300 same-date RankIC、WQL、OHLC、volatility、h12 direct transfer、investment simulation | 本文不是直接混比原论文分数，而是在同日期、同股票池、同 horizon 下比较不同建模思想 | 不能说本文 benchmark 等同于 TimesFM/Chronos/Kronos 原论文完整 benchmark |
| C2 | P60 PatchTST rank ensemble 是当前 all-A 300 h5/h20/h30 主结果 | tiny h5=0.110129；dm32 h20=0.134906、h30=0.139007；Ridge=0.099169/0.118418/0.114400；DLinear=0.097202/0.108891/0.115999 | 在本文统一 A 股 common-date RankIC benchmark 上，PatchTST rank ensemble 超过 Ridge K-line、DLinear 和早期 Patch Transformer/token 分支 | 不能说 Transformer 永远超过简单因子；h12 reversal_40 仍很强 |
| C3 | horizon-specific capacity 是必要的 | h5 tiny rank-mean=0.110129；h20/h30 dm32=0.134906/0.139007 | 短线和中长线的最优容量不同，最终系统应做 horizon-aware selection | 不能写成一个模型可以覆盖所有周期和市场状态 |
| C4 | dev-locked selector 能把 RankIC 转成研究型组合仿真正结果 | P60.2m/P60.5：all/frozen mean net 为正；frozen mean net=0.015861；negative horizon count=0 | 在 10bps 成本、nonoverlap、top20/top-bottom20 设置下，locked selector 产生正的历史研究仿真表现 | 不能写成实盘收益；h20/h30 frozen nonoverlap 窗口只有 6/4 |
| C5 | 纯 next-token LM 与收益排序目标错配 | P52 token LM h5/h20/h30=0.038162/0.037824/0.036783 | Kronos/Chronos-style tokenization 直接迁移到 RankIC 任务时需要 return-aware 适配 | 不能说 token LM 已经解决 A 股排序 |
| C6 | return-aware / horizon-aware token adapter 有效，但不是最终最强主线 | P53.11 weighted=0.066711；official Kronos tokenizer adapter weighted=0.054244；P53.13.7 weighted=0.075281 | 任务适配 token adapter 明显强于纯 token LM 和 official tokenizer direct adapter，是贴近 Chronos/Kronos 思想的结构创新 | 不能说 P53 token branch 超过 P60 PatchTST 主结果 |
| C7 | multi-resolution context gate 是从负结果中形成的结构创新 | P57 long-context direct weak；P57.8 weighted=0.070192；P58.1 weighted=0.070514 | 长上下文不适合直接堆到预测头，但可作为 short-context residual/gate 信息源 | 不能说长上下文 gate 是全局最强模型 |
| C8 | P70 h12 residual adapter 可超过公开 Kronos direct transfer 的部分口径 | P64 n24：Kronos-small=0.057195、Kronos-base=0.052138；P70 exact common residual-Ridge=0.103189 vs small=0.052370/base=0.033989；post-lock residual-DLinear=0.094046 vs DLinear=0.086123 | 在本文 A 股 h12 同窗口 benchmark 上，公开 Kronos-small/base direct transfer 有正信号，但不是无条件最优；任务适配 residual adapter 可进一步提升 | 不能说超过完整 Kronos-large 或 Kronos 论文 SOTA；P70 last20 仍失败 |
| C9 | ETF-specific scorer 是应用覆盖层 | P55 purged h5/h20/h30=0.034743/0.078112/0.070948 | ETF/fund 关注池需要按主题和流动性做单独 adapter，不能简单套股票主模型 | 不能说 P55 是完整 ETF 大模型重训 |
| C10 | benchmark correctness audit 是可信度贡献 | P71/P78：17 PASS / 1 WARN / 0 FAIL / 0 MISSING；test split crossing=0 | 本文从底层明细重算关键表，并公开唯一 WARN | 不能忽略 train/val h12 split crossing 风险 |

## B. 禁止表述与安全替代表述

| 不应说 | 为什么不严谨 | 安全替代表述 |
|---|---|---|
| 我们超过了 Kronos | Kronos 原论文包含更大模型、更大预训练数据和不同 benchmark；本文只跑公开 small/base direct transfer | 在本文 A 股 h12 同窗口 direct-transfer benchmark 上，部分本地 adapter 超过公开 Kronos-small/base direct transfer |
| 我们超过了 TimesFM / Chronos SOTA | 原论文任务是通用 forecasting / probabilistic forecasting，不是本文 all-A RankIC | 本文借鉴 TimesFM/Chronos 的建模与评价思想，并在本地 A 股 benchmark 中验证 |
| 模型可以用于实盘赚钱 | 只有历史 research simulation；没有真实成交、滑点、风控、容量和未来标签验证 | 本文只提供研究型排序与组合仿真结果，不构成投资建议 |
| RankIC 高就代表明天一定涨 | RankIC 是横截面相对排序，不是单票方向确定性预测 | RankIC 表示同一日期内得分排序与未来收益排序的相关性 |
| P70 已经解决近期 h12 预测 | P70 last20 是明确失败边界 | P70 平均 h12 有提升，但最新 tail 仍失败，说明 regime adaptation 仍未解决 |
| 纯 token LM 是最终主模型 | P52 RankIC 低于 PatchTST/Ridge/DLinear | token branch 是结构创新和 ablation 证据，最终主线仍是 PatchTST rank ensemble |
| Ridge/HGB 这些 baseline 不重要 | Ridge、DLinear、reversal 在多个任务很强 | 强 baseline 是论文可信度的一部分，也是解释模型优势边界的必要参照 |
| 我们开源全部数据和权重 | 全 A 原始行情、大 checkpoint、第三方 Kronos repo 不应直接混入发布 | 开源代码、脚本、配置、demo 和精选 summary；数据用下载脚本复现 |

## C. 论文中建议使用的中文句子

### C.1 主结果句

```text
在 all-A 300 common-date 横截面 RankIC benchmark 上，P60 PatchTST rank-mean ensemble 在 h5/h20/h30 上取得 0.110129/0.134906/0.139007 的最优或接近最优结果，超过 Ridge K-line、DLinear 和早期 token/Transformer 分支。
```

### C.2 Kronos 对照句

```text
本文不声称超过 Kronos 原论文完整 SOTA。我们只比较公开可运行的 Kronos-small/base direct transfer，并发现它们在 A 股 h12 上有正信号，但并非无条件最优；经过本地 residual adapter 后，部分同窗口结果超过 small/base direct transfer。
```

### C.3 投资仿真句

```text
P60 locked selector 在 10bps 成本和 nonoverlap 设置下得到正的历史研究仿真表现，但该结果不包含真实成交、滑点、容量和未来实时验证，因此不能解释为实盘收益承诺。
```

### C.4 负结果句

```text
本文保留纯 token LM 排序弱、long-context direct degrade、h12 last20 失败和 reversal_40 强 baseline 等负结果，因为这些结果限定了模型适用范围，也说明金融 TSFM 迁移需要任务适配而不是简单套用大模型。
```

## D. 答辩时的快速问答边界

| 老师可能问 | 可以回答 |
|---|---|
| 你们到底有没有打败 Kronos？ | 没有声称打败完整 Kronos。我们在同一 A 股 h12 direct-transfer benchmark 上，对公开 Kronos-small/base 做了严谨对照，并在部分本地 adapter 口径上超过它们。 |
| 为什么简单 Ridge / reversal 这么强？ | 金融横截面任务里历史 K线统计和市场 regime 很强，强 baseline 正是 benchmark 必须保留的原因；这也避免我们高估 Transformer。 |
| 为什么最终不是 token LM？ | Chronos/Kronos 的 token 思想有启发，但纯 next-token CE 与未来收益排序目标不一致；加入 return-aware/horizon-aware adapter 后变强，但仍低于连续 PatchTST 主线。 |
| 这个能不能买股票？ | 不能直接作为投资建议。本文目标是机器学习 benchmark 和模型迁移实验，投资仿真只用于验证排序信号在历史研究环境中的可用性。 |
| 创新点在哪里？ | 统一 A 股金融 TSFM benchmark、PatchTST rank ensemble+horizon selector、return-aware token adapter、asymmetric short-leg loss、h12 residual adapter 和 correctness audit。 |

## E. 最终 claim 等级

| 等级 | 内容 | 是否进入摘要 |
|---|---|---|
| 主 claim | 统一 benchmark + P60 PatchTST rank ensemble 主结果 | 是 |
| 主 claim | return-aware / horizon-aware token adapter 证明 token 思想需任务适配 | 是 |
| 主 claim | dev-locked investment simulation 把排序信号转成研究型组合审计 | 是，但必须写 research simulation |
| 辅助 claim | P70 residual adapter 局部超过 Kronos direct transfer | 可写在实验和讨论，不建议放成摘要第一句 |
| 辅助 claim | ETF-specific scorer 扩展到关注池/主题资产 | 可写在应用扩展 |
| 边界 claim | P71/P78 correctness audit 和 negative results | 应写在 appendix / discussion |
