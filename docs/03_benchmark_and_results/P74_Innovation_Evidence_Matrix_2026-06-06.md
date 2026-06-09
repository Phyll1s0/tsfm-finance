# P74 Innovation Evidence Matrix

更新时间：2026-06-06

本文数据截止：2026-06-05。

本文件用于把项目的创新点从“想法列表”整理成“论文证据矩阵”。每个创新点都必须回答六个问题：

1. 它从哪篇论文或哪次失败实验得到启发？
2. 我们到底改了什么？
3. 它解决哪个金融 TSFM 问题？
4. 现有实验数字支持到什么程度？
5. 论文里可以怎么说？
6. 论文里绝对不能怎么说？

核心原则：宁可把边界讲清楚，也不要把一个局部正结果写成全局 SOTA。

## 1. 一页版结论

目前最适合写入论文主线的创新不是单个超大模型，而是一套有限算力下的金融 TSFM 研究框架：

```text
统一 A 股 benchmark
-> PatchTST / Patch Transformer 连续 K线表征
-> return-aware / horizon-aware token adapter
-> horizon-specific capacity 与 dev-locked selector
-> Qlib-style 投资仿真与 short-leg 失败诊断
-> Kronos direct transfer 同窗口对照和 residual adaptation
```

最稳的主结果来自 P60 PatchTST rank ensemble：

| 模型 | h5 RankIC | h20 RankIC | h30 RankIC | 论文定位 |
|---|---:|---:|---:|---|
| P60 PatchTST tiny rank-mean ensemble | 0.110129 | 0.130091 | 0.127746 | h5 最强，小容量适合短线 |
| P60 PatchTST dm32 rank-mean ensemble | 0.108277 | 0.134906 | 0.139007 | h20/h30 最强，macro 主模型 |
| Ridge K-line | 0.099169 | 0.118418 | 0.114400 | 必须超过的强 tabular baseline |
| DLinear | 0.097202 | 0.108891 | 0.115999 | 必须保留的论文级线性 baseline |
| P53 token adapter ensemble | 0.067735 | 0.079889 | 0.088785 | Kronos-style token branch，有正信号但非全局最强 |

最重要的边界也已经明确：

| 边界 | 证据 | 论文写法 |
|---|---|---|
| 不能声称超过完整 Kronos / TimesFM / Chronos SOTA | 原论文数据集、任务和指标不同 | 只能说在本文统一 A 股 benchmark 下比较 |
| 不能声称可直接实盘 | frozen tail、last20、short leg 都有失败段 | 写成 research simulation / historical audit |
| 不能忽略强简单因子 | P64 n24 reversal_40=0.081169，高于多数学到的 h12 模型 | 把简单因子作为 failure boundary，而不是删掉 |
| 不能把 token LM 写成已解决 | P52 token LM h5/h20/h30=0.038162/0.037824/0.036783 | 写成 next-token CE 与收益排序存在错配 |

## 2. 创新点证据矩阵

### 2.1 分层同测试集 benchmark

| 项目 | 内容 |
|---|---|
| 研究问题 | 如何公平比较 TimesFM、Chronos、Kronos 和本项目，而不是把不同数据集上的论文分数硬拼？ |
| 借鉴来源 | TimesFM 的通用 forecasting，Chronos 的 WQL/MASE 概率预测，Kronos 的金融 RankIC/OHLC/volatility/investment simulation |
| 我们的设计 | 建立 all-A 300 same-date RankIC 主 benchmark，并补充 Bitcoin forecasting、Chronos-style WQL、Kronos-style OHLC/volatility、Kronos h12 same-window direct transfer、Qlib-style investment simulation |
| 核心证据 | P56/P60 固定 552 个 common test dates、约 299 只股票/日；P63/P64 固定 h12 same-window；P71 审计 17 PASS / 1 WARN / 0 FAIL / 0 MISSING |
| 论文 claim | 本文提出一个课程算力可复现的 A 股金融 TSFM 分层 benchmark，使不同建模思想能在同任务、同日期、同股票池下比较 |
| 不能写 | 不能说这个 benchmark 等同于原论文 SOTA benchmark；不能把不同数据集上的原始 SOTA 数字直接混比 |
| P75 展示 | Table 1 benchmark 对齐表；Appendix benchmark correctness audit |

### 2.2 PatchTST seed-rank ensemble

| 项目 | 内容 |
|---|---|
| 研究问题 | 连续 K线 Transformer 在 A 股横截面收益排序上能否超过 Ridge/DLinear/P51/P52/P53？ |
| 借鉴来源 | PatchTST / TimesFM 风格的连续时间序列表征；金融 RankIC 需要同日横截面排序 |
| 我们的设计 | 训练 tiny 与 dm32 PatchTST，多 seed 输出先转同日 centered rank，再做 rank-mean ensemble，减少不同 seed 分数尺度不一致 |
| 核心证据 | tiny ensemble h5/h20/h30=0.110129/0.130091/0.127746；dm32 ensemble=0.108277/0.134906/0.139007；均高于 Ridge=0.099169/0.118418/0.114400 与 DLinear=0.097202/0.108891/0.115999 |
| 论文 claim | PatchTST rank ensemble 是当前 all-A 300 h5/h20/h30 主结果，说明连续 K线 Transformer 在本任务上强于主要本地 baseline |
| 不能写 | 不能写成“Transformer 一定强于所有因子”；h12 上 reversal_40 仍很强，且 frozen tail 明显下降 |
| P75 展示 | Table 2 all-A 300 RankIC 主表；Figure 2 horizon capacity 图 |

### 2.3 Horizon-specific capacity and dev-locked selector

| 项目 | 内容 |
|---|---|
| 研究问题 | 一个模型是否能同时最优预测 h5/h20/h30？ |
| 借鉴来源 | 多周期 forecasting；Kronos/金融研究中不同 horizon 的 alpha 来源不同 |
| 我们的设计 | h5 采用 tiny rank ensemble，中长线采用 dm32 或 date-rank fine-tune；策略层只用 dev_test 锁定模型与 long-only/long-short，再评估 frozen_tail |
| 核心证据 | h5 tiny=0.110129 高于 dm32=0.108277；h20/h30 dm32=0.134906/0.139007 高于 tiny=0.130091/0.127746。P60.2m dev_mean_net_selector 全测试 mean net=0.022464，frozen_tail_120 mean net=0.015861，negative horizon count=0 |
| 论文 claim | 本项目证明了短线和中长线需要不同容量/目标校准；最终系统是 horizon-aware selector，而不是一个模型包打天下 |
| 不能写 | 不能说 selector 已经可实盘；frozen h20/h30 nonoverlap 窗口只有 6/4，IR 不能过度解释 |
| P75 展示 | Figure 2 horizon capacity；Figure 3 locked investment simulation |

### 2.4 Return-aware / horizon-aware tokenizer

| 项目 | 内容 |
|---|---|
| 研究问题 | Chronos/Kronos 式 tokenization 是否直接适合 A 股收益排序？ |
| 借鉴来源 | Chronos 把数值量化为 token 并用 T5 + cross-entropy；Kronos 使用金融 K线 tokenizer 和 autoregressive token prediction |
| 我们的设计 | 从 P52 deterministic token LM 出发，加入 learned tokenizer、future-return auxiliary head、horizon-conditioned cached adapter、1000-pool domain adaptation 和 multi-seed rank ensemble |
| 核心证据 | P52 token LM probe h5/h20/h30=0.038162/0.037824/0.036783；P53.11 return-aware cached adapter weighted=0.066711；official Kronos tokenizer adapter weighted=0.054244；P53.13.7 rank-mean ensemble weighted=0.075281 |
| 论文 claim | 单纯 next-token CE 与收益排序目标存在错配；return-aware / horizon-aware token adapter 更适合 A 股 multi-horizon ranking |
| 不能写 | 不能说已经复现完整 Kronos tokenizer/decoder 训练；也不能说 P53 token branch 超过 P60 PatchTST 主结果 |
| P75 展示 | Table 4 token adapter ablation |

### 2.5 Multi-resolution context gate

| 项目 | 内容 |
|---|---|
| 研究问题 | 更长上下文是否一定提升金融 TSFM？ |
| 借鉴来源 | 长上下文 TSFM / foundation model scaling 思想；金融里长周期 regime 可能有用，但直接堆上下文可能过拟合 |
| 我们的设计 | 不把长 context 当主预测器，而是在 validation 上选择 short context、long context 或 residual gate；每个 horizon 单独选择 |
| 核心证据 | P57 long context 直接预测退化：P57 P51 context240 h5/h20/h30=0.048805/0.060629/0.063648，明显低于 context60 主线；P57.8 val-selected gate weighted=0.070192，高于 short_only=0.065522 与 long_only=0.046014；P58.1 horizon-specific gate weighted=0.070514 |
| 论文 claim | 长上下文不是越长越好，但可作为 residual/gate 信息源；这是一条从负结果中形成的结构创新 |
| 不能写 | 不能写成 multi-resolution gate 是全局最强；它只提升 P53 single/token branch，不替代 P60 PatchTST |
| P75 展示 | token/context ablation 图；负结果到正结果的流程图 |

### 2.6 Dev-locked investment selector

| 项目 | 内容 |
|---|---|
| 研究问题 | 高 RankIC 是否能转化为成本后的组合表现？ |
| 借鉴来源 | Kronos / Qlib investment simulation；金融模型不能只报告统计相关性 |
| 我们的设计 | 用 P60.2m 在 dev_test 锁定 h5/h20/h30 的模型和 long-only/long-short 策略；在 all 与 frozen_tail_120 上评估 top20、top/bottom20、10bps 成本、nonoverlap、turnover、drawdown |
| 核心证据 | locked policy all: h5/h20/h30 AER=0.457981/0.273528/0.307421；frozen_tail_120 AER=0.036715/0.188319/0.268033。全测试 h20 long-short max drawdown=-0.025512，IR=11.012202 |
| 论文 claim | RankIC 不是孤立指标，P60 主结果能在研究型组合仿真中转成正的成本后表现 |
| 不能写 | 不能写成真实可交易收益；h20/h30 frozen windows 只有 6/4，且 h5 frozen long-short 很弱 |
| P75 展示 | Figure 3 investment simulation；Table locked policy |

### 2.7 Asymmetric short-leg rank loss

| 项目 | 内容 |
|---|---|
| 研究问题 | 为什么 RankIC 高但 long-short 在近期会失败？ |
| 借鉴来源 | 金融 long-short 组合的 top leg / bottom leg 失效诊断；不是直接来自某篇 TSFM，而是来自 P60.6 的失败审计 |
| 我们的设计 | 拆解 long leg 与 short leg，发现 bottom basket 更不稳；在 pairwise rank loss 中对 bottom-tail pair 加权，训练 asymmetric short-leg 分支 |
| 核心证据 | P60.6 h5 frozen 坏窗口中 bad short fail rate=91.67%，h30 frozen short positive rate=25.00%。P60.8 asym-short ensemble frozen long-short mean net h5/h20/h30=0.000980/0.016827/0.013800，高于 date-rank 的 0.000728/0.015702/0.008601 |
| 论文 claim | 我们不仅调模型容量，还根据金融失败模式改训练目标；asymmetric short-leg loss 能改善一部分 frozen 多空失败 |
| 不能写 | 不能把它写成默认主模型；加入 selector 后 frozen mean=0.015136，略低于原 P60.2m=0.015861 |
| P75 展示 | Figure 4 short-leg failure and asymmetric loss |

### 2.8 H12 residual adapter and Kronos direct transfer comparison

| 项目 | 内容 |
|---|---|
| 研究问题 | 公开 Kronos-small/base 直接迁移到 A 股 h12 是否自动最优？如果不最优，应如何做 task/domain adaptation？ |
| 借鉴来源 | Kronos 的金融 K线 foundation model 和 RankIC/investment benchmark |
| 我们的设计 | 固定 all-A 300 h12 same-window，比较 Kronos-small/base、Ridge、DLinear、PatchTST、reversal，并训练 residual rank adapter 在 post-lock 上评估 |
| 核心证据 | P64 n24: reversal_40=0.081169，Ridge=0.065556，DLinear=0.060017，Kronos-small=0.057195，PatchTST seed2026=0.056216，Kronos-base=0.052138。P70 post-lock residual-DLinear RankIC=0.094046，高于 DLinear=0.086123；exact common 11-window residual-Ridge=0.103189，高于 Kronos-small=0.052370/base=0.033989 |
| 论文 claim | 公开 Kronos direct transfer 有正信号，但在 A 股 h12 扩窗 benchmark 上不是无条件最优；任务适配 residual adapter 可以进一步提升 |
| 不能写 | 不能说超过完整 Kronos-large 或 Kronos 论文 SOTA；P70 last20 仍失败，不能写成可部署策略 |
| P75 展示 | Table 3 Kronos direct transfer 对照；P70 residual adapter 表 |

### 2.9 ETF-specific theme scorer

| 项目 | 内容 |
|---|---|
| 研究问题 | 股票模型如何覆盖用户关注池中大量 ETF/fund，并避免股票/ETF 口径混乱？ |
| 借鉴来源 | 金融行业/主题条件化；ETF 的风险暴露和个股不同 |
| 我们的设计 | 对 37 个 ETF/fund 单独读取 yfinance OHLCV，按 `configs/stock_universes.csv` 拆成 9 个粗主题，训练 ETF-specific rank adapter，并输出风险标记 |
| 核心证据 | standard split RankIC h5/h20/h30=0.032554/0.079312/0.078397；purged/embargo 后 h5/h20/h30=0.034743/0.078112/0.070948，仍高于 trend/momentum/low-vol/reversal 等简单 ETF 因子 |
| 论文 claim | ETF scorer 是面向实际展示的覆盖层，说明系统能区分股票 alpha 与主题 ETF alpha |
| 不能写 | 不能说 P55 是完整 P53 token 模型在 ETF 上重训成功；它是轻量 ETF-specific adapter |
| P75 展示 | ETF coverage 表；demo 中单独展示 ETF/fund 分支 |

### 2.10 Benchmark correctness and claim control as research contribution

| 项目 | 内容 |
|---|---|
| 研究问题 | 学生项目如何避免“指标好看但不可复算、口径不一致、疑似泄漏”的问题？ |
| 借鉴来源 | 机器学习实验可复现性；金融 backtest 对 split / leakage / cost 的严格要求 |
| 我们的设计 | P71 审计重算 P56、P64、P69/P70、P60 DLinear、投资仿真；检查 reversal_40 是否未来泄漏；固定数据截止 2026-06-05 |
| 核心证据 | P71: 17 PASS / 1 WARN / 0 FAIL / 0 MISSING；唯一 WARN 是 train/val h12 标签窗口 crossing=6732，test crossing=0；reversal_40 重算完全匹配历史反转公式 |
| 论文 claim | 本项目把 benchmark 正确性审计作为最终论文的一部分，增强结果可信度 |
| 不能写 | 不能忽略 WARN；必须说明 train/val 边界污染风险和 test clean |
| P75/P78 展示 | Appendix correctness audit；claim control table |

## 3. 论文主创新点推荐排序

最终论文里不建议把所有创新点平均展开。推荐主次如下：

| 推荐层级 | 创新点 | 为什么放这里 |
|---|---|---|
| 主创新 1 | 统一 A 股金融 TSFM benchmark | 这是整篇论文严谨性的基础，也是老师最容易理解“为什么不能硬比 SOTA”的部分 |
| 主创新 2 | PatchTST seed-rank ensemble + horizon-specific selector | 这是最强主结果，数字最好，能直接支撑论文贡献 |
| 主创新 3 | return-aware / horizon-aware token adapter | 这是最贴近 Chronos/Kronos 思想迁移的结构创新，虽然不是全局最强，但研究价值高 |
| 主创新 4 | dev-locked investment selector + short-leg loss | 这是金融任务特色，能说明我们不只做预测，还分析组合风险和失败来源 |
| 辅助创新 | H12 residual adapter / Kronos direct transfer | 用于业界模型严谨对照，证明 direct transfer 不一定适配 A 股 |
| 应用扩展 | ETF-specific theme scorer | 用于 demo 和个人关注池覆盖，不宜喧宾夺主 |

## 4. P75 需要生成的图表

| 图表 | 必须出现的数字 | 用途 |
|---|---|---|
| Table 1 benchmark 对齐表 | TimesFM/Chronos/Kronos vs 本文任务 | 解释 benchmark 为什么重要 |
| Table 2 RankIC 主表 | P60 tiny/dm32、Ridge、DLinear、P51、P52、P53、P58 | 主结果 |
| Figure 2 horizon capacity | tiny h5=0.110129；dm32 h20/h30=0.134906/0.139007 | 展示短中长线模型差异 |
| Table 3 Kronos direct transfer | P64 n24 与 P70 exact common | 业界模型对照 |
| Table 4 token ablation | P52、P53.11、official tokenizer、P53.13.7 | 展示 tokenizer 创新 |
| Figure 3 investment simulation | P60.2m/P60.5 all/frozen AER、drawdown | 展示经济含义 |
| Figure 4 short-leg loss | P60.6 short failure、P60.8 asym 改善 | 展示失败驱动创新 |
| Appendix correctness | P71 17 PASS / 1 WARN | 实验可信度 |

## 5. 论文 claim 模板

推荐写法：

```text
在本文构建的 all-A 300 same-date benchmark 上，
PatchTST rank-mean ensemble 在 h5/h20/h30 上分别取得 0.110129/0.134906/0.139007 的最优或接近最优 RankIC。
进一步的 dev-locked investment simulation 显示，该排序信号可以转化为研究型 top20 / long-short 组合的正成本后表现。
同时，return-aware token adapter、horizon-specific selector 和 asymmetric short-leg loss 分别展示了
tokenization 对收益排序的任务适配、不同预测周期的容量差异，以及金融 long-short 失败模式驱动的训练目标改造。
```

保守写法：

```text
本文没有声称超过 TimesFM、Chronos 或 Kronos 在其原始数据集上的完整 SOTA。
相反，我们将公开可运行的 Kronos-small/base 放入统一 A 股 h12 direct-transfer benchmark 中，
证明直接迁移具有正信号但不是无条件最优，并展示了 A 股 task/domain adaptation 的必要性。
```

禁止写法：

```text
我们的模型超过了 Kronos。
我们的模型可以用于实盘交易。
我们的模型能预测明天某只股票一定上涨。
长上下文/大模型一定优于简单因子。
```

## 6. 还需要补实验吗？

按当前论文截止口径，P74 不要求新增训练。接下来最有价值的是结果整理和可视化，而不是继续盲目跑模型：

| 项目 | 是否需要新训练 | 原因 |
|---|---|---|
| all-A 300 RankIC 主表 | 否 | P56/P60 已有完整 common-date 结果 |
| Kronos h12 direct transfer | 否 | P63/P64/P70 已有 small/base 与 residual adapter |
| token adapter ablation | 否 | P52/P53/P53.5/P53.13.7 已够成表 |
| investment simulation | 否 | P60.2m/P60.5/P60.6/P60.8 已完整 |
| benchmark correctness appendix | 否 | P71 已完成 |
| ETF coverage | 否 | P55 已完成 |
| 未来真实标签回填 | 不进入本文 | 数据截止固定为 2026-06-05，只作为 future work |

下一步 P75 应优先把上表转成论文图表，而不是再开新训练分支。
