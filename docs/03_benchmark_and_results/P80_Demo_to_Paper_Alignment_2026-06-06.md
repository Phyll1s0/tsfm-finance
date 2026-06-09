# P80 Demo-to-paper Alignment

更新时间：2026-06-06

数据截止：2026-06-05。

本文件把最终 demo 展示顺序、论文图表编号、答辩讲述顺序和提交清单对齐。目标是：老师打开 demo 时看到的每个核心数字，都能在论文正文或 appendix 中找到同口径来源。

## A. 最终展示顺序

| 顺序 | demo 页面 | 论文对应位置 | 讲述目的 |
|---:|---|---|---|
| 1 | `demo/p61_teacher_benchmark_card.html` | P75 Figure 1、Table 1、Table 2、Table 6；P76 摘要/实验总览 | 先告诉老师：本文不是随便预测股票，而是在统一 benchmark 下比较 TSFM/Kronos/PatchTST/strong baseline |
| 2 | `demo/p56_benchmark_dashboard.html` | P75 Table 1、Table 2、Table 5；P78 Appendix C/F | 展示 benchmark 层次：RankIC、WQL、OHLC、volatility，不只看单一指标 |
| 3 | `demo/p70_h12_residual_adapter_demo.html` | P75 Table 3；P76 6.4；P78 Appendix C/D/G；P79 C8 | 展示业界模型同窗口对照：Kronos-small/base direct transfer 有正信号，但需要 A 股任务适配 |
| 4 | `demo/p55_etf_watchlist_scorer_demo.html` | P75 Table 6；P76 ETF 应用扩展；P79 C9 | 展示项目不是只停留在论文数字，还能覆盖用户关注 ETF/fund 主题池 |
| 5 | `demo/p53_tsfm_teacher_demo.html` | P75 Table 4；P76 5.3/6.3；P79 C5/C6 | 展示 Chronos/Kronos-style token 分支：纯 token LM 弱，return-aware adapter 变强 |
| 6 | `demo/p58_multiresolution_gate_demo.html` | P75 Table 6；P76 5.4；P79 C7 | 作为可选补充，说明长上下文从负结果转为 gate/residual 创新 |

默认入口：`demo/index.html` 应指向第 1 个页面 `p61_teacher_benchmark_card.html`，让答辩从 teacher-friendly benchmark card 开始。

## B. Demo 数字与论文表格映射

| 数字/结论 | demo | 论文/附录来源 | 是否可展示 |
|---|---|---|---|
| P60 PatchTST h5/h20/h30 = 0.110129/0.134906/0.139007 | P61/P56 | P75 Table 2；P76 6.1；P74 主表 | 可作为主结果 |
| Ridge = 0.099169/0.118418/0.114400；DLinear = 0.097202/0.108891/0.115999 | P61/P56 | P75 Table 2；P76 6.1 | 可作为强 baseline 对照 |
| P52 token LM = 0.038162/0.037824/0.036783 | P53/P56 | P75 Table 4；P78 Negative Results | 可作为负结果 |
| P53.13.7 weighted=0.075281 | P53 | P75 Table 4；P76 6.3 | 可作为 token adapter 正结果 |
| P64 h12 Kronos-small=0.057195、Kronos-base=0.052138 | P70 | P75 Table 3a；P76 6.4 | 可作为 direct transfer 正信号 |
| P70 exact common residual-Ridge=0.103189 vs Kronos-small=0.052370/base=0.033989 | P70 | P75 Table 3b；P79 C8 | 可作为局部同窗口优势，但必须保守表述 |
| P60.2m frozen mean net=0.015861 | P61 | P75 Figure 3；P79 C4 | 可展示为 research simulation |
| P55 purged h5/h20/h30=0.034743/0.078112/0.070948 | P55 | P75 Table 6；P79 C9 | 可作为 ETF coverage 结果 |
| P71 audit = 17 PASS / 1 WARN / 0 FAIL / 0 MISSING | P61/P56 或口头 | P78 Appendix A；P79 C10 | 可用于增强可信度 |
| P70 last20 fails | P70 | P78 Appendix G；P79 禁止表述 | 必须作为边界展示 |

## C. 5 分钟答辩讲述流

1. 开场：为什么这个 benchmark 重要。
   - 打开 P61。
   - 讲 TimesFM、Chronos、Kronos 的原任务不同，所以不能硬拼论文原始 SOTA 数字。

2. 主结果：连续 PatchTST / Patch Transformer 是最终 TSFM 主线。
   - 切 P56。
   - 强调同日期、同股票池、同 horizon，P60 PatchTST rank ensemble 超过 Ridge/DLinear/P51/P52/P53。

3. 业界模型对照：Kronos 公开 direct transfer。
   - 切 P70。
   - 讲“不是说我们打败完整 Kronos，而是在同一 A 股 h12 direct-transfer benchmark 上做严谨对照”。

4. 创新点：token adapter 和 horizon adaptation。
   - 切 P53。
   - 讲纯 token LM 弱，return-aware/horizon-aware adapter 变强，说明借鉴论文思想需要任务适配。

5. 应用展示：ETF/fund 主题池。
   - 切 P55。
   - 讲 theme-aware / ETF-specific scorer 让 demo 更贴近真实金融资产分类，但不构成投资建议。

6. 收束：claim boundary。
   - 回到 P61 或口头引用 P79。
   - 强调非实盘、非完整 SOTA、数据截止 2026-06-05、P70 last20 失败保留。

## D. 最终提交材料对齐

| 材料 | 当前定位 | 与 demo 的关系 |
|---|---|---|
| `P76_Final_Paper_Draft_2026-06-06.md` | 论文正文第一版 | 所有 demo 主数字应能在正文或 P75/P78/P79 中找到 |
| `P75_Result_Visualization_Pack_2026-06-06.md` | 图表来源包 | demo 中的主表和图编号来自这里 |
| `P78_Benchmark_Correctness_Appendix_2026-06-06.md` | benchmark correctness appendix | 回答“实验是否严谨、有没有泄漏” |
| `P79_Claim_Control_Table_2026-06-06.md` | claim control | 回答“到底能不能说超过 Kronos / 能不能实盘” |
| `最终提交清单_2026-06-06.md` | 提交前核对表 | 已更新为 P73-P80 论文交付口径 |
| `demo/index.html` | 默认 demo 入口 | 已切换到 P61 teacher benchmark card |

## E. Demo QA 状态

文件存在性检查：

| demo | status |
|---|---|
| `demo/index.html` | exists |
| `demo/p61_teacher_benchmark_card.html` | exists |
| `demo/p56_benchmark_dashboard.html` | exists |
| `demo/p70_h12_residual_adapter_demo.html` | exists |
| `demo/p55_etf_watchlist_scorer_demo.html` | exists |
| `demo/p53_tsfm_teacher_demo.html` | exists |
| `demo/p58_multiresolution_gate_demo.html` | exists |

视觉 QA 口径：

1. 本轮 P80 修改只改变默认入口和材料映射，不重写各 demo 页面主体。
2. 已通过本地 `http://127.0.0.1:8765/index.html` 做入口检查：页面自动跳转到 `/p61_teacher_benchmark_card.html`，标题为 `P61 TSFM 金融 Benchmark 展示页`，H1 为 `有限算力下的金融 TSFM：从论文思想到 A 股同测试集 benchmark`。
3. 如果最终要录屏或现场展示，应优先检查 P61/P56/P70/P55/P53 五个页面；旧 P36 demo 不再作为阻塞项。

## F. 一句话总结

最终展示不是“推荐某几只股票”，而是展示一个严谨的金融 TSFM 研究系统：从 benchmark 设计开始，用同测试集比较 PatchTST、token adapter、Kronos direct transfer 和强 baseline，再用投资仿真、负结果和 claim control 把结论收住。
