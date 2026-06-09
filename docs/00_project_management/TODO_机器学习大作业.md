# TODO 机器学习大作业

更新时间：2026-06-07 19:45

最新 MoE 实话状态（2026-06-07 16:25）：Transformer-MoE 已经完成 P92/P94 三 seed 主线验证，可以作为项目当前主要创新卖点。行业标签来自 `configs/p84_condition_labels.csv`，共 5275 行：5207 只 A 股来自 baostock 行业查询，68 只关注池/ETF 来自主题配置；`industry_l1` 共 24 类。重要边界：目前不是“每个行业单独训练一个独立 Transformer”，而是“一个共享 PatchTST/Transformer backbone + soft MoE 专家头，行业标签作为 gate 条件”；P92/P94 进一步把行业 supergroup embedding 通过 residual adapter 加到 hidden representation。P85 scale=300 三 seed 曾是最稳候选：macro mean=0.129387。P92/P94 condition-to-hidden adapter 三 seed h5/h20/h30 mean=0.106330/0.141970/0.143220，macro mean=0.130506、std=0.003066；相对同 scale/seed P83/P84/P85 mean 为 +0.005577/+0.004328/+0.001119。gate mean entropy=1.754356、expert spread=0.063504，没有出现 P87/P88 式 hard collapse。严格结论：P87/P88/P89/P90/P91 是必要负消融和调参证据，P92/P94 是当前可写进论文主 claim 的 Transformer-MoE 主模型。

最新总收口（2026-06-07 19:45）：P96/P97/P99/P101/P102 已完成。P96 no-prior condition-to-hidden adapter 三 seed macro=0.130492，几乎等于 P92/P94 weak-prior adapter macro=0.130506，说明主贡献是“行业条件 residual adapter 改写 Transformer hidden representation”。P101 证明 adapter scale=0.10 仍优于 0.05/0.20。P97 证明 P96/P92 在经济读数上也能讲清楚，P96 h30 long-short 10bps 非重叠净收益 0.039589，高于 P92/P94 的 0.035832。P102 证明行业中性后 RankIC 仍为正且只小幅下降：P96 h20/h30 从 0.154924/0.154933 变为 0.148177/0.147993；P96 h20 加行业暴露上限后 Top20 净收益从 0.015709 提到 0.017691，单行业占比压到 0.35。严格口径：300 池结构创新成立，1000 池是 scale stress test 负结果；行业暴露需要 guard，但信号不是纯行业押注。已新增 `P100_创新点审计收口报告_2026-06-07.md` 和 `results/metrics/p102_sector_neutral_audit_p92_p96_p95b.md`。

追问核实边界（2026-06-07 14:08）：当前 MoE 确实在远端 CUDA 上训练，但它还不是“每个行业一个独立 Transformer 专家已经训练成功”。已完成的是 `shared PatchTST/Transformer backbone + condition embedding + soft MoE expert heads`：行业标签进入 gate，gate 对 6 个专家头做 soft weighting。P92 已把下一步具体化为 `condition-to-hidden residual adapter`：行业 supergroup embedding 不只进入 gate，还会以小残差形式修正 hidden representation；这更接近“不同类型学不同结构”。P92 的验收不是看名字是否像 MoE，而是看同 scale/seed 是否超过 P85/P89/P91，并通过 gate/行业审计证明专家分工没有再次塌缩。

最新执行备注：P84 industry-aware Transformer-MoE 已完成 P60 checkpoint 初始化、行业/主题条件标签、official all-A smoke 和 P83 same-capacity no-condition 对照。远端 raw baostock 已补齐到 5207/5207，失败 0；300/1000 P51 all-A features 已重建；P84 preflight PASS。official CUDA suite 采用 `SCALES=300 1000`、`SEEDS=7`、`EPOCHS=2`、6 experts、`moe-balance-weight=0.02`。P84 industry-aware 结果：300 test RankIC h5=0.110969、h20=0.148037、h30=0.139842，macro=0.132949；1000 test h5=0.115541、h20=0.132595、h30=0.120364，macro=0.122833。P83 no-condition 结果：300 macro=0.130136，1000 macro=0.115558。P84-P83 delta：300 为 h5=-0.003433、h20=+0.003935、h30=+0.007936、macro=+0.002813；1000 为 h5=+0.003725、h20=+0.009231、h30=+0.008870、macro=+0.007275。gate audit 显示 normalized entropy=0.983438、max condition spread=0.181972，说明 gate 是高熵软混合但确有行业/板块条件差异。当前严格表述：P84 已经是可展示的 Transformer-MoE 主卖点候选，且在 1000 窗口相对同容量无条件 MoE 有明确正增益；但它还不是最终定版主模型，下一步 P85 要做 condition ablation、gate temperature/balance sweep、condition dropout 和 horizon-specific gate，把“行业条件为什么有效”从单 seed smoke 推到更可靠的实验结论。

## 当前主线

```text
Financial TSFM / Kronos-style Token Adapter:
P51 continuous Patch Transformer
+ P52 Kronos-style causal token LM
+ P53 return-aware / horizon-aware learned tokenizer
+ cached horizon-conditioned token adapter
+ multi-seed + date-slice + frozen-tail audit
+ 1000 pool tokenizer/domain adaptation
+ demo/report/PPT 主线迁移

HGB / Ridge / risk guard:
只作为 tabular baseline、风险审计和部署后处理，不再作为最终主模型叙事。
```

## 当前完成度总览（2026-06-06）

整体状态：核心研发、主要训练、论文 benchmark 对齐、业界模型同测试集对照、demo、报告和 PPT 已基本收敛。当前不是“还有很多模型没跑完”的状态，而是进入论文产出、结果展示补强和复现材料整理阶段。

数据范围固定：本文数据截止到 2026-06-05。后续不再等待 2026-06-10 / 2026-07-01 / 2026-07-15 的真实收益标签；P39b 真实回填改为未来工作，不进入本文主实验。

| 模块 | 完成度 | 当前结论 |
|---|---:|---|
| 核心 TSFM 主线 | 已完成 | 最终主线从 HGB 迁移到 PatchTST / Patch Transformer + Kronos-style token adapter；P60 PatchTST 是 all-A 300 h5/h20/h30 主结果 |
| 训练与远端 GPU 工作流 | 已完成 | P15/P16/P18/P19/P51/P52/P53/P57/P60/P70 等远端 CUDA/uv 训练与监控链路均已跑通；P15 已写 model card 收口 |
| 标准 benchmark | 已完成 | P56/P60/P63/P64/P70/P71 已覆盖 TimesFM/Chronos/Kronos 分层 benchmark、Kronos-small/base 同窗口对照、volatility/WQL/投资仿真和正确性审计 |
| 业界模型对照 | 已完成但需保守表述 | 已跑 Kronos-small/base h12 n8/n16/n24；可以说本项目在 A 股 h12 扩窗 benchmark 上超过 Kronos-base direct transfer，部分模型超过 Kronos-small direct transfer，但不能说超过完整 Kronos SOTA |
| 投资风格审计 | 已完成但有边界 | P60 locked selector / Qlib-style simulation 三周期为正；P70 h12 residual adapter 在 post-lock 平均 RankIC/long-short 上有提升，但 last20 仍失败，不能写成可直接实盘 |
| ETF/个人关注池覆盖 | 已完成 | P55 ETF-specific scorer 覆盖 37 个 ETF/fund；strict purged RankIC h5=0.034743、h20=0.078112、h30=0.070948 |
| Demo / 报告 / PPT | 已完成 | P61/P62/P70/P55/P72 已完成最终展示、报告正文、5 分钟稿、PPT 和提交清单 |
| 旧 TODO 收敛 | 已完成 | P42/P40/P41/P51.12/P57.6/P69.3/P15.5/P15.6 已 folded/deferred/done，不再作为新训练任务 |
| 真实标签回填 | 本文不继续 | 数据截止固定为 2026-06-05；P39b 后续真实收益回填只作为未来工作，不再阻塞论文 |
| 论文产出 | 已完成主线 | 已补齐 P73-P80：benchmark 重要性、创新点证据矩阵、结果图表、论文正文、开源/复现、正确性附录、claim control 和 demo 对齐 |

当前可量化完成度：

| 口径 | 完成度 |
|---|---:|
| 旧最新优先级列表 | 58/58 已完成、收敛或按数据截止关闭；P39b 不再作为当前论文任务 |
| 核心模型与 benchmark | 约 95%+；剩余主要是未来真实收益验证，不是训练链路缺失 |
| 最终提交材料 | 约 98%+；P73-P80 论文交付材料已补齐，剩余主要是 README/License 人工确认和最终格式校对 |
| 实盘/真实盘面验证 | 不作为本文目标；本文只做研究型回测/仿真，并明确非投资建议 |

下一步优先级：

| 优先级 | 下一步 | 时间/条件 |
|---:|---|---|
| 1 | P84 industry-aware Transformer-MoE smoke | 用行业标签 + P60 checkpoint 初始化 + industry/board/regime gate，验证 MoE 是否能成为主卖点 |
| 2 | P83 P60-init MoE 对照 | 作为 P84 的无行业条件对照，判断行业信息是否真的带来增益 |
| 3 | P82 controlled smoke + gate 审计 | 验证 multi-scale conditioned Transformer-MoE 是否比 P84/P83 更值得 full run |
| 4 | P84/P83/P82 full scale 对照 | 只有 smoke 正常且指标/gate 有意义，才跑 300/1000/3000 多 seed |
| 5 | README/License 最终人工确认 | P77 已给出计划，最终开源前需要用户确认许可证 |
| 6 | 最终格式校对 | 统一 P76 论文正文、P75 图表包和 PPT 的排版引用 |

## 最新优先级（2026-06-06）

| 优先级 | 状态 | 任务 | 目的/验收 |
|---:|---|---|---|
| 1 | done_mixed | P53.13.3 1000 pool tokenizer / domain adaptation | 已完成 1000 pool tokenizer adaptation + adapted cache + adapted adapter；test weighted 从 0.054415 提升到 0.058655，h30 从 0.057920 提升到 0.067603，但 h5 下降、h20 基本持平 |
| 2 | done_positive | P53.13.5 h5-aware tokenizer adaptation | 已完成短周期偏置 tokenizer；test h5 从 adapted tokenizer 的 0.058518 提升到 0.068323，h20/h30 也保持正向 |
| 3 | done_negative | P53.13.5b h5-aware tokenizer + long-horizon adapter | cache 已完成；同结构 long-horizon adapter test weighted=0.047663，低于 original/adapted 1000 adapter，说明 tokenizer 层 h5 增益没有自动传递到下游 |
| 4 | done_negative | P53.13.5c h5-aware + h5-balanced adapter | h5-balanced adapter 已完成；test weighted=0.042250、h5=0.030994，说明简单提高下游 h5 权重不能恢复最终排序 |
| 5 | done_mixed | P53.13.6 rolling/frozen horizon selector | 可部署 selector 未超过 adapted 单专家；test oracle 上限 weighted=0.060359，说明现有专家重组空间有限 |
| 6 | done_positive | P53.13.7 adapted 1000 multi-seed + rank ensemble | 已完成 seed7/42/2026 真预测 ensemble；rank_mean_ensemble test weighted=0.075281，显著超过 seed7 adapted=0.058655 |
| 7 | done | P53.14 P51/P52/P53 统一 TSFM 报告迁移 | 已新增 `P53_最终TSFM主线报告_2026-06-05.md`，把最终主线迁移为 P51/P52/P53 TSFM-token-adapter；HGB 只放 baseline/risk guard |
| 8 | done_mixed | P53.15 交易成本/换手审计 | 已完成 P53.13.7 rank ensemble top-k 审计；h20/h30 在 10bps nonoverlap 后为正，h1 失败，h5 long-only 小正但多空弱 |
| 9 | done | P53.16 最终 demo / 答辩材料迁移 | 已新增 `demo/p53_tsfm_teacher_demo.html` 和 `P53_5分钟答辩稿_2026-06-05.md`；P53 页面保留为 TSFM-token-adapter 主线说明页，当前默认入口已由 P58.5 多分辨率 gate demo 接管 |
| 10 | done_mixed | P53.5 official Kronos tokenizer adaptation | official-token cache 和 adapter 已完成；test weighted=0.054244、h20=0.053370、h30=0.061770，有正信号但低于 P53.11 return-aware cached adapter 的 weighted=0.066711，更低于 P53.13.7 rank ensemble=0.075281 |
| 11 | done | P54 P53 deployment guard | 已新增 `scripts/build_p54_p53_deployment_guard.py`；在 P53 TSFM alpha 排名之上加入流动性、近端波动、20 日涨跌、回撤、ST/低价风险校准；先跑 1000 pool latest，后扩展到 all eligible inference：4770 只评分、3388 只通过 guard |
| 12 | done_mixed | P56 论文 benchmark 对齐 | 已完成 TimesFM / Chronos / Kronos benchmark 梳理、same-date return 表、Kronos-style volatility 表、P56.4e frozen slice audit、P56.4f regime gate 负结果和 P56.5 Chronos-style WQL；当前可写结论是 volatility stack 有 MAE 正提升、简单 gate 会过拟合、概率 benchmark 必须单独报告 |
| 13 | done_positive | P57.8 strict common multi-resolution gate | 已完成 full/common val-test 审计；long context 单独预测弱，但作为 short-context residual gate 可把 P53 single weighted RankIC 从 0.065522 提升到 0.070192 |
| 14 | done_mixed | P58 horizon-specific / guarded gate | P58.1 horizon gate 提升到 0.070514；P58.3 guarded gate 降到 0.069596 且未修复 2026H1，说明简单 guard 不能部署 |
| 15 | done_mixed | P59 rolling actual-style context selector | 已新增 `scripts/evaluate_p59_rolling_context_selector.py`；best rolling=0.068486，低于 static P58.1=0.070514，但 2026H1 从 0.057031 提升到 0.071606，定位为近期失效修复审计而不是默认主模型 |
| 16 | done | P60 同测试集论文对比 | 已新增 `P60_同测试集论文对比与异同点_2026-06-05.md`；把 TimesFM/Chronos 的 Bitcoin forecasting、Kronos-style all-A RankIC、volatility 和官方模型小样本对照分开，明确我们没有声称超过完整论文 SOTA |
| 17 | done_mixed | P60.1 all-A 300 h12 官方 Kronos-small 同窗口对照 | 已在 SSH 跑完 4 个 calendar window；Kronos-small mean RankIC=0.053773、4/4 正，但 MAE 弱于 zero_return，RankIC 低于同窗口 `reversal_40`=0.096488 和 `reversal_5`=0.076413 |
| 18 | done | P60.2 DLinear 论文 baseline | full rank-loss DLinear 已同步并纳入 P56 same-date 表：common h5=0.097202、h20=0.108891、h30=0.115999；h30 超过 Ridge=0.114400，但低于 P51=0.126279 |
| 19 | done_positive | P60.2b PatchTST 论文 baseline | tiny random-batch PatchTST smoke 已完成并纳入 P56 same-date 表：common h5=0.104281、h20=0.124948、h30=0.126427，超过 P51/Ridge/DLinear；date-batch 重版 OOM 是工程边界 |
| 20 | done_positive | P60.2c PatchTST 稳健性审计 | seed7/42/2026 全部完成；single-seed test mean h5=0.102246、h20=0.121172、h30=0.120455，3/3 为正；rank-mean ensemble common h5=0.110129、h20=0.130091、h30=0.127746，当前 P56 all-A 300 same-date 表最强；frozen_tail_120 仍为正但下降到约 0.071/0.078/0.072 |
| 21 | done_positive | P60.2d PatchTST 容量消融 | d_model=32/layer1/rank0/1epoch 三 seed 已完成；common h5=0.108277，略低于 tiny ensemble=0.110129，但 h20=0.134906、h30=0.139007 成为同表最高；说明中长线需要更强容量，短线更偏小模型 |
| 22 | done_mixed | P60.2e PatchTST 经济价值/成本审计 | 已完成 top20/long-short/10bps/nonoverlap/frozen 审计；horizon selector 全测试窗口 h5/h20/h30 long-only 与 long-short 均为正，h20/h30 经济价值较强；但 frozen tail h5 long-short=-0.001583、h30 long-short=-0.011085 为负，说明近期多空部署仍需 guard |
| 23 | done_mixed | P60.2f PatchTST 近期 regime/成本 guard | 已完成策略层 guard 审计；全多空 research policy 全窗口强但 frozen 有 2 个 horizon 为负，conservative all-long-only 在 frozen 三周期均为正，guarded h5/h30 long-only 也消除负 horizon；下一步需 locked validation 选择部署规则 |
| 24 | done_mixed | P60.2g PatchTST locked validation guard | 已完成 dev_test 锁定 long-only vs long-short；dev 选择 h5/h20 long-short、h30 long-only，frozen 后 h20/h30 为正但 h5 long-short=-0.001583 仍失败，说明简单早期均值选择不足 |
| 25 | done_mixed | P60.2h PatchTST stability/drawdown guard | 已新增 `scripts/build_p60_patchtst_stability_drawdown_guard.py`；mean-only/recent-net/drawdown guard 仍抓不住 h5 frozen 反转，strict short-leg guard 改成全 long-only 后 frozen 三周期均为正，mean net=0.010105、负 horizon=0；结论是 guard 可降低部署风险，但 short book 仍需显式训练/校准 |
| 26 | done_mixed | P60.2i rank-loss/date micro-batch | 已新增 `scripts/launch_p60_patchtst_date_rank_micro_smoke_detached.sh` 并在 SSH 跑 rw=0.03/0.01 smoke；date-batch 不 OOM，约 6.6GB VRAM，但 test h5/h20/h30 低于 random seed7；h30 frozen 从 0.054276 提到约 0.068，说明可增强中长线近期稳定但不能直接替代 random-batch |
| 27 | done_mixed | P60.2j random-pretrain + date-rank fine-tune | 已给训练脚本新增 `--init-checkpoint`，并用 random seed7 checkpoint 做 rw=0.003/lr=2e-4/date-rank 微调；test h5 从 0.104262 提到 0.107565，frozen h20/h30 从 0.069032/0.054276 提到 0.073911/0.060407，但 full h20/h30 略低于原 seed7，需多 seed 验证 |
| 28 | done_mixed | P60.2k date-rank fine-tune multi-seed ensemble | 已完成 seed7/42/2026 fine-tune 与 rank-mean ensemble：test h5/h20/h30=0.109298/0.130250/0.129124；相对 tiny random ensemble h20/h30 略升、h5 略降，相对 dm32 仍低于其中长线；frozen h20=0.082124 明显高于 tiny/dm32，说明 fine-tune 更像稳定性校准 |
| 29 | done_positive | P60.2l fine-tune investment audit | 已将 date_rank_finetune ensemble 加入 top20/long-short/10bps/nonoverlap/frozen 审计；fine-tune 全窗口 h30 long-only/long-short=0.036598/0.029751，超过 d16/dm32/selector；frozen h5 long-short 由 selector -0.001583 修到 0.000728，h20 long-short=0.015702 略高于 dm32，h30 long-short=0.008601 显著高于 selector -0.011085 |
| 30 | done_positive | P60.2m locked model/horizon investment selector | 已新增 `scripts/build_p60_patchtst_locked_model_horizon_selector.py`；只用 dev_test 锁定模型/策略，`dev_mean_net_selector` 选择 h5=fine-tune long-short、h20=dm32 long-short、h30=fine-tune long-only，frozen mean net=0.015861、负 horizon=0，优于此前事后 guard 的科学性 |
| 31 | done_positive | P60.3a residual quantile calibration / WQL audit | 已新增 `scripts/evaluate_p60_probabilistic_quantile_calibration.py`；用 val affine calibration + residual quantiles 生成 P10/P50/P90，test mean WQL 均小幅优于 zero unconditional baseline：h5 0.691836 vs 0.693665，h20 0.680373 vs 0.683544，h30 0.676110 vs 0.679854 |
| 32 | done_mixed | P60.3b native quantile / sample-path head | 已在 PatchTST/FinLite 内加入原生 quantile head；w5 在 h5 WQL=0.674824，明显优于 residual calibration h5=0.691836，但 h20/h30 WQL 弱于 calibration |
| 33 | done_mixed | P60.3c horizon/quantile weighted native head | 已新增 `--quantile-horizon-weights` / `--quantile-level-weights`；weighted-tail h20 WQL 从 w20 的 0.692019 改到 0.690544，但 h5/h30 与 RankIC 下降，不能作为主方案 |
| 34 | done_mixed | P60.3d checkpoint-init native quantile adapter | 从 tiny RankIC PatchTST checkpoint 非严格初始化后训练 quantile head；RankIC 保持更好 h5/h20/h30=0.105223/0.126305/0.124727，但 WQL 未超过原生 w5 或 residual calibration |
| 35 | done_positive | P60.3e hybrid probabilistic selector | 已新增 `scripts/build_p60_hybrid_probabilistic_selector.py`；只用 validation WQL 锁定 h5=native init_tiny_w5、h20/h30=dm32 residual calibration，test macro WQL=0.678227，接近 test oracle=0.677102 |
| 36 | done_positive | P60.4 OHLC price-series benchmark | 已新增 `scripts/build_p60_ohlc_price_series_benchmark.py`；四通道 OHLC price target 上 Ridge K线点预测 MAE 最强，PatchTST calibrated score 在 h5/h20/h30 price RankIC 最强：0.112136/0.134946/0.139424 |
| 37 | done_positive | P60.5 Qlib-style investment simulation | 已新增 `scripts/build_p60_qlib_style_investment_simulation.py`；locked policy 为 h5 fine-tune 多空、h20 dm32 多空、h30 fine-tune long-only，10bps/nonoverlap/all 与 frozen 三周期均为正；但 h20/h30 frozen 窗口只有 6/4，需谨慎表述 |
| 38 | done_mixed | P60.6 short-leg calibration audit | 已新增 `scripts/build_p60_short_leg_calibration_audit.py`；坏窗口主要由 short leg 造成，h5 frozen score-gap guard 把 mean net 0.000728 提到 0.004482，但 h20 frozen 下降，说明简单后处理不能全周期解决 |
| 39 | done_mixed | P60.7 asymmetric short-leg loss seed7 smoke | 已在 `train_p51_financial_patch_transformer.py` 增加 `--rank-tail-weight/--rank-tail-quantile`，seed7 tail2/q20 从 date-rank checkpoint 微调完成；full RankIC 略降，但 frozen h5/h20/h30 多空均改善，说明方向有希望但需多 seed |
| 40 | done_mixed | P60.8 asymmetric short-leg multi-seed + locked selector | seed7/42/2026 已完成；asym-short ensemble 提升 frozen h20 RankIC 与 h20/h30 多空收益，但 dev-locked selector 的 frozen mean=0.015136，略低于原 P60.2m=0.015861，因此暂不替换默认主策略 |
| 41 | done | P60.9 final benchmark card / demo report upgrade | 已新增 `P60_最终Benchmark卡片_2026-06-05.md`，整合默认 locked selector、Qlib-style 仿真、asym short-leg 创新分支、失败边界和答辩推荐表述 |
| 42 | done | P61 teacher-facing demo card | 已新增 `demo/p61_teacher_benchmark_card.html`，并把 `demo/index.html` 默认入口切到 P61；页面集中展示论文借鉴、严谨 benchmark、创新 loss、投资仿真与失败边界 |
| 43 | done | P62 final report / PPT convergence | 已完成统一口径稿、新版 5 分钟答辩稿、P62 最终 PPTX、`总结实验结论.md` 与 `P62_最终课程报告正文_2026-06-06.md`；旧 P37 HGB 主线已收敛为最终 TSFM/PatchTST benchmark 报告正文 |
| 44 | done | P62.6 总结实验结论收敛 | 已新增 `总结实验结论.md`，集中整理主 benchmark、P60/P53/P56 结果、Kronos 参数档位对照、能/不能声称超过的范围、创新点和失败边界 |
| 45 | closed_scope | P39b 真实标签回填 | 论文数据截止固定为 2026-06-05，不再等待 2026-06-10/07-01/07-15 的真实未来标签；真实收益回填写入 future work，不作为当前论文阻塞项 |
| 46 | done_mixed | P63 业界模型严谨同 benchmark 对照 | 已完成 Kronos-base 102.3M h12 n8、h12 Ridge/DLinear/PatchTST 3 seed 和 final same-window leaderboard。full-test h12：DLinear=0.107014、Ridge=0.103813、PatchTST seed2026=0.100583；strict n8 同窗口：reversal_5=0.071345、Kronos-base=0.049741、PatchTST seed2026=0.044481、Kronos-small=0.038767、Ridge=0.035952、DLinear=0.027558。结论：不能声称超过 Kronos-base，但 P63 已形成严谨同 benchmark 对照并揭示窗口敏感性 |
| 47 | done_mixed | P64 Kronos h12 扩窗严谨对照 | n16 与 n24 均完成。最终 n24 有效 23 windows：reversal_40=0.081169、Ridge=0.065556、reversal_5=0.063333、DLinear=0.060017、Kronos-small=0.057195、PatchTST seed2026=0.056216、Kronos-base=0.052138。结论：本地 Ridge/DLinear/PatchTST 仍高于 base，Ridge/DLinear 高于 small，但 PatchTST seed2026 略低于 small；reversal_40 仍是最强基线 |
| 48 | done_mixed | P65 reversal-aware regime / rolling selector | 已完成 rolling selector 与 validation-locked residual blend 审计。rolling selector 最好 RankIC=0.056904，低于同日期 reversal_40=0.076819；dev-locked `reversal_40 + reversal_5` blend test=0.086468，略低于 reversal_40=0.088695。结论：简单选择器不能超过 reversal_40，但 residual blend 有潜力，下一步应训练更稳的 reversal residual adapter |
| 49 | done_positive | P66 reversal residual adapter | 已新增 `scripts/train_p66_reversal_residual_adapter.py` 并在 SSH 完成 h12 n24 strict split。用 train8/val5/test10，验证集锁定 alpha=100、shrink=0.75；test 上 train-only adapter RankIC=0.076898、refit adapter=0.071828，均高于同段 reversal_40=0.060284 和 Kronos-small/base=0.047349/0.034210，但低于 reversal_5=0.087083。下一步 P67 要做 dual-reversal / blocked validation，解决验证集偏保守和短长反转切换问题 |
| 50 | done_mixed | P67 dual-reversal blocked validation | 已新增 `scripts/train_p67_dual_reversal_blocked_adapter.py`。blocked validation 锁定 mix_weight=0、alpha=1000、shrink=0.75，即仍偏向 reversal_40；test RankIC=0.071059，高于 reversal_40=0.060284 和 Kronos direct transfer，但低于 reversal_5=0.087083，也低于 P66 train-only=0.076898。结论：pretest 长反转强、test 短反转强，blocked validation 未能捕捉 regime shift；下一步应做显式 market-regime classifier 或重新考虑 Kronos/PatchTST finetune |
| 51 | done_positive | P68 explicit reversal-regime classifier | 已新增 P68 classifier、selector directions 与 investment audit。规则 `p63_dlinear_h12_corr_long<=0.367708` 时选择 reversal_5，否则 reversal_40；all/test RankIC=0.108814/0.099317，高于 reversal_5 与 reversal_40；10bps Top20 test long-only net=0.032708、long-short net=0.030646，均高于 reversal_5/40；但 frozen_last5 long-short net=0.004569，低于 reversal_5=0.010527。结论：P68 强在整体排序和 test 投资口径，最新 5 窗多空仍需 guard/扩窗验证 |
| 52 | done_mixed | P69 expanded h12 regime selector | 已新增 `scripts/build_p69_expanded_h12_regime_selector.py`，把 P68 规则扩到 full h12 test 571 dates 与 post-lock 214 dates。扩窗后 selector 排序不再最强：post-lock RankIC=0.054461，低于 DLinear=0.086123、Ridge=0.077450、reversal_40=0.070614、PatchTST=0.064792，但高于 reversal_5=0.041559；post-lock long-only net=0.008271，接近 reversal_40=0.008775，long-short net=0.009235，低于 Ridge/DLinear/reversal_40。结论：P68 的 23-window 正结果不能直接升级为最终 h12 主模型，下一步转向 P70 h12 TSFM/strong-baseline guard |
| 53 | done_mixed | P70 h12 expanded benchmark improvement | P70.3/P70.4 已完成 residual rank adapter 与 same-benchmark report。post-lock 214 dates 上 residual-DLinear RankIC=0.094046，高于 DLinear=0.086123；residual-Ridge long-short net=0.017485，高于 Ridge=0.014482。Kronos exact common 11-window 上 residual-Ridge RankIC=0.103189，高于 Kronos-small=0.052370/base=0.033989。但 last20 仍全部为负，P70 只能写成 expanded h12 improvement + frozen-tail caveat，不能写成可部署策略 |
| 54 | done_mixed | P71 benchmark 正确性审计 | 已新增 `scripts/audit_p71_benchmark_correctness.py`，本地与 SSH 均完成审计；17 PASS / 1 WARN / 0 FAIL / 0 MISSING。P56 same-date、P64 h12 n24、P69/P70 RankIC 和投资仿真、P60 DLinear summary 均可复算；`reversal_40` 确认为历史反转因子而非未来泄漏；唯一 WARN 是 train/val h12 标签窗口有 6732 行跨 split 边界，test split crossing=0，后续训练需 purged/embargo 或显式标注 |
| 55 | done_positive | P55 ETF-specific watchlist scorer | 已新增 `scripts/build_p55_etf_specific_scorer.py` 和 `demo/p55_etf_watchlist_scorer_demo.html`；用个人关注池 37 个 ETF/fund 的 yfinance K线训练 ETF 专用 rank adapter，并读取 `configs/stock_universes.csv` 拆成 9 个粗主题。standard split RankIC h5=0.032554、h20=0.079312、h30=0.078397；严格 purged/embargo 后 h5=0.034743、h20=0.078112、h30=0.070948，仍均高于 trend/momentum/low-vol/reversal 简单 ETF 因子 |
| 56 | done | P72 final submission checklist / stale TODO convergence | 已新增 `最终提交清单_2026-06-06.md`，把最终提交文件、demo 展示顺序、可声称/不可声称结论和旧任务收敛关系列清楚；P42/P40/P41/P51.12 旧展示任务已标记为被 P61/P62/P70/P55 覆盖 |
| 57 | done | P15 GPU TSMixer model card / old training branch closure | 已新增 `P15_GPU_TSMixer_model_card_2026-06-06.md`；结论是 P15 值得保留为 personal ETF h5 短线 TSFM 专家，context20 三 seed h5 RankIC=0.044832，P21c h5 seed-rank ensemble=0.054990，但 h20/h30 不应替代 P9/P13/P19/P21c/P60 主线 |
| 58 | done | P57/P69 条件任务状态清理 | P57.6 改为 deferred：只有 long-context 训练再次成为瓶颈时才做 checkpointing/compile smoke；P69.3 改为 folded：P70 已统一处理 expanded h12 recent/frozen/short-leg 风险，不再给 P69 单独加 guard |
| 59 | done | P73 benchmark rationale / 为什么这个 benchmark 重要 | 已新增 `P73_Benchmark_Rationale_2026-06-06.md`；解释 all-A 300 same-date RankIC、h5/h20/h30、Kronos h12 same-window、WQL、OHLC、volatility、Qlib-style simulation 分别回答什么科学问题 |
| 60 | done | P74 innovation evidence matrix | 已新增 `P74_Innovation_Evidence_Matrix_2026-06-06.md`；把分层 benchmark、PatchTST ensemble、horizon selector、return-aware tokenizer、multi-resolution gate、investment selector、short-leg loss、h12 residual adapter、ETF scorer 和 benchmark audit 全部映射到证据、claim 与边界 |
| 61 | done | P75 result visualization pack | 已新增 `P75_Result_Visualization_Pack_2026-06-06.md`；整理 Figure 1 系统框架、Table 1 benchmark 对齐、Table 2 RankIC 主表、Figure 2 horizon capacity、Table 3 Kronos h12、Table 4 token ablation、Figure 3 投资仿真、Figure 4 short-leg 诊断、Table 5 WQL/OHLC/volatility 和 Table 6 创新矩阵 |
| 62 | done | P76 final paper outline and first full paper draft | 已新增 `P76_Final_Paper_Draft_2026-06-06.md`；包含摘要、引言、相关工作、任务定义、benchmark、方法、实验、讨论、局限、可复现性与结论，并引用 P73/P74/P75 的统一口径 |
| 63 | done | P77 reproducibility / open-source checklist | 已新增 `P77_Reproducibility_Open_Source_Checklist_2026-06-06.md`；完成敏感信息扫描、同步脚本远端默认值清理、开源范围、数据/权重发布边界、README 复现入口和 license 建议 |
| 64 | done | P78 benchmark correctness appendix | 已新增 `P78_Benchmark_Correctness_Appendix_2026-06-06.md`；把 P71 17 PASS / 1 WARN / 0 FAIL / 0 MISSING、split crossing WARN、数据截止、指标复算、leakage 检查和负结果写成论文 appendix |
| 65 | done | P79 paper claim control / claims table | 已新增 `P79_Claim_Control_Table_2026-06-06.md`；整理可写 claim、禁止外推、安全替代表述、答辩问答和最终 claim 等级 |
| 66 | done | P80 final demo-to-paper alignment | 已新增 `P80_Demo_to_Paper_Alignment_2026-06-06.md`；把 P61/P56/P70/P55/P53/P58 demo 与 P75/P76/P78/P79 对齐，并把默认 demo 入口切换到 P61 |
| 67 | closed_superseded | P81 Transformer-MoE scale-effect migration | P81 的 shared PatchTST + MoE 方向已被 P83/P84/P85/P92/P96 主线吸收；最终不再单独跑 P81 full，避免和已完成的 P92/P96 重复 |
| 68 | closed_superseded | P82 multi-scale conditioned Transformer-MoE | P82 多尺度/条件 gate 已作为可迁移工程分支保留，但最终主创新收敛到 P92/P96 condition-to-hidden adapter；不再作为当前 TODO |
| 69 | done | P83 TSFM migration audit | 已新增 `P83_TSFMMigration_Audit_2026-06-07.md`；结论是 P81/P82 与最终 TSFM 主线相关、可迁移，但必须定位为增强/消融分支，优先从 P60 checkpoint 初始化 P81 再跑 P82 |
| 70 | done_superseded_by_P92 | P84 industry-aware Transformer-MoE main selling point | P84/P83 official same-capacity CUDA suite 已完成，并被 P85 消融和 P92/P96 condition-to-hidden adapter 主线继续推进。P84 不再是最终主模型，而是行业条件有效性的前置证据 |

## P84 Industry-Aware Transformer-MoE 主卖点候选

产物：已新增 `P84_Industry_Aware_Transformer_MoE_Plan_2026-06-07.md`、`P84_Remote_Runbook_2026-06-07.md` 和 `P84_Transformer_MoE_主卖点进度_2026-06-07.md`。

| 状态 | 子任务 | 验收 |
|---|---|---|
| done | P84.1 行业标签生成脚本 | `scripts/build_p84_industry_labels.py` 支持 baostock 行业标签，失败时可 fallback；本地 smoke 生成 5207 行，覆盖率 1.000 |
| done | P84.1b 行业/主题条件标签 | `scripts/build_p84_condition_labels.py` 生成 `configs/p84_condition_labels.csv`：A股用 baostock 行业，ETF/跨市场关注池用 `stock_universes.csv` 主题标签 |
| done | P84.2 训练脚本合并行业标签 | `train_p51_financial_patch_transformer.py --industry-labels` 可把 `industry_l1/l2/l3` 合并进 gate 条件 |
| done | P84.3 P84 训练入口 | `scripts/launch_p84_industry_transformer_moe_detached.sh` 使用 P60 checkpoint 初始化 MoE |
| done | P84.4 P84 状态和报告 | `scripts/status_p84_industry_transformer_moe.sh`、`scripts/build_p84_industry_moe_report.py` 已新增 |
| done | P84.5 preflight 检查脚本 | `scripts/preflight_p84_industry_transformer_moe.py` 检查特征、P60 checkpoint、行业标签和既有输出；本地检查显示特征文件缺失但 checkpoint/行业标签 PASS |
| done | P84.6 小结果同步脚本 | `scripts/sync_p84_results_from_ssh.sh` 默认只同步 configs/metrics/logs，不拉远端大数据或大 checkpoint |
| done | P84.7 本地 synthetic pipeline smoke | `scripts/run_p84_local_synthetic_smoke.sh` 已跑通 no-init 与 P60-init 两个版本；输出 `p84_local_synthetic*_smoke_*`，只证明链路，不作为真实实验指标 |
| done | P84.8 P60-init 覆盖率审计 | `scripts/audit_p84_p60_init_coverage.py` 已确认 P60 shared PatchTST backbone 22 keys / 68300 参数加载到 P84；P60 单头不加载，MoE gate/experts 新训 |
| done | P84.9 本地真实数据 smoke | `scripts/run_p84_local_realdata_smoke.sh` 已跑通个人关注池 Kline-v2 特征；主题标签版 h5/h20/h30 smoke RankIC=0.089267/0.099995/0.079146，只作为 pipeline/debug |
| done | P84.9b 老师展示 demo | `scripts/build_p84_teacher_demo.py` 生成 `demo/p84_transformer_moe_teacher_demo.html`，展示 P84 架构、P60 初始化、行业/主题标签、smoke、gate 分工和正式验收标准 |
| done | P84.9c goal completion audit | `scripts/build_p84_goal_completion_audit.py` 生成 `results/metrics/p84_goal_completion_audit_report.md`；结论为 NOT COMPLETE，明确 local smoke/local ablation 与 official all-A 的边界 |
| done | P84.9d P83/P84 local condition ablation | `scripts/run_p84_local_condition_ablation.sh` 跑通 no-condition P83 与 conditioned P84 同口径真实关注池 smoke；`results/metrics/p84_local_condition_ablation_report.md` 显示 test macro delta=+0.012020，h5/h20 正、h30 负 |
| done | P84.9e official 主卖点判定器 | 新增 `scripts/build_p84_main_selling_point_decision.py` 和 `results/metrics/p84_main_selling_point_decision_report.md`；P83/P84/gate 指标补齐后，当前输出为 300=`STRONG_MAIN_SELLING_POINT`、1000=`USEFUL_ENHANCEMENT_BRANCH`，人工表述仍按“主卖点候选，待 P85 复核”处理 |
| done | P84.9f MoE 远端环境统一 | P81/P82/P83/P84 启动脚本统一使用 `.venv-p84`、自动补装 `pandas/numpy/torch`、`DEVICE=auto`，减少旧 venv/CUDA 检测失败 |
| done | P84.9g official MoE benchmark suite | 新增 `scripts/launch_p84_official_moe_benchmark_suite_detached.sh` 和 `scripts/status_p84_official_moe_benchmark_suite.sh`；远端恢复后可自动执行 preflight -> P84 -> P83 -> 可选 P81/P82 -> gate/decision/report |
| done | P84.9h P84 小结果同步升级 | `scripts/sync_p84_results_from_ssh.sh` 已纳入 `p84_condition_labels.csv`、P83/P81/P82 小指标、gate audit 和 MoE logs，避免 official suite 跑完后本地报告缺对照 |
| done | P84.9i P83/P84 same-capacity 对照修正 | P83 official no-condition 脚本默认从 4 experts 改为 6 experts，并把 `moe-balance-weight` 调到 0.02，与 P84 默认一致，避免 P84/P83 对照混入容量和正则强度差异 |
| done | P84.10a 远端 all-A 数据恢复 | 新增 `scripts/build_p51_all_a_features.py`、`scripts/launch_p84_all_a_data_recovery_detached.sh`、`scripts/status_p84_all_a_data_recovery.sh`；raw baostock 已补到 5207/5207，失败 0，combined OHLCV 约 1009 万行，P51 all-A 300/1000 feature 已重建 |
| replaced | P84.10b 旧单 P84 恢复后 watcher | `scripts/launch_p84_smoke_after_recovery_detached.sh` 已停止，避免和 official suite 重复启动 P84 |
| done | P84.10c 远端状态轮询 | 2026-06-07 最新状态可读；发现 5066/5207 中间覆盖率和 P60 checkpoint 缺失，并完成修复 |
| closed_replaced | P84.10d official suite-after-recovery watcher | 原 watcher 已由手动补缺和 official CUDA suite 替代；raw 覆盖已经恢复到 5207/5207 |
| done | P84.10e 缺失 raw 重试 | 新增 `scripts/launch_p84_retry_missing_data_detached.sh` / `scripts/status_p84_retry_missing_data.sh`；raw 覆盖从 5066/5207 补到 5207/5207，失败 0，features/preflight 已重建 |
| done_positive | P84.10 远端 preflight + smoke | P84/P83 official CUDA suite 已完成；P84-300/P84-1000/P83-300/P83-1000 均产出 RankIC summary，P84 在 300/1000 窗口相对 P83 macro 分别 +0.002813/+0.007275 |
| done | P84.11 gate/industry 审计 | 已生成 `p82_gate_condition_audit_report.md` 和 `p84_industry_transformer_moe_report.md`；normalized entropy=0.983438，max condition spread=0.181972 |
| closed_superseded | P84.12 full scale 多 seed | P84 full-scale 需求已由 P85/P86/P92/P96 多 seed 消融覆盖；不再单独启动 P84 full |
| done_superseded_by_P92 | P84.13 论文主卖点决策 | P84 判定为前置证据；最终主卖点改为 P92/P96 condition-to-hidden adapter |

## P85 Transformer-MoE 调参路线

目标：如果 P84 只给出微弱增益，就不要继续只扩大专家数，而是拆开验证“哪些条件真的有用、gate 应该多软、哪些 horizon 适合 MoE”。

| 状态 | 子任务 | 验收 |
|---|---|---|
| done_positive | P85.1 condition ablation | scale=300/seed7 sweep 已完成。`full` temp=0.7 当前最佳：h5/h20/h30=0.111079/0.148515/0.140443，macro=0.133345；相对 P83-300 macro +0.003209，相对 P84-300 +0.000396。`industry_l1` only temp=1.0/0.7 macro=0.133243/0.133250，也略高于 P84/P83；`industry_l1+industry_l2` macro=0.132036/0.131813，说明细行业层级不一定更好；`l1+l2+board` macro=0.126044/0.125886，低于 P83，标记为负迁移 |
| done_positive | P85.2 gate temperature / balance sweep | temp=0.7 对 `full` 有轻微提升：macro 从 0.132949 到 0.133345，gate entropy 从 1.770592 到 1.762937，expert spread 从 0.023271 到 0.024709；`industry_l1` 下 temp=0.7 与 1.0 基本打平但 h30 更强。严格结论：降低温度能让 gate 略更专家化，但仍是高熵 soft MoE，不能写成硬专家分工 |
| done_mixed | P85.3 condition dropout / unknown-mask robustness | 已给 `scripts/train_p51_financial_patch_transformer.py` 增加 `--moe-condition-dropout`，训练时随机把 condition id 替换为 learned dropped-condition token，val/test 不 dropout；`scripts/launch_p85_transformer_moe_gate_tuning_detached.sh` 支持 `CONDITION_DROPOUTS` 并把非零 dropout 写入输出前缀。P85.5 后主候选已改为 `industry_l1 temp=0.7`。首次远端 `cdrop=0.05` 暴露 DataLoader 后 `condition_dropout_ids` shape bug，已修复。单独 dropout seed7/42/2026 macro=0.129578/0.123981/0.128553，mean=0.127371，std=0.002980，相对 P83 mean +0.002441、相对 P84 mean +0.001192；但整体仍低于普通 l1 三 seed mean=0.129387，因此暂不主推。dropout+horizon gate seed7/42 macro=0.133279/0.121666，mean=0.127472，也低于普通 l1，不适合作为主线 |
| done_negative | P85.4 horizon-specific MoE gate | 已给 `FinancialPatchTSTMoE` / `FinancialMultiScalePatchTSTMoE` 增加 `horizon_specific_gate`，打开后 gate 输出 `[batch, horizon, expert]`，h5/h20/h30 可分别路由到不同专家；训练脚本支持 `--moe-horizon-specific-gate`，P85 启动脚本支持 `HORIZON_SPECIFIC_GATES=1` 并写入 `_hgate1` 前缀。单独 hgate seed7/42/2026 macro=0.130069/0.118827/0.120155，mean=0.123017，相对 P83 mean -0.001912、相对 P84 mean -0.003162，3/3 drop，确认不主推；与 condition dropout 组合后三 seed mean=0.128044，虽高于 P83/P84 mean 但低于普通 l1 mean=0.129387，因此仍不主推 |
| done_positive | P85.5 multi-seed go/no-go | P85 tuned MoE 与 P83/P84 same-seed baseline 已补齐。`l1 temp=0.7` 三 seed macro mean=0.129387，std=0.006301，相对 P83 mean delta=+0.004458，相对 P84 mean delta=+0.003209，三 seed 中 2/3 同时超过 P83/P84；seed42 略低于 P83 但高于 P84。`full temp=0.7` mean=0.126118，相对 P83 +0.001188，但相对 P84 -0.000061，不适合作为主候选。结论：P85 go/no-go 通过，但主线应从 full metadata gate 改为 coarse `industry_l1` gate |
| done | P85.6 same-seed P83/P84 baseline watcher | 远端 watcher 已完成 P83/P84 scale=300 seed42/2026 same-seed baseline，并重建 P85 报告。当前 GPU 可进入下一轮 P85.3/P85.4 调试 |
| done | P85.7 variant stability report | `scripts/build_p85_transformer_moe_tuning_report.py` 已增强：除完整 same-seed baseline 计数外，新增 `p83_baseline_count` / `p84_baseline_count`，避免中间阶段误读。当前 `l1 temp=0.7` 三 seed mean=0.129387、delta_vs_p83_mean=+0.004458、delta_vs_p84_mean=+0.003209；`full temp=0.7` mean=0.126118、delta_vs_p84_mean=-0.000061。这个表支持将论文主线改为 coarse industry-aware Transformer-MoE |
| done_mixed_negative | P85.8 l1 condition dropout / horizon gate | 已完成远端聚焦 sweep：`industry_l1 temp=0.7`、seed7/42/2026、`condition_dropout=0/0.05`、`horizon_specific_gate=0/1`。hgate-only 三 seed mean=0.123017，3/3 drop，确认负结果。单独 dropout 三 seed macro=0.129578/0.123981/0.128553，mean=0.127371，低于普通 l1 mean=0.129387。dropout+hgate 三 seed macro=0.133279/0.121666/0.129188，mean=0.128044，虽然相对 P83/P84 mean 为正，但仍低于普通 l1 mean=0.129387；seed42 低于 P83 seed42=0.122811 和普通 l1 seed42=0.122116。最终 P86 主线保持普通 coarse `industry_l1` soft MoE，dropout/hgate 作为 mixed/负向消融 |
| done_initial_waiting_new_runs | P85.9 industry routing audit / paper figure | 已新增 `scripts/build_p85_industry_routing_audit.py`，生成 `results/metrics/p85_industry_routing_audit.md/csv`。当前按 `industry_l1` 汇总 test split 的 gate mean、dominant expert、gate spread、top2 gap 和 pooled Spearman；报告已明确 pooled Spearman 只是行业解释统计，不等同于正式 date-mean RankIC。已新增 `scripts/build_p85_industry_routing_demo.py` 和 `demo/p85_industry_moe_routing_heatmap.html`，把行业-专家 soft routing 做成老师可看的 heatmap。初步结论是 soft routing：gate 高熵但不同行业/seed/horizon 有不同 dominant expert；待 P85.8 新 direction 文件同步后重跑并决定是否切成默认 demo |
| done | P85.0 调参工程入口 | 已新增并同步 `scripts/launch_p85_transformer_moe_gate_tuning_detached.sh`、`scripts/status_p85_transformer_moe_gate_tuning.sh`、`scripts/build_p85_transformer_moe_tuning_report.py`；P83-1000 已完成，下一步可启动 P85，不再阻塞于 P84 suite |

## P86 Transformer-MoE 主卖点强化路线

产物：已新增 `P86_Transformer_MoE_主卖点强化路线_2026-06-07.md`。目标是把 P85 的 coarse `industry_l1` Transformer-MoE 从候选创新点推进成论文主卖点，而不是继续无边界堆 metadata。

| 状态 | 子任务 | 验收 |
|---|---|---|
| done | P86.0 full-scale runbook | 已明确 P85.8 之后的 go/no-go：若 `condition_dropout+hgate` 三 seed 同时超过 P83/P84 和普通 l1，则升级为 dropout+horizon-aware MoE；否则 P86 主线保持普通 coarse `industry_l1` MoE |
| done_mixed_negative | P86.1 selected full-scale run | 已新增并同步 `scripts/launch_p86_transformer_moe_full_detached.sh` 与 `scripts/status_p86_transformer_moe_full.sh`，本地/远端 `bash -n` 均通过。P85.8 完成后启动远端 P86 full-scale，选择普通 coarse `industry_l1` 分支，`SCALES=1000 3000`、`SEEDS=7 42 2026`、`EPOCHS=3`、`condition_dropout=0`、`horizon_specific_gate=0`，仍从 P60 same-seed checkpoint 初始化。`scale=1000 seed7/42/2026` 已完成：seed7 h5/h20/h30=0.100368/0.123154/0.117313，macro=0.113612；seed42=0.091506/0.103868/0.100566，macro=0.098647；seed2026=0.110339/0.121820/0.112245，macro=0.114801。三 seed macro mean=0.109020、std=0.009003，h5/h20/h30 mean=0.100738/0.116281/0.110041。它高于 P30 Ridge 1000 reference macro=0.096530，但 seed7 低于 P83 no-condition 同 scale/seed macro=0.115558，也低于 P84 full-condition macro=0.122833；seed42/2026 暂缺 P83/P84 同 scale baseline。严格结论：P86 普通 coarse gate 的 1000 池复核是 mixed/negative，不能作为最终主卖点；P87/P88 行业专家 prior 已成为下一步主验证 |
| done | P86.1b 释放 GPU 给 P87/P88 | 新增 `scripts/soft_stop_p86_after_1000_then_release_p87.sh` 并在远端启动 watcher，PID=517738。P86 `scale=1000` 三个 seed 已落盘；scale=3000 因缺少 `data/processed/p51_all_a_3000_features_h5_h20_h30.csv` 被 launcher 自动跳过，P86 于 2026-06-07 11:47:30 完成并释放 GPU。P87 已于 11:48:09 接上 GPU 开始 official CUDA 训练 |
| done | P86.1a long-run logging monitor | 已增强 `scripts/status_p86_transformer_moe_full.sh`，显示训练进程、CPU/RSS、最近 epoch 行和 summary preview；已给 `scripts/train_p51_financial_patch_transformer.py` 增加 `epoch_start`、`epoch_seconds` 和 timestamp 输出，后续 P86 seed/scale 与 baseline backfill 可估计单 epoch 时间。当前运行中的 `1000/seed7` 仍使用旧进程，不会 retroactively 出现 epoch_seconds |
| done_waiting_optional_backfill | P86.2 same-benchmark comparison | 已新增并同步 `scripts/build_p86_transformer_moe_comparison_report.py`，生成 `results/metrics/p86_transformer_moe_full_comparison_report.md/csv`。报告严格区分同 scale/seed P83/P84/P60 delta、P30 Ridge scale reference 和 missing baseline；当前已填入 P86 `scale=1000 seed7/42/2026` 三个 summary。若后续要给 P86 更严格定性，可补 P83/P84/P60 的 1000 seed42/2026 backfill；当前优先级低于 P87/P88 official |
| closed_not_needed | P86.2b same-scale baseline backfill | P95b 1000 已为负结果，P86 不再作为主线；same-scale backfill 不再是论文必要项 |
| closed_superseded | P86.3 industry-level audit | 已由 P99/P102 的行业切片、sector-neutral RankIC 和行业暴露审计覆盖 |
| closed_superseded | P86.4 economic sanity audit | 已由 P97/P102 对 P92/P96/P95b 的经济与行业暴露审计覆盖 |
| done_updated_waiting_p89_p90 | P86.5 demo / paper integration | 已新增 `Transformer_MoE_主创新展示材料_2026-06-07.md` 和 `demo/p87_industry_prior_moe_teacher_demo.html`，集中整理模型设计、行业来源、P85 消融、P86 full-scale 状态、benchmark 规则、gate heatmap 展示口径、P87/P88 route-prior 方向和论文 claim。当前 demo 已接入 P87/P88 三 seed official negative、P87/P88 official gate audit，并显示 P89 running / P90 waiting；不能把展示页里的 P89/P90 写成效果胜利 |

## P87 Industry-Prior Transformer-MoE

产物：已新增 `P87_Industry_Prior_Transformer_MoE_2026-06-07.md`。目标是把 P86 的普通 condition gate 推进成更清楚的“行业专家 prior MoE”：先把 24 类 `industry_l1` 合并为 6 个可解释行业大类，再用 `industry_expert_id` 对 gate 加弱监督 CE，让专家分工更接近用户提出的“不同类型股票走不同专家”设想。

| 状态 | 子任务 | 验收 |
|---|---|---|
| done | P87.1 行业专家标签 | `scripts/build_p87_industry_expert_labels.py` 已生成 `configs/p87_industry_expert_labels.csv`，5275 行，6 个 expert prior：制造 3531、科技成长 526、金融地产 209、基建资源 534、消费健康服务 407、跨市场 ETF 68 |
| done | P87.2 route prior loss | `scripts/train_p51_financial_patch_transformer.py` 新增 `--moe-route-prior-column` 与 `--moe-route-prior-weight`，在原 return/rank/direction/vol/balance loss 上增加 `CE(gate_logits, industry_expert_id)`，只弱监督 gate，不硬锁专家 |
| done_smoke | P87.3 remote CPU smoke | 远端 30 symbols / 1 epoch / CPU 小模型跑通，写出 `p87_smoke_prior_debug_summary.csv` 与 rankic summary；test h5/h20/h30=0.035309/0.096372/0.127143，macro=0.086275。该结果只证明链路可跑，不作为正式效果结论 |
| done | P87.3b same-benchmark report | 已新增 `scripts/build_p87_industry_prior_moe_report.py`，生成 `results/metrics/p87_industry_prior_moe_report.md/csv`；严格把 CPU smoke 与 official P87 分开，official delta 只在同 scale/seed 下计算 |
| done_negative | P87.4 official CUDA smoke | 已新增 `scripts/launch_p87_industry_prior_moe_detached.sh` 与 `scripts/status_p87_industry_prior_moe.sh`；远端已完成 `scale=300 seed=7/42/2026` 训练。P87 三 seed test macro=0.125319/0.106644/0.124084，mean=0.118682、std=0.010444；相对同 scale/seed P83/P84/P85 的平均 delta=-0.006247/-0.007497/-0.010705。seed2026 只略高于 P83，但仍低于 P84/P85；总体严格定性为强先验负结果。gate 诊断显示 normalized entropy 接近 0、expert spread 约 0.64，说明 route-prior 几乎把 gate 推成硬路由，专家分工更明显但 RankIC 下降 |
| done_official | P87.5 unified gate/industry audit | 已新增 `scripts/build_p87_unified_moe_gate_audit.py`。本机小结果同步默认跳过 285MB 级 `*_directions.csv`，所以 official P87 gate audit 已在远端用已有 directions 生成，再同步小审计结果。产物：`results/metrics/p87_unified_moe_gate_audit_official.md/csv/overall.csv/files.csv`。审计读取 P87 official seed7/42/2026 三份 directions，每份 rows_read=915477、rows_used=497805；P87 overall normalized entropy seed42=0.000328、seed7=0.003970、seed2026=0.020001，显著低于 P85/P86 的约 0.98-0.99，证明 P87 的 gate collapse 是 official 结果而不是 smoke 偶然 |
| done_negative | P88 balanced route-prior MoE | 新增 `--moe-route-prior-balance {none,inverse_sqrt,inverse,effective}` 与 `scripts/launch_p88_balanced_industry_prior_moe_detached.sh` / `scripts/status_p88_balanced_industry_prior_moe.sh`。本地 synthetic 1-epoch smoke 已跑通并生成 `results/metrics/p88_local_synthetic_balanced_route_prior_smoke_report.md`，确认 report 写出 `moe_route_prior_counts` 和 `moe_route_prior_class_weight`；该 smoke 只证明工程路径，不作为效果证据。P87 的 expert prior 分布明显不均衡：制造 3531、科技 526、金融地产 209、基建资源 534、消费健康 407、跨市场 ETF 68。P88 seed7/42/2026 已完成：seed7 h5/h20/h30=0.097179/0.131439/0.122233，macro=0.116950；seed42=0.087709/0.113568/0.118897，macro=0.106725；seed2026=0.100800/0.131579/0.141188，macro=0.124522；三 seed macro mean=0.116066，平均低于同 scale/seed P83/P84/P85。P88-inclusive unified gate audit 已完成并同步，三 seed normalized entropy 约 0.000302-0.006388。严格结论：类别均衡能审计样本不均衡，但在 strong prior 权重 0.03 下仍未解决预测下降 |
| done | P88 report/gate audit family split | `scripts/build_p87_industry_prior_moe_report.py` 与 `scripts/build_p87_unified_moe_gate_audit.py` 已修正：普通 P87 与 balanced P88 在 comparison/stability/gate audit 中分成不同 family，避免 `p87_industry_prior_moe...balanced...` 被混算到普通 P87 |
| done_updated | P87.6 teacher-facing MoE demo | 新增并验证 `scripts/build_p87_moe_teacher_demo.py`，已生成 `demo/p87_industry_prior_moe_teacher_demo.html`。页面已更新为 P87-P93 证据链：P85 scale=300 正向证据、P86 scale=1000 负向复核、P87/P88 strong prior 负结果、P89/P90 rescue 负消融、P91 strength sweep mixed-positive、P92 hidden adapter 和 P93 third-seed confirmation；它是论文/答辩展示材料，不是新的 official 指标 |
| done_updated | P87.7 small-result sync workflow | 新增并更新 `scripts/sync_p86_p87_p88_moe_results_from_ssh.sh`，用于同步 P86/P87/P88/P89/P90/P91/P92/P93 的 summary、rankic_by_date、report、gate audit 和 logs；默认排除 `*_directions.csv`、模型权重、原始数据和 feature matrix，避免本地被大文件拖垮。P91 prior0p002 seed7/42 已用该脚本同步并重建本地报告 |
| done_mixed_rescued_not_winning | P89 weak balanced route-prior MoE | 新增 `scripts/launch_p89_weak_balanced_industry_prior_moe_detached.sh` 与 `scripts/status_p89_weak_balanced_industry_prior_moe.sh`，远端 PID=526882，P88 结束后已自动完成 seed7/42/2026。三 seed h5/h20/h30 mean=0.103316/0.135033/0.136788，macro mean=0.125046、std=0.011891；相对 P83/P84/P85 平均 delta=+0.000116/-0.001133/-0.004341。seed7/2026 比 P83/P84 更强但仍不稳，seed42 明显低于 P83/P84/P85。normalized gate entropy=0.823309-0.945106，说明弱先验解决了 hard collapse；但它低于 P85 coarse `industry_l1`，不能作为最终主模型胜利证据 |
| done_negative_safety_guard | P90 entropy-guarded weak-prior MoE | 已给 `scripts/train_p51_financial_patch_transformer.py` 增加 `--moe-gate-entropy-floor` 与 `--moe-gate-entropy-floor-weight`，在 gate entropy 低于阈值时加入二次惩罚。P90 三 seed 已完成并同步：seed7/42/2026 macro=0.133673/0.111488/0.129984，三 seed mean=0.125048、std=0.011887；相对 P83/P84/P85 平均 delta=+0.000119/-0.001131/-0.004339。它几乎完全复现 P89，normalized entropy=0.823594-0.945106，说明 `entropy_floor=0.35` 没有实际触发有效正则，只能写成 safety guard 负消融，不能替代 P85 |
| done_mixed_prior_audit | P91 route-prior strength sweep | 新增 `scripts/launch_p91_route_prior_strength_sweep_detached.sh` 与 `scripts/status_p91_route_prior_strength_sweep.sh`，并把 report/gate-audit/sync 脚本扩展到 P91 family。三组分支均已完成并同步。`prior=0.002 inverse_sqrt` seed7/42 macro=0.136332/0.117169，两 seed mean=0.126750；`prior=0.001 inverse_sqrt` seed7/42 macro=0.135471/0.117678，两 seed mean=0.126574；`prior=0.005 no_balance` seed7/42 macro=0.133943/0.113956，两 seed mean=0.123950。结论：0.002 inverse_sqrt 是 P91 最好分支，但仍低于 P85 mean=0.129387；0.001 没有单调提升；no-balance 显著退化且 gate entropy 从约 1.76 降到 1.59、expert spread 升到 0.175，说明 inverse_sqrt balance 不是导致不稳的主因，0.005 prior 本身偏强 |
| done_positive_main_candidate | P92 condition-to-hidden adapter MoE | 已给 `FinancialPatchTSTMoE` 和 `FinancialMultiScalePatchTSTMoE` 增加可关闭的 `condition-to-hidden residual adapter`，训练脚本新增 `--moe-condition-adapter-hidden` 和 `--moe-condition-adapter-scale`；默认关闭，不影响 P83-P91。配置 `hidden=32`、`scale=0.10`、`prior=0.002 inverse_sqrt`。P92/P94 三 seed 已完成：seed7 macro=0.132353，seed42=0.126967，seed2026=0.132200；三 seed macro mean=0.130506、std=0.003066，相对同 scale/seed P83/P84/P85 mean 为 +0.005577/+0.004328/+0.001119。gate mean entropy=1.754356、expert spread=0.063504，说明没有 hard collapse。结论：P92/P94 已成为当前主 MoE 卖点 |
| done_mixed_confirm | P93 prior0p002 seed2026 confirmation | P93 已完成 `scale=300 seed2026 route_prior_weight=0.002 route_prior_balance=inverse_sqrt`：h5/h20/h30=0.107409/0.140167/0.140718，macro=0.129432。它高于 P83/P84 seed2026，但低于 P85 seed2026=0.132796；因此 P91 weak prior 可作为机制证据，但不抢 P92 主线 |
| done_positive_confirm | P94 P92 condition-adapter seed2026 confirmation | P94 已完成，复用 P92 配置：`condition_adapter_hidden=32`、`condition_adapter_scale=0.10`、`route_prior_weight=0.002`、`route_prior_balance=inverse_sqrt`，只跑 `scale=300 seed2026`。结果 h5/h20/h30=0.108046/0.141461/0.147093，macro=0.132200；虽然略低于 P85 seed2026 0.132796，但合并三 seed 后 P92/P94 mean 胜出，是主卖点确认实验 |

## P95 数据规模效应科学化实验

目标：把“数据量越大是否训练效果越好”从经验描述改成可复现、可质疑、可写进论文的科学实验。核心原则是不能把不同模型族混在一起直接下结论；必须在同一数据切分、同一 horizon、同一指标、同一随机种子或多 seed 统计下比较。

| 状态 | 子任务 | 产物/验收 |
|---|---|---|
| done | P95.1 冻结规模效应协议 | 固定研究问题：scale=300/1000/3000 是否提升同一模型族的 h5/h20/h30 date-mean RankIC；主指标为 test RankIC macro，辅指标为 per-horizon RankIC、seed std、frozen/cost/流动性边界。禁止用 HGB 的 3000 正结果直接证明 Transformer 的规模效应 |
| done | P95.2 证据分层清单 | 已分为 A 类同模型族严格比较：P51 Transformer 300 vs 1000、P53 token adapter 300 vs 1000、P84/P83 same-seed 300 vs 1000、P85/P92 300 多 seed、P86 1000 多 seed、P95b P92/P94 scale=1000 三 seed；B 类辅助压力测试：P48 3000 risk-aware、P31/P31b HGB；C 类剩余缺口：P96 no-prior 消融未完成、P97 scale=1000/ P96 second-pass 未完成、P92/P94 仍无 3000 同配置 |
| done | P95.3 自动汇总脚本 | 已新增并运行 `scripts/build_p95_data_scale_effect_report.py`，生成 `results/metrics/p95_data_scale_effect_summary.csv`、`results/metrics/p95_data_scale_effect_evidence_matrix.csv` 和 `results/metrics/p95_data_scale_effect_report.md`；已修正 P53 h1 混入 macro 的口径问题，P95 只比较 h5/h20/h30 |
| done | P95.4 首版规模效应报告 | 首版报告明确三类结论：同一模型扩大数据可能下降；相对同 scale baseline 可能仍正；如果加入行业条件/hidden adapter/风险校准，规模扩大才更可能稳定。报告同时列正结果和负结果 |
| done_negative | P95.5 下一轮补跑决策 | P95b：P92/P94 condition-to-hidden Transformer-MoE 同配置 scale=1000，seeds=7/42/2026 已完成。seed7 macro=0.097194，seed42 macro=0.107939，seed2026 macro=0.118554；三 seed macro=0.107896、std=0.010681，低于 P92/P94 scale=300 macro=0.130506，也略低于 P86 scale=1000 macro=0.109020。结论：当前主 MoE 不能直接外推到 1000 池；不再盲目扩大 3000，优先做 P96 no-prior、P97 scale=1000 经济/暴露审计、P99 三 seed 诊断和容量/行业 calibration 归因 |
| done | P95.6 论文写法迁移 | 已在 `实验结论.md` 中形成保守 claim：规模效应不是单调定律，而是金融 TSFM 的 robustness/stress-test；我们的贡献是用统一 benchmark 证明模型结构、行业条件和数据规模之间存在交互 |

## P96 创新点合理性审计与补实验计划

产物：已新增 `P96_创新点合理性审计与补实验计划_2026-06-07.md`。目标是系统检查所有创新点是否有清晰假设、严格 baseline、消融、同测试集结果和失败边界，并把缺的实验排成下一轮训练队列。

| 状态 | 子任务 | 产物/验收 |
|---|---|---|
| done | P96.1 全创新点审计 | 已逐项审计 benchmark、PatchTST、horizon selector、token adapter、multi-resolution gate、short-leg loss、Kronos h12、ETF scorer、scale effect 和 Transformer-MoE；结论是 P60 仍是最稳主结果，P92/P94 是最新主卖点候选但还缺规模化/归因/经济审计 |
| done | P96.2 缺口排序 | 当前最高优先级缺口为：P95b scale=1000、P96 no-prior adapter 消融、P97 MoE top-k/行业暴露审计、P98 same-scale baseline backfill |
| done_negative | P96.3 P95b 规模化训练监控 | P95b scale=1000 seed7/42/2026 已落盘并同步小指标。seed7 test h5/h20/h30=0.094517/0.106740/0.090324，macro=0.097194；seed42=0.096679/0.114392/0.112748，macro=0.107939；seed2026=0.106759/0.126332/0.122573，macro=0.118554。三 seed mean h5/h20/h30=0.099318/0.115821/0.108548，macro=0.107896、std=0.010681；低于 P92/P94 scale=300 macro=0.130506，也略低于 P86 coarse scale=1000 mean=0.109020。严格结论：scale=1000 迁移是负向 stress test，不能声称规模效应；下一步解释失败机制 |
| done_positive | P96.4 no-prior condition adapter 消融 | P96 三 seed 已完成并同步小指标：h5/h20/h30=0.108038/0.141963/0.141476，macro=0.130492、std=0.002981；相对同 seed P83/P84/P85 mean 为 +0.005563/+0.004314/+0.001105，几乎等于 P92/P94 weak-prior adapter macro=0.130506。gate entropy=1.772415、expert spread=0.029757，说明 no-prior adapter 保持很软的 routing，但专家差异更弱。结论：hidden adapter 是主要有效部件，weak route prior 不是收益主因 |
| done | P96.4a P95b/P96 报告分类修复 | 已修复并同步 `scripts/build_p87_industry_prior_moe_report.py` 和 `scripts/build_p87_unified_moe_gate_audit.py`：`p95b_scale1000` 会归为 P95b scale1000 P92，`p96_condition_adapter` 会归为 P96 no-prior adapter，避免新结果被误混入 P87 strong-prior 家族；已同步修复 `scripts/build_p95_data_scale_effect_report.py`，P95b scale-effect 报告会按当前 seed_count 动态写 partial/complete 口径 |
| done_first_pass | P96.5/P97 MoE 经济/行业暴露审计 | 已新增并同步 `scripts/build_p97_moe_economic_industry_audit.py`，远端 scale=300 第一版审计已完成并同步小文件：`results/metrics/p97_moe_economic_industry_audit_remote_p92_scale300_report.md`、`*_rankic_summary.csv`、`*_event_summary.csv`、`*_exposure.csv`；并新增 `P97_MoE经济行业暴露审计小结_2026-06-07.md` 作为论文/答辩口径。关键结论：P92/P94 rank-mean ensemble 在 h20/h30 RankIC 最强（0.155092/0.156855），但 h5 弱于 P83/P84/P85；10bps 非重叠经济仿真中 P92/P94 h20 Top20/TopDrop 净收益最好，h30 则 P84/P85 更强；Top20 frozen-tail 对 `manufacturing_core` 暴露约 71%-74%，需要写成行业集中风险。P95b/P96 落盘后复用同脚本做 scale=1000/no-prior 正式补审计 |
| closed_not_needed | P96.6 same-scale baseline backfill | P95b scale=1000 已确认负向，且 P99/P97/P102 已完成失败诊断；不再补昂贵 baseline backfill |

## P99 P95b 规模负迁移诊断与后续补训练

目标：P95b 三 seed 已确认 scale=1000 负迁移，所以现在要把失败原因拆清楚，而不是继续盲目扩大股票池。这个部分将决定论文里“数据规模效应”到底写成负结果边界、容量不足，还是行业异质性问题。

| 状态 | 子任务 | 验收 |
|---|---|---|
| done_negative | P99.1 P95b scale=1000 三 seed 终局判断 | P95b 三 seed 已完成并重建 `p87_industry_prior_moe_report.md` 和 `p95_data_scale_effect_report.md`。三 seed macro=0.107896，低于 P92/P94 scale=300 macro=0.130506，也略低于 P86 1000 mean=0.109020，正式定性为当前 P92/P94 配置的 scale-transfer failure |
| done_full | P99.2 scale=1000 方向文件行业/流动性切片 | 已新增并同步 `scripts/build_p99_scale_failure_diagnostic.py` 与 `scripts/status_p99_scale_failure_diagnostic.sh`。seed7/42 partial 后，又于 2026-06-07 18:37 完成三 seed full 诊断并同步小文件。rank ensemble 结果显示退化不是简单 low-liquidity/long-tail：top300/high-liquidity 偏弱；行业异质性更明显，`infrastructure_resources` h5/h20/h30=0.085139/0.090035/0.085687，是最差切片，`technology_growth` h20/h30=0.162443/0.154396 很强。gate 侧 seed7 entropy=1.114669、spread=0.522399，显著比 seed42/2026 更硬 |
| done_positive | P99.3 P96 no-prior 归因读数 | P96 三 seed macro=0.130492，几乎等于 P92/P94 macro=0.130506，并且高于 P83/P84/P85 mean。结论：hidden adapter 本身有效，是 P92/P94 的主要贡献；weak route prior 主要增加专家分化，收益贡献很小 |
| closed_future_work | P99.4 容量匹配补训练 | P99/P97/P102 更支持行业异质性与暴露问题，而不是单纯容量不足；容量 smoke 仅保留为未来工作 |
| done | P99.5 论文口径更新 | 已在 P100 收口报告和实验结论中写成“scale is not free lunch”：更多资产不是自动提升，1000 池是压力测试负结果 |

## P100 创新点合理性复核与补实验闭环

目标：把“项目创新点是否合理”从口头判断变成可检查的闭环：每个主创新都要有假设、baseline、消融、失败边界和论文展示方式。当前优先服务最终论文，而不是继续无限制调参。

| 状态 | 子任务 | 验收/下一步 |
|---|---|---|
| done | P100.1 创新点合理性总审计 | 已形成 `P96_创新点合理性审计与补实验计划_2026-06-07.md`，逐项检查 benchmark、PatchTST、token adapter、multi-resolution gate、short-leg loss、Kronos 对照、ETF scorer、scale effect 和 Transformer-MoE；结论是 P60 是稳主结果，P92/P94 是 300 池结构创新，P95b 是 1000 池负向边界 |
| done_positive | P100.2 P96 no-prior 消融训练 | P96 三 seed完成：macro=0.130492，相对 P83/P84/P85 同 seed均值均为正，几乎等于 P92/P94 macro=0.130506。结论：hidden adapter 单独就是主要贡献，weak prior 只是轻微专家分化辅助 |
| done_mixed | P100.3 P97 second-pass 经济/行业暴露审计 | SSH 已完成 `p97_moe_economic_industry_audit_remote_p92_p96_p95b_second_pass`。P96 no-prior 与 P92/P94 RankIC 几乎同级，h30 long-short 净收益/IR/回撤最强；P95b 1000 池 top-k 有正经济信号但 RankIC 退化且回撤/行业暴露更重 |
| done_full | P100.4 P99 三 seed / seed2026 诊断补齐 | 远端 seed2026 directions 已存在；三 seed P99 full 诊断已完成并同步小指标/报告，未拉 800MB+ directions。结论：scale failure 更像行业异质性 + gate seed instability，不是简单长尾/低流动性 |
| done_negative | P100.5 下一轮训练选择 | P101 adapter-scale seed7 smoke 已完成：0.05 macro=0.129735、0.20 macro=0.131531，均未超过 0.10 macro=0.131793；结论是保持 0.10 默认，不继续补 0.20 多 seed，把 GPU 时间转向 P97 second-pass / industry calibration |
| done_for_summary | P100.6 论文图表补强 | 已在 P100/P102 收口文档中明确四张核心图表：scale stress curve、adapter ablation table、sector-neutral RankIC、industry exposure guard；正式论文排版时再转成图 |

## P102 后续最小补实验：行业中性 / 行业校准

目标：P97 显示 Top20 暴露仍明显集中在 `manufacturing_core`，因此下一步最有价值的不是继续大训练，而是小成本验证“行业中性化后信号还剩多少”。

| 状态 | 子任务 | 验收/下一步 |
|---|---|---|
| done_positive | P102.1 sector-neutral RankIC | 已完成 `scripts/build_p102_sector_neutral_audit.py`。P96 sector-neutral h5/h20/h30=0.111541/0.148177/0.147993，较 raw 只小幅下降，说明信号不是纯行业押注 |
| done_mixed_positive | P102.2 industry exposure guard | P96 h20 raw Top20 净收益 0.015709，行业 cap 后 0.017691，单行业占比从 0.70 压到 0.35；h30 cap 会牺牲收益，因此 guard 应 horizon-specific |
| closed_future_work | P102.3 industry-specific calibration | 本轮已用 sector-neutral/capped guard 证明边界；per-industry affine/rank calibration 作为未来工作，不再阻塞当前总结 |
| done_for_paper | P102.4 论文边界图 | 已生成 `results/metrics/p102_sector_neutral_audit_p92_p96_p95b.md/csv`，可直接转成 sector-neutral RankIC 与 exposure-guard 表 |

## P101 No-prior Adapter Scale Sweep

目标：在 P96 证明 no-prior condition-to-hidden adapter 几乎等于 P92/P94 后，进一步检查 adapter scale 是否需要调优。这个实验直接服务最终主创新：如果 0.05/0.20 中有一个超过 0.10，就能把“行业条件 residual adapter”的设计从单点配置升级成可解释的超参曲线。

| 状态 | 子任务 | 验收/下一步 |
|---|---|---|
| done_negative | P101.1 seed7 scale smoke | SSH 已完成 `adapter_scale=0.05` 与 `0.20`。0.05 h5/h20/h30=0.107813/0.143928/0.137465，macro=0.129735；0.20 h5/h20/h30=0.108679/0.145413/0.140502，macro=0.131531；二者均未超过 P96 seed7 0.10 macro=0.131793 |
| closed_no_multiseed | P101.2 多 seed 复核 | 由于 0.20 只接近但没有超过 0.10，0.05 明显更弱，暂不补 seed42/2026；避免把微小 single-seed 差异包装成新提升 |
| done_for_paper | P101.3 论文曲线 | 已修复 `p87_industry_prior_moe_report` 的 P101 variant 聚合 bug，报告现在区分 `adapter_scale=0.05/0.20`。论文表述：adapter scale 存在适中强度，0.10 是当前默认；增强残差强度不等于更强模型 |

## P83 TSFM Migration Audit

产物：已新增 `P83_TSFMMigration_Audit_2026-06-07.md`。

| 状态 | 子任务 | 验收 |
|---|---|---|
| done | P83.1 审查最终 TSFM 主线 | 确认 P60 PatchTST + P53 token adapter 仍是最终主线 |
| done | P83.2 审查 P81/P82 是否相关 | 确认二者是 PatchTST/Transformer-side 分支，而不是 HGB/Ridge 回退 |
| done | P83.3 修复条件列兜底 | `train_p51_financial_patch_transformer.py` 可在缺列时推导 `theme_group/market_region` |
| done | P83.4 新增 P60-init MoE 启动脚本 | `scripts/launch_p83_patchtst_moe_from_p60_detached.sh` 和 status 脚本已就绪 |
| closed_superseded | P83.5 P81 init-from-P60 smoke | 已被 P84/P85/P92/P96 official MoE 训练链路覆盖，不再单独跑 P81 smoke |
| closed_superseded | P83.6 P82 controlled smoke | 多尺度 P82 保留为未来工程分支；当前论文主线已收敛到 P92/P96 |
| done | P83.7 论文迁移决策 | 决策完成：P81/P82 不进入最终主 claim，P92/P96 进入主创新 |

## P81 Transformer-MoE 规模效应迁移

产物：已新增 `P81_Transformer_MoE_Scale_Effect_Plan_2026-06-06.md`；代码入口为 `FinancialPatchTSTMoE` 和 `scripts/launch_p81_patchtst_moe_scale_detached.sh`。

| 状态 | 子任务 | 验收 |
|---|---|---|
| done | P81.1 把 MoE 迁移到 Transformer 架构 | `FinancialPatchTSTMoE` = shared PatchTST backbone + soft gate + 多专家 return/direction/volatility head |
| done | P81.2 训练脚本支持新模型族 | `train_p51_financial_patch_transformer.py --model-family patchtst_moe` |
| done | P81.3 规模效应启动脚本 | `scripts/launch_p81_patchtst_moe_scale_detached.sh` 支持 `SCALES=300 1000 3000` 与多 seed |
| done | P81.4 比较报告脚本 | `scripts/build_p81_transformer_moe_comparison_report.py` 可对比 P30 Ridge、P44 soft-MoE、P60 PatchTST 和 P81 |
| closed_superseded | P81.5 远端 smoke | 被 P84/P85/P92/P96 官方训练覆盖 |
| closed_superseded | P81.6 远端 full | 不再启动，避免重复训练 |
| closed_superseded | P81.7 结果写入论文 | P81 只作为工程演化背景，最终论文写 P92/P96 |

## P82 更强 Transformer 升级

产物：已新增 `P82_More_Transformer_Upgrades_Plan_2026-06-06.md`；代码入口为 `FinancialMultiScalePatchTSTMoE` 和 `scripts/launch_p82_multiscale_conditioned_moe_detached.sh`。

| 状态 | 子任务 | 验收 |
|---|---|---|
| done | P82.1 多尺度 patch | 同时使用 5/15/30 日 patch，兼顾短线扰动和中线趋势 |
| done | P82.2 attention pooling | 让模型对 patch token 做注意力池化，而不是简单 mean |
| done | P82.3 条件化 MoE gate | `board_group/theme_group/volatility_regime/liquidity_regime` 进入 gate embedding |
| done | P82.4 gate 审计输出 | direction 输出包含 condition 字段和 `gate_expert_*` 权重 |
| done | P82.5 远端训练脚本 | `scripts/launch_p82_multiscale_conditioned_moe_detached.sh` 支持 scale/seed/full |
| done | P82.6 gate/condition 审计脚本 | `scripts/build_p82_gate_condition_audit_report.py` 输出 expert usage、condition usage 和 gate separation |
| closed_superseded | P82.7 远端 smoke | 当前不再启动；P82 方法作为未来可扩展结构保留 |
| closed_superseded | P82.8 远端 full | 当前不再启动；避免与 P92/P96 主线重复 |
| closed_superseded | P82.9 论文写入 | 最终论文不把 P82 写成主创新，只在未来工作中提多尺度扩展 |

## P73-P80 论文交付阶段

目标：最终产出一篇课程论文，而不是继续无限制训练。数据截止固定为 2026-06-05；后续不再等待未来真实标签。论文要把 Kronos 的金融 benchmark 思想、TimesFM/Chronos 的 TSFM 评价思想，以及我们的 A 股横截面排序任务统一讲清楚。

### P73 Benchmark Rationale：为什么这个 benchmark 重要

| 状态 | 子任务 | 论文里要回答的问题 | 证据/产物 |
|---|---|---|---|
| done | P73.1 写 benchmark 总动机 | 为什么不能直接拿 TimesFM/Chronos/Kronos 原论文分数硬比？ | 已写入 `P73_Benchmark_Rationale_2026-06-06.md` |
| done | P73.2 解释 all-A 300 same-date RankIC | 为什么主指标是横截面 RankIC，而不是单只股票涨跌准确率？ | 已写入 `P73_Benchmark_Rationale_2026-06-06.md` |
| done | P73.3 解释 h5/h20/h30 | 为什么用 5/20/30 日，而不是只预测明天？ | 已写入 `P73_Benchmark_Rationale_2026-06-06.md` |
| done | P73.4 解释 Kronos h12 same-window | 为什么额外做 h12？ | 已写入 `P73_Benchmark_Rationale_2026-06-06.md` |
| done | P73.5 解释 WQL/OHLC/vol/investment simulation | 为什么不只看 RankIC？ | 已写入 `P73_Benchmark_Rationale_2026-06-06.md` |
| done | P73.6 写 benchmark 局限 | 这个 benchmark 不能证明什么？ | 已写入 `P73_Benchmark_Rationale_2026-06-06.md` |

### P74 Innovation Evidence Matrix：每个创新点怎么展示

产物：已整理到 `P74_Innovation_Evidence_Matrix_2026-06-06.md`，后续 P75 直接按其中的图表清单生成论文结果展示包。

| 创新点 | 借鉴来源 | 我们的设计 | 必须展示的证据 | 是否还需新实验 |
|---|---|---|---|---|
| 分层同测试集 benchmark | TimesFM/Chronos/Kronos 的不同评价口径 | 把 forecasting、RankIC、WQL、OHLC、volatility、investment simulation 分层 | P56/P60/P63/P64/P70/P71 表；新增 benchmark rationale 图 | 不需要新数据，只需整理图表 |
| PatchTST seed-rank ensemble | TimesFM/PatchTST 连续序列建模 | 多 seed 分数转同日 centered rank 后平均 | P60 same-date RankIC 主表，d16/dm32/tiny 对照 | 不需要新训练，需整理主表 |
| Horizon-specific capacity/selector | 多周期 forecasting 思想 | h5 偏 tiny，h20/h30 偏 dm32/fine-tune，dev-locked selector | P60.2c/P60.2d/P60.2m/P60.5 | 不需要新训练，需画 horizon 图 |
| Return-aware / horizon-aware tokenizer | Chronos/Kronos tokenizer | token 不只重构 K线，还辅助 future return/horizon | P52 vs P53 vs official Kronos tokenizer；P53.13.7 ensemble | 不需要新训练，需做 tokenizer ablation 表 |
| Multi-resolution context gate | 长上下文 TSFM | 长 context 不单独预测，只作为 short-context residual gate | P57.4/P57.5 负结果 + P57.8 正结果 | 不需要新训练，需展示“负到正”的逻辑 |
| Dev-locked investment selector | Kronos/Qlib investment simulation | 只用 dev_test 选策略，再在 all/frozen 看成本后组合 | P60.2m/P60.5/P60 Qlib-style simulation | 不需要新训练，需做 locked policy 表 |
| Asymmetric short-leg rank loss | 金融 long-short 失败诊断 | 对 bottom-tail pairwise rank loss 加权，修复 short leg | P60.6/P60.7/P60.8 | 现有 multi-seed 足够，需展示 mixed-positive 边界 |
| H12 residual adapter / direct transfer 对照 | Kronos direct transfer | 用 DLinear/Ridge/reversal/Kronos/TSFM 信号训练 residual rank adapter | P66/P70 exact common 与 post-lock 表 | 不需要新训练，需强调 last20 失败 |
| ETF-specific theme scorer | 金融行业/主题结构 | 对 ETF/fund 单独用主题条件化 rank adapter | P55 strict purged h5/h20/h30 与最新候选 | 不需要新训练，需作为应用扩展 |

### P75 Result Visualization Pack：论文图表清单

产物：已整理到 `P75_Result_Visualization_Pack_2026-06-06.md`，可直接作为 P76 论文正文的图表来源。

| 状态 | 图/表 | 内容 | 来源 |
|---|---|---|---|
| done | Figure 1 系统框架图 | 数据 -> TSFM/PatchTST/token adapter -> benchmark -> investment simulation | `P75_Result_Visualization_Pack_2026-06-06.md` |
| done | Table 1 benchmark 对齐表 | TimesFM/Chronos/Kronos 原任务 vs 我们的对应任务 | `P75_Result_Visualization_Pack_2026-06-06.md` |
| done | Table 2 all-A 300 RankIC 主表 | Ridge/DLinear/P51/P52/P53/P60 h5/h20/h30 | `P75_Result_Visualization_Pack_2026-06-06.md` |
| done | Figure 2 horizon capacity 图 | h5 tiny 强、h20/h30 dm32 强 | `P75_Result_Visualization_Pack_2026-06-06.md` |
| done | Table 3 Kronos direct transfer 对照 | Kronos-small/base n24 与 P70 residual adapter | `P75_Result_Visualization_Pack_2026-06-06.md` |
| done | Table 4 token adapter ablation | P52 deterministic、P53 learned/return-aware/official/adapted ensemble | `P75_Result_Visualization_Pack_2026-06-06.md` |
| done | Figure 3 投资仿真图 | locked selector all/frozen AER、IR、drawdown | `P75_Result_Visualization_Pack_2026-06-06.md` |
| done | Figure 4 short-leg failure and asymmetric loss | short-leg audit 与 asym loss frozen 改善 | `P75_Result_Visualization_Pack_2026-06-06.md` |
| done | Table 5 WQL/OHLC/volatility 补充 benchmark | 概率、价格通道、波动率任务 | `P75_Result_Visualization_Pack_2026-06-06.md` |
| done | Table 6 innovation evidence matrix | 创新点、实验、结论、失败边界 | `P75_Result_Visualization_Pack_2026-06-06.md` |

### P76 Final Paper Draft

产物：已整理到 `P76_Final_Paper_Draft_2026-06-06.md`，后续 P77-P80 负责复现、审计、claim control 和 demo 对齐。

| 状态 | 章节 | 要写的重点 |
|---|---|---|
| done | Abstract | 有限算力、A 股横截面排序、分层 benchmark、PatchTST/token adapter、严谨边界 |
| done | Related Work | TimesFM、Chronos、Kronos、PatchTST、Qlib/RankIC |
| done | Benchmark Design | 为什么这些 benchmark 重要，以及为什么不能混比 |
| done | Method | PatchTST ensemble、token adapter、horizon selector、asymmetric loss |
| done | Experiments | 主 RankIC、Kronos direct transfer、投资仿真、WQL/OHLC/volatility |
| done | Ablation | no-rank/no-CE/patch size/context/tokenizer/capacity/seed/short-leg |
| done | Discussion | 为什么简单因子和 Ridge 很强，为什么 foundation model direct transfer 不一定赢 |
| done | Limitations | 数据到 2026-06-05、非实盘、未训练 Kronos-large、未做大规模多市场预训练 |
| done | Reproducibility | 代码开源范围、数据下载脚本、不能发布原始数据和 token/password |

### P77 Open-source / Reproducibility Checklist

产物：已整理到 `P77_Reproducibility_Open_Source_Checklist_2026-06-06.md`；P15/P16/P18/P19 sync 脚本已清理个人远端默认值。

| 状态 | 子任务 | 决策 |
|---|---|---|
| done | P77.1 检查仓库是否含密码/API token/SSH 信息 | 已扫描；未发现真实 token，Tiingo 只使用环境变量；当前开源范围内个人远端默认值已清理 |
| done | P77.2 开源代码范围 | 建议开源 `scripts/`、`src/`、`configs/`、`demo/`、P73-P76 文档和精选小型 `results/metrics/` |
| done | P77.3 数据开源范围 | 不直接发布全 A 原始行情；提供 baostock/yfinance 下载脚本和数据截止说明 |
| done | P77.4 模型权重开源范围 | 默认不发布大权重；可选发布小 checkpoint 或只给 checkpoint 命名和复现命令 |
| done_plan | P77.5 README 复现入口 | 已列出 README 最终结构：环境、下载、主表、demo、claim boundary |
| done_plan | P77.6 License | 根目录尚无 LICENSE；建议最终由用户确认 MIT 或 Apache-2.0，并说明数据/第三方模型不在许可范围内 |

### P78 Benchmark Correctness Appendix

产物：已整理到 `P78_Benchmark_Correctness_Appendix_2026-06-06.md`，可直接作为论文 appendix 的 benchmark correctness / reproducibility 部分。

| 状态 | 子任务 | 说明 |
|---|---|---|
| done | P78.1 P71 audit 摘要 | 17 PASS / 1 WARN / 0 FAIL / 0 MISSING |
| done | P78.2 split crossing WARN 解释 | train/val h12 有边界 crossing；test crossing=0；论文主 test 可用但训练需标注 |
| done | P78.3 数据截止声明 | 所有论文结论截止到 2026-06-05，不做后验未来标签等待 |
| done | P78.4 指标复算说明 | RankIC、WQL、MAE、long-short、turnover、drawdown 的复算来源 |
| done | P78.5 负结果记录 | long context 单独失败、token LM 排序弱、simple gate 过拟合、last20 失败 |

### P79 Claim Control Table

产物：已整理到 `P79_Claim_Control_Table_2026-06-06.md`，用于论文摘要、实验结论和答辩问答的表述边界。

| 状态 | 可写/不可写 | 口径 |
|---|---|---|
| done | 可写 | 在 all-A 300 same-date benchmark 上，P60 PatchTST rank ensemble 超过 Ridge/DLinear/P51/P52/P53 多数主口径 |
| done | 可写 | 在 A 股 h12 扩窗 direct transfer benchmark 上，部分本地模型超过公开 Kronos-base/small direct transfer |
| done | 可写 | return-aware tokenizer 比纯 token LM / official tokenizer direct adapter 更适合本任务 |
| done | 可写 | asymmetric short-leg loss 改善 frozen 多空的一部分失败模式 |
| done | 不可写 | 超过完整 TimesFM/Chronos/Kronos 论文 SOTA |
| done | 不可写 | 模型可以直接实盘赚钱 |
| done | 不可写 | 预测某只股票明天一定上涨 |
| done | 不可写 | P70 已解决 last20 近期失效 |

### P80 Demo-to-paper Alignment

产物：已整理到 `P80_Demo_to_Paper_Alignment_2026-06-06.md`；`demo/index.html` 已改为默认打开 P61 teacher benchmark card。

| 状态 | 子任务 | 验收 |
|---|---|---|
| done | P80.1 确定最终展示顺序 | P61 teacher card -> P56 benchmark -> P70 h12 -> P55 ETF -> P53 token；P58 可选补充 |
| done | P80.2 每个 demo 对应论文图表编号 | demo 页面上的指标已映射到 P75/P76/P78/P79 |
| done | P80.3 更新最终提交清单 | 把论文、图表、demo、PPT、代码开源说明放进 `最终提交清单_2026-06-06.md` |
| done | P80.4 视觉 QA | 已通过本地 localhost 检查 `demo/index.html` 自动跳转到 P61；旧 P36 demo 不再阻塞 |

## P9 层级主题适配器

| 状态 | 任务 | 产物 |
|---|---|---|
| done | P9 初版：theme-from-flat + within-theme ranker | `scripts/train_p9_hierarchical_theme_adapter.py` |
| done | 跑 personal ETF h5/h20/h30 purged/embargo | `results/metrics/p9_hierarchical_theme_adapter_personal_watchlist_etf_report.md` |
| done | 写入实验结论和报告草稿 | `实验结论.md`、`报告草稿_方法实验与创新点_2026-05-30.md` |
| done | P9 外部验证：US ETF theme universe | `results/metrics/p9_hierarchical_theme_adapter_us_etf_us_etf_theme_report.md` |
| done | P9 guarded policy 汇总 | `results/metrics/p9_guarded_policy_summary.md` |
| done | P9 guarded model 输出 | `scripts/build_p9_guarded_outputs.py`、`results/metrics/p9_guarded_model_report.md` |
| done | P9 frozen validation：最后一段样本只跑一次 | `scripts/evaluate_p14_frozen_holdout.py`、`results/metrics/p14_frozen_holdout_report.md` |
| done | P9 demo 升级：展示 theme layer 和 within-theme layer | `demo/p4_teacher_demo.html` |

## 数据任务

| 状态 | 任务 | 说明 |
|---|---|---|
| done | Tiingo token 获取方式调研 | 登录后访问 `https://api.tiingo.com/account/api/token` |
| done | Tiingo 下载脚本模板 | `scripts/download_tiingo_eod.py` |
| closed_not_required | Stooq 免 token 下载 | 本文数据截止 2026-06-05，A 股主数据已由 baostock 完成，US/ETF 已由 yfinance 完成；Stooq 不再作为当前论文依赖 |
| done | yfinance 美股/ETF 数据下载 | `data/processed/yfinance_us_etf_daily_ohlcv_latest.csv`，18 个 ETF，2018-01-02 到 2026-06-01 |
| done | 建立 US ETF theme universe | AI/tech、broad beta、sector rotation、defensive、global growth |
| done | 用 US ETF 外部验证 P9 | US h5 支持 within-theme，h20/h30 更偏 theme selection |
| done | P30 全 A 股数据扩容 | SSH 使用 `baostock` 下载全 A 股前复权日线；active A 股 universe = 5207，成功合并 5108 只、9,898,274 行 OHLCV；大数据保留在远端 |
| done | P30 规模效应 benchmark | 已完成 50/100/300/1000/3000 档 A 股 h5/h20/h30 RankIC 对照；1000/3000 档表现最稳，all 档因内存压力暂不全量训练 |
| done | P31 大池非线性残差训练 | 1000 股票池完成；HGB direct 在 h5/h20/h30 RankIC 全部超过 Ridge，证明非线性 K线 regime 有增益 |
| done | P31b 3000 池低内存非线性训练 | 3000 股票池完成；HGB direct 在 h5/h20/h30 RankIC 全部超过 3000 Ridge，非线性增益可扩展 |
| done | P32 frozen-tail audit | P31b HGB direct 在 frozen tail h5/h20/h30 仍超过 Ridge，非线性增益不是早期测试窗口偶然 |
| done | P33.1 board-neutral audit | Global HGB 在 h5/h20/h30 的 board-neutral RankIC 均超过 Ridge，证明不是只押板块 beta |
| done | P33.2 board MoE experts | Board MoE 的 RankIC 不如 Global HGB，但 h20/h30 净收益更高，适合作为部署层选择 |
| done | P33.3 cost-aware board selector | 在板块中性 RankIC 不低于 Ridge 的约束下，选择 h5=global_hgb、h20/h30=board_moe_hgb |
| done | P34 latest all-A research scoring | 用 P33.3 selector 在 SSH 全 A 3000 池训练 latest scoring；输出 2991 只可评分股票、Top 30 研究候选和模型卡 |
| done | P35 tradability-aware scoring filter | 在 P34 研究排序上加入 ST/滞后日期/低价/低成交额过滤；2991 只中 2627 只通过，原 Top 30 剔除 3 只风险标的 |
| done | P36 teacher demo integration | 新增 `demo/p36_all_a_research_demo.html`，整合 P30-P35 benchmark、latest candidates、过滤审计、板块均衡和创新主线 |
| done | P37 final report synthesis | 已新增最终课程报告 `P37_最终课程报告_金融TSFM全A排序系统.md` 和答辩讲稿 `P37_答辩讲稿.md` |
| folded | P38 demo visual QA | 旧 P36 demo 已由 P61/P70/P55/P56 最终展示链路替代；最终视觉与论文展示对齐转入 P80，不再单独阻塞旧 demo |
| done | P39 P35 candidate ledger | 已建立 P35 最新研究候选后验 ledger；180 条信号、60 条组合记录，h5/h20/h30 标签均为 pending |
| closed_scope | P39b label backfill | 本文数据截止 2026-06-05，不再等待未来 h5/h20/h30 标签；真实盘面回填作为 future work，不进入本文主实验 |
| done | P40 defense PPT | 已生成 9 页答辩 PPT `deliverables/FinLite_AllA_TSMF_Defense_P40.pptx`；artifact-tool 导出成功，布局 QA 0 error / 0 warning |
| done | P41 5-minute rehearsal script | 已新增 `P41_5分钟答辩彩排稿.md`，按 9 页 PPT 分配约 5 分钟讲稿，并补充常见追问短答 |

## P10 重要度解释

| 状态 | 任务 | 说明 |
|---|---|---|
| done | group permutation importance | `scripts/evaluate_p10_layered_importance.py`，按日期内打乱特征组，看 RankIC 降幅 |
| done | Ridge group contribution | `results/metrics/p10_layered_importance_coefficients.csv` |
| done | per-date explanation | `results/metrics/p10_layered_importance_latest_explanations.csv` |
| done | demo 加解释面板 | `demo/p4_teacher_demo.html` 已加入 P10 重要度区 |

## P11-P14 后续

| 状态 | 任务 | 说明 |
|---|---|---|
| done | P11 multi-resolution Kline memory | 已跑本地 + SSH；h5 memory-only 小幅提升，h20/h30 未超过 flat K线，作为输入增强消融 |
| done | P12 return-bin classification | 已跑本地 + SSH；h5 top-minus-bottom 概率排序优于回归，h20/h30 回归仍更强 |
| done | P13 low-capacity MoE | 已跑本地 + SSH；robust router 能改善 h20 P12，但未超过最佳 flat 单专家，证明小样本 MoE 容易验证集过拟合 |
| done | P14 frozen holdout demo | `demo/p4_teacher_demo.html` 已加入 frozen holdout 面板 |

## P15 GPU 大训练准备

| 状态 | 任务 | 说明 |
|---|---|---|
| done | P15.0 GPU 环境预检 | SSH 已确认 RTX 4060 Laptop GPU、CUDA 12.6、`torch==2.7.1+cu126`、`torch.cuda.is_available()=True` |
| done | P15.1 构建统一训练特征 | personal ETF h5/h20/h30 已构建，39,188 行，见 `data/processed/p15_finlite_personal_watchlist_etf_features_h5_h20_h30.csv` |
| done | P15.2 本地/远端 smoke test | SSH smoke 已确认 `device=cuda`、`amp=True`、checkpoint/summary/RankIC 可写 |
| done | P15.pre 跳过已完成组合 | `scripts/run_p15_gpu_tsmixer_ssh.sh` 已支持 `SKIP_COMPLETED=1`，中断后可续跑，不重复完整组合 |
| done | P15.pre 后台长跑启动 | 新增 `scripts/launch_p15_gpu_full_detached.sh`，用 `nohup` 写入 `results/logs/p15_gpu_full_*.log` |
| done | P15.pre 训练状态监控 | 新增 `scripts/status_p15_gpu_full.sh`，查看 PID、`nvidia-smi`、summary 数量和日志尾部 |
| done | P15.pre 结果同步 | 新增 `scripts/sync_p15_results_from_ssh.sh`，分别同步 metrics、models、logs，避免路径混乱 |
| done | P15.3 GPU 正式 sweep | SSH full 已完成，18/18 个 summary 与 rankic_summary 已同步，本地生成 `results/metrics/p15_gpu_tsmixer_personal_watchlist_etf_full_report.md` |
| done | P15.4 训练监控 | 2026-06-02 19:58 CST 确认进程已结束、GPU 空闲、日志正常 finished，无 warning/error |
| done | P15.5 与轻量模型对照 | 已写入 `P15_GPU_TSMixer_model_card_2026-06-06.md`：P15 context20 三 seed h5 RankIC=0.044832，高于 P9/P12/P13 多数 h5 轻量口径；但 h20/h30 不稳定，P9/P13 flat K线和 P19/P21c 更适合中长线 |
| done | P15.6 最终 model card | 已新增 `P15_GPU_TSMixer_model_card_2026-06-06.md`；结论是 P15 作为 h5 TSFM 专家和早期 GPU 训练证据保留，不替代 P60/P70 最终主线 |

## P16 主题条件多周期 Residual TSMixer

| 状态 | 任务 | 说明 |
|---|---|---|
| done | P16.0 训练脚本 | 新增 `scripts/train_p16_theme_conditioned_tsmixer.py`：共享 TSMixer 主干 + theme/horizon embedding + residual gate |
| done | P16.1 SSH 运行入口 | 新增 `scripts/run_p16_theme_conditioned_tsmixer_ssh.sh`，并补充 launch/status/sync 运维脚本 |
| done | P16.2 主题桶修正 | 不再使用 P15 里全是 `china_broad` 的粗 `theme_group`，改为从 manifest 生成 9 个 coarse theme bucket |
| done | P16.3 本地 smoke | CPU 2 epoch 已跑通，生成 summary/directions/rankic/model/theme_map；h20 smoke RankIC 0.0290，h30 smoke RankIC 0.0312 |
| done | P16.4 SSH GPU smoke | 远端 RTX 4060/CUDA/AMP 已跑通 3 epoch，生成 summary/directions/rankic/checkpoint；h20 RankIC 0.0125，h30 RankIC 0.0200，h5 为 -0.0204 |
| done | P16.5 SSH GPU full | SSH full 已完成，3/3 个 seed 全部同步；见 `results/metrics/p16_vs_p15_context20_report.md` |
| done | P16.6 residual 审计 | 已生成 `results/metrics/p16_theme_residual_audit_report.md`；residual gate 均值约 0.077，未失控 |

## P17-P20 论文差异创新实验

| 状态 | 任务 | 说明 |
|---|---|---|
| done | P17 K-line token transition language | 新增 `scripts/evaluate_p17_kline_token_language.py`，已在 SSH 跑完；h5 token residual 轻微超过 flat K线，h20/h30 明显失败，说明粗粒度手工 token 不能替代连续 K线强度 |
| done | P18 P16 + return-bin CE auxiliary head 初版 | 新增 `scripts/train_p18_probabilistic_theme_tsmixer.py` 和 SSH 入口；smoke + pilot 已完成，ce0.01 h20 RankIC = 0.032572，几乎追平 P16 h20 0.032842，但 h5/h30 未胜出 |
| done | P18 full 多 seed sweep | SSH full 已完成，12/12 个组合已同步；最终结论是 h20 小幅正结果、h5/h30 负结果：P18 最佳多 seed h20 mean RankIC = 0.034052，略高于 P16 h20 = 0.032842 / P15 h20 = 0.025106；但 h5 最佳均值 0.020342 低于 P15/P16，h30 最佳均值 0.024164 也低于 P15/P16。详见 `results/metrics/p18_probabilistic_theme_tsmixer_full_report.md` |
| done | P18b benchmark-driven horizon selector | 已新增 `scripts/build_p18b_benchmark_driven_selector.py`；按 Card C 多 seed mean RankIC 自动选择 h5=P15、h20=P18 ce0.01 return、h30=P15，macro RankIC = 0.037833，高于 P15 0.034850 / P16 0.034548；详见 `results/metrics/p18b_benchmark_driven_selector_report.md` |
| done | P19 TimesFM-style multi-patch/path head | 已新增 `scripts/train_p19_timesfm_path_tsmixer.py`；借鉴 TimesFM，一次输出 h1/h5/h10/h20/h30 return path；pilot 最佳 macro RankIC = 0.032332，未超过 P18b 0.037833 |
| done | P19.1 本地/远端 smoke + 指标格式对齐 | 本地 CPU smoke 和远端 CUDA smoke 均已跑通；summary / directions / rankic_summary 可进入统一 benchmark 报告 |
| done | P19.2 SSH GPU pilot | 远端 RTX 4060 pilot 4/4 组合完成并同步；最佳 h20 = 0.034969 略高于 P18b h20 0.034052，但 h5/h30 未超过，详见 `results/metrics/p19_timesfm_path_tsmixer_pilot_report.md` |
| done | P19.3 P18b 对照复盘 | 已确认 P19 pilot 不能替代 P18b；原因是 path 共享目标牺牲 h5 排名能力，smoothness 约束也没有提升测试集 RankIC |
| done | P19.4 multi-seed full 验证 | 远端 full 12/12 完成；单体 P19 最佳 macro RankIC = 0.036908，仍略低于 P18b 0.037833，但 h20=0.049953、h30=0.046613 明显强于 P18b |
| done | P19c benchmark-driven horizon selector | 新增 `scripts/build_p19c_benchmark_driven_selector.py`；保留 P15/P18b 的 h5，吸收 P19 full 的 h20/h30，macro RankIC = 0.047133，较 P18b 提升 0.009300 |
| done | P20 constrained token gate | 新增 `scripts/evaluate_p20_constrained_token_gate.py`；token 只进 gate，不直接预测收益；risk gate 在 h5 略超 aggressive continuous，h20/h30 自动退回强连续模型 |
| done | P21 standard benchmark protocol | 已固化四张标准 benchmark 卡：Monash Bitcoin 通用 TSFM、Kronos same-window h12、FinLite horizon suite、frozen/theme/cost 审计；详见 `标准Benchmark协议_2026-06-03.md` |
| done | P21b benchmark report generator | 新增 `scripts/build_unified_benchmark_cards.py`；已生成 `results/metrics/unified_benchmark_cards_2026-06-03.md` 和 summary CSV |
| done | P21c locked seed-rank ensemble | 新增 `scripts/build_p21c_rank_ensemble_benchmark.py`；固定 P19c 的 h5/h20/h30 专家选择，只做 3-seed centered rank ensemble，Card C macro RankIC 从 0.047133 提升到 0.054593 |
| done | P22 frozen external validation expansion | 新增 `scripts/build_p22_frozen_external_validation.py`；P21c personal ETF frozen tail h5/h20/h30 仍为正，US ETF h20 frozen 强正，但 China AI extended frozen 为负，说明 ETF/主题轮动更稳、单一拥挤 AI 股票池不稳 |
| done | P4 teacher demo benchmark upgrade | `scripts/build_p4_teacher_demo.py` 已接入 P19/P21c/P22/Card A-D，`demo/p4_teacher_demo.html` 现在展示标准 benchmark、冻结验证、失败边界、Kronos/FinLite 分歧和 K线解释 |
| done | P24 China AI failure analysis | 新增 `scripts/analyze_p24_china_ai_failure.py`；解释 China AI extended frozen 失败来自收益/波动/排序 regime shift，详见 `results/metrics/p24_china_ai_failure_report.md` |
| done | P25 frozen-aware calibration | 新增 `scripts/build_p25_frozen_aware_calibration.py`；不扩大模型，在 P21c 专家上做 horizon-specific calibration + ETF theme regime split，Card C macro RankIC 从 0.054593 提升到 0.071187，frozen macro 从 0.082731 提升到 0.091338 |
| done | P25 asset-level directions export | `scripts/build_p25_frozen_aware_calibration.py` 已新增 `p25_p21c_baseline_directions.csv` 和 `p25_frozen_aware_calibration_directions.csv`，后续评分/demo/回测统一读取逐标的信号 |
| done | P26 actual-style walk-forward backtest | 新增 `scripts/evaluate_p26_p25_actual_style_backtest.py`；用 long-only Top-5、多空 Top/Bottom、10 bps 成本、换手率、回撤、non-overlap frozen tail 检验 RankIC 是否能转成交易口径 |
| done | P26b cost-aware deployment selector | 新增 `scripts/build_p26b_cost_aware_deployment_selector.py`；不偷看 frozen，只用 pseudo-frozen 的实际盘风格指标选择 h5=P21c、h20=P25、h30=P21c，避免 h30 小样本校准风险 |
| done | P27 latest P26b scoring | 新增 `scripts/score_latest_p26b_deployment.py`；刷新个人观察池至 2026-06-03，并把 P26b teacher 蒸馏成最新无标签横截面评分，输出整体/个股/ETF Top |
| done | P28 paper-trading ledger | 新增 `scripts/update_p28_paper_trading_ledger.py` 与 `scripts/evaluate_p28_paper_trading_ledger.py`；2026-06-03 h20 Top-5 已写入无标签 ledger，due_date=2026-07-01，当前 pending |
| done | 写论文差异实验路线 | `论文差异与新增实验路线_2026-06-02.md` |
| done | 写 2026-06-03 升级与论文差距备忘录 | `项目升级路线与论文差距_2026-06-03.md` |

## P43-P47 实验效果升级主线

目标：把后续工作重新收敛到“实验效果提升”，不再只做展示材料。新的主评估口径从单一 RankIC 升级为：

```text
Frozen-tail + Board-neutral + Cost-aware + Turnover-aware
```

### P43 统一金融效果分数：让 benchmark 反向驱动训练

| 状态 | 步骤 | 产物/验收 |
|---|---|---|
| done | P43.1 固化主指标公式：综合 frozen-tail RankIC、board-neutral RankIC、long-only 净收益、top-bottom spread，并加入 turnover penalty | `scripts/build_p43_finance_effect_score.py` 已写清楚权重和 coverage penalty，并已支持读取 P44 summary |
| done | P43.2 读取 P30/P31/P31b/P32/P33 的 all-A 结果，统一成 horizon/model 级别 leaderboard | `results/metrics/p43_finance_effect_leaderboard.csv` |
| done | P43.3 分别输出“纯 RankIC 最强”“冻结尾部最强”“成本后最强”“综合最强”，避免指标互相打架 | `results/metrics/p43_finance_effect_report.md` |
| done | P43.4 用 P43 结果重判 h5/h20/h30 的主模型选择，而不是继续凭单项 RankIC 选模型 | 纳入 P44 后，当前 P43 选择 h5=`p33_global_hgb`、h20=`p44_soft_moe_hgb`、h30=`p44_liquidity_regime_hgb` |
| done | P43.5 标记异常：如果某模型 RankIC 高但净收益低/换手高，要写成风险而不是成果 | `results/metrics/p43_finance_effect_contradiction_audit.csv` |

### P44 Soft MoE：从硬板块专家升级为软 regime 专家

| 状态 | 步骤 | 产物/验收 |
|---|---|---|
| done | P44.1 设计 soft gate 输入：board、近端波动、成交额分位、趋势强度、K线 shock、行业/主题 proxy | gate feature list 已写入 `scripts/train_p44_soft_moe_all_a.py` 和 `results/metrics/p44_soft_moe_report.md` |
| done | P44.2 训练 global expert + board expert + liquidity/regime expert，并让 gate 学习每只股票每天的专家权重 | h20 300-smoke 跑通；1000 池 h5/h20/h30 完整完成；3000 full 因特征构建 RSS 约 10.3GB 被主动中断，后续需低内存重写 |
| done | P44.3 用 P43 分数比较 hard Board MoE、Global HGB、Soft MoE，重点看 h20/h30 是否同时提升净收益和 board-neutral RankIC | `results/metrics/p44_soft_moe_summary.csv`；P43 选择 h20=`p44_soft_moe_hgb`、h30=`p44_liquidity_regime_hgb` |
| done | P44.4 做 gate 解释：展示不同板块、不同波动 regime 下模型更相信哪个 expert，让老师能看懂创新点 | `results/metrics/p44_soft_moe_gate_audit.csv` |
| closed_baseline_only | P44.5 如果 soft gate 过拟合，就退回 constrained soft gate：限制权重熵/最大偏离，避免自由 MoE 偷看噪声 | HGB/Soft-MoE 已降级为 baseline/risk audit；最终 TSFM 主线由 P60/P92/P96/P102 支撑，不再补 P44 |

### P45 训练内风险与可交易性特征：把过滤器前移进模型

| 状态 | 步骤 | 产物/验收 |
|---|---|---|
| done | P45.1 把 P35 的后处理过滤信号改造成训练特征：ST 风险、低流动性、低价、日期滞后、成交额分位 | `scripts/train_p45_risk_aware_ranker.py` 已新增 amount percentile、low liquidity、low price、static ST/name risk、ATR volatility、K-line shock risk |
| done | P45.2 设计 risk-aware target/sample weight：高风险或低流动性样本降低权重，但不直接删除 | `risk_weighted_hgb` 使用 `sample_weight_risk_aware`，保留样本但降低高风险样本权重 |
| done | P45.3 比较“后处理过滤”与“训练内风险感知”的差别，看是否降低换手和错误高分 ST/低流动性股票 | `results/metrics/p45_risk_aware_summary.csv`；发现风险特征提升 RankIC/净收益，但会诱导低流动性高弹性暴露上升 |
| done | P45.4 把交易成本从评估项变成校准项：对高换手模型做 score shrinkage 或 turnover-aware calibration | `results/metrics/p45_turnover_calibration.csv`；cost-aware shrinkage 多数选择 0，risk-guarded shrinkage h5/h20=0.90、h30=0.70 |
| done | P45.5 若收益下降但风险下降，要用 P43 综合分判断是否值得部署，不用单一 RankIC 判死刑 | P43 已接入 P45 和 top-risk exposure；当前选择 h5/h20/h30 均为 `p45_risk_guarded_calibrated`，但仍需 P46 frozen/rolling 审计 |

### P46 Rolling / Purged 多窗口验证：证明不是某一段行情碰巧有效

| 状态 | 步骤 | 产物/验收 |
|---|---|---|
| done | P46.1 设计 all-A rolling split：多个 train/val/test 时间块，h20/h30 使用 purged + embargo 防止标签重叠污染 | 已新增 `scripts/evaluate_p46_all_a_rolling_validation.py`，按 w2021/w2022/w2023/w2024/w2025_2026 年度滚动窗口切分 |
| done | P46.2 对 Ridge、Global HGB、Board MoE、P44 Soft MoE 跑同协议 rolling test | 第一版优先审计 P45：`global_hgb`、`risk_weighted_hgb`、`risk_guarded_calibrated`；1000 池 h20/h30 full 已完成 |
| done | P46.3 输出每个窗口的 RankIC、净收益、回撤、换手，检查强结果是否集中在少数年份 | 已写出 `results/metrics/p46_rolling_by_window.csv`、`results/metrics/p46_rolling_summary.csv` 和 `results/metrics/p46_rolling_validation_report.md` |
| done | P46.4 做 regime 分组：牛/熊/震荡、高波动/低波动、成交额扩张/收缩下分别统计效果 | 已写出 `results/metrics/p46_regime_breakdown.csv`；发现风险模型在部分年份强、部分年份会劣化，需要区分研究最强和部署稳健 |
| done | P46.5 如果 rolling 发现某 horizon 不稳定，就把它降级为探索结果，并更新最终 benchmark 主线 | P46 结论：h20/h30 risk-aware 在 rolling 下仍有正向提升，但 `risk_weighted_hgb` 风险暴露升高，最终主线要同时报告 `rankic_leader` 和 `deployment_guarded` |

### P47 Rolling-aware benchmark selector：把“最强”和“可展示”分开

| 状态 | 步骤 | 产物/验收 |
|---|---|---|
| done | P47.1 读取 P46 rolling summary，统一 h20/h30 的 RankIC、净收益、换手、回撤、风险暴露 | `scripts/build_p47_rolling_model_selector.py` |
| done | P47.2 定义两个选择口径：`rankic_leader` 用于研究强度，`deployment_guarded` 用于风险受控 demo | `rankic_leader` 选择最高 board-neutral RankIC；`deployment_guarded` 需要通过 global-relative risk guard |
| done | P47.3 输出自动选择表和解释报告，避免后续推荐表与实验结论互相矛盾 | `results/metrics/p47_rolling_model_selector.csv`、`results/metrics/p47_rolling_model_selector_report.md` |
| done | P47.4 更新答辩口径：强模型不等于实盘模型，风险受控模型才适合作为 demo 默认展示 | h20/h30 的 `rankic_leader` 均为 `risk_weighted_hgb`，`deployment_guarded` 均为 `risk_guarded_calibrated` |

## P48-P50/P49 已完成归档

这组任务属于 HGB / risk-aware / liquidity guard 的 tabular baseline 和部署审计主线，已经基本完成。它们保留为 baseline、风险控制和答辩里的“金融任务严谨性”证据，但不再作为当前主模型优化方向。

归档结论：

1. P48：3000 池低内存 risk-aware 复验已完成，h30 规模效应更强。
2. P50：liquidity-aware guard v2 已完成，但不替换默认 demo 模型，因为它降低部分流动性风险的同时破坏低价/ST guard。
3. P49：horizon-specific calibration / drawdown / top-k stability 审计已完成，最终保留 research 与 deployment 两套口径。
4. P39b：真实标签回填仍然等待未来日期，是后验验证任务，不属于当前训练主线。
5. P42/P40/P41：后续需要把最新 P51-P53 TSFM 主线同步进 demo/PPT/答辩稿。

### P48-P50/P49 归档详细拆解

| 优先级 | 状态 | 子步骤 | 验收标准 |
|---:|---|---|---|
| 1 | done | P48.1 改写 P45/P46 的特征构建为 chunk/stream 低内存版本 | 已新增 `scripts/evaluate_p48_all_a_lowmem_rolling.py`，全池先预计算 market/target/liquidity context，再按 250 symbols/batch 构造 K线特征 |
| 1 | done | P48.2 先跑 3000 池 h20 smoke，确认输出列与 1000 池一致 | 远端 smoke 已完成：`results/metrics/p48_lowmem_rolling_smoke_summary.csv`；修复一次重复 market 列问题后通过 |
| 1 | done | P48.3 跑 3000 池 h20/h30 full，比较 global/risk_weighted/risk_guarded | SSH full 已完成 5-window rolling；输出 `results/metrics/p48_lowmem_rolling_summary.csv` |
| 1 | done | P48.4 对比 1000 vs 3000 的 RankIC、净收益、风险暴露变化 | P48 full：h20 risk_weighted 相对 global RankIC +0.022010 / net +0.003850；h30 RankIC +0.028098 / net +0.012830，h30 规模效应更强 |
| 1 | done | P48.5 若 3000 仍爆内存，退到分行业/分板块训练后合并排名 | 低内存 batch 方案已跑完 3000 池 full，fallback 暂不触发，作为后备方案保留 |
| 2 | done | P50.1 审计 P48 的风险分量：low liquidity、low price、ST-like 是否被同一个 risk gate 同时解决 | 已新增 `scripts/audit_p50_liquidity_guard_gap.py`；P46/P48 的 h20/h30 都显示 guarded 降低 low price/ST-like，但 low liquidity rate 反而偏高，必须单独建 liquidity guard |
| 2 | done | P50.2 设计 liquidity-aware guard v2：validation 同时选择 alpha shrinkage 与 liquidity penalty | 已在 `scripts/evaluate_p48_all_a_lowmem_rolling.py` 中新增 `liquidity_guarded_calibrated`，并新增 P50 smoke/full launch 与 status 脚本 |
| 2 | done | P50.3 在 P48 full 输出后复跑 h20/h30 的 liquidity guard v2，对比 `risk_weighted`、旧 `guarded`、新 `liquidity_guarded` | P50 full 已完成 5-window；liquidity_guarded 相对 risk_weighted 能降风险，但相对旧 guarded 的 RankIC 更低，且 h30 low price/ST-like 明显回升 |
| 2 | done | P50.4 把 demo 默认模型从旧 guarded 升级为 P50 通过验证的 deployment 模型 | 最终不切换 demo 默认模型，继续使用 `risk_guarded_calibrated`；P50 作为“流动性约束有收益但会破坏低价/ST guard”的负结果记录 |
| 2 | done | P49.1 按 h20/h30 分别拟合 calibration，不再共用同一套 shrinkage | 已新增 `scripts/audit_p49_horizon_specific_calibration.py`；walk-forward horizon-specific calibration 未打败固定 `risk_weighted_hgb`，作为负结果记录 |
| 2 | done | P49.2 把 P46 的 max drawdown 加入选择目标，而不是只作为事后记录 | 已新增 `scripts/build_p49_drawdown_aware_selector.py`，输出 `results/metrics/p49_drawdown_aware_selector_report.md` |
| 2 | done | P49.3 用 validation window 学习 risk gate 阈值，避免手工阈值拍脑袋 | 已新增 `scripts/audit_p49_risk_gate_thresholds.py`，显式记录 P46/P48 每个 window/horizon 的 validation-learned shrinkage |
| 2 | done | P49.4 加入 top-k stability / turnover penalty，降低候选股票频繁跳动 | 已新增 `scripts/audit_p49_topk_stability.py`；P46 与 P48 4-window partial 的 h20/h30 stability selector 均为 `risk_weighted_hgb` |
| 2 | done | P49.5 把 P49 新结果写入 P43/P47 benchmark 体系 | 已新增 `scripts/build_p49_integrated_benchmark_selector.py`；最终口径为 research=`risk_weighted_hgb`，demo/deployment=`risk_guarded_calibrated`，P48 4-window partial 显示 h30 规模效应更强 |
| 4 | closed_scope | P39b.1 保留 2026-06-03 之后的预测候选 ledger，不事后改分数 | ledger 保留为历史产物；本文数据截止 2026-06-05，不再等待未来标签 |
| 4 | closed_scope | P39b.2 等 2026-06-10 后下载新行情，回填 h5 realized return | 关闭为 future work；不进入本文主实验 |
| 4 | closed_scope | P39b.3 计算 filtered top 与 board-balanced top 的真实收益差异 | 关闭为 future work；本文只做既有 test/frozen/investment simulation |
| 4 | closed_scope | P39b.4 检查候选中 ETF/低流动性/ST 风险是否影响真实表现 | ETF/风险讨论已由 P55/P60/P70 覆盖，真实盘面回填不进入本文 |
| 4 | closed_scope | P39b.5 把真实回填写进实验结论，不论正负都记录 | 关闭为 future work；论文局限性中说明未做 post-2026-06-05 live follow-up |
| 5 | folded | P42.1 更新最终 demo 默认模型为 P47 的 `deployment_guarded` | 已被 P61/P62/P70/P80 替代；最终默认 demo 为 P61 teacher benchmark card，P47/HGB 只保留为历史 baseline/risk guard 口径 |
| 5 | folded | P42.2 在 demo 中同时展示 `rankic_leader` 和 `deployment_guarded` 的分歧 | 已由 P60/P61/P62 的“alpha vs 可部署性”和 P70/P55 风险边界展示覆盖 |
| 5 | folded | P40.1 更新 PPT 的 benchmark 页，加入 P46 rolling 与 P47 selector | 已由最终 PPT `deliverables/FinLite_TSFm_Final_Defense_P62.pptx` 替代，主线迁移为 TSFM/PatchTST benchmark |
| 5 | folded | P41.1 更新 5 分钟讲稿，加入“最强不等于可部署”的解释 | 已由 `P62_5分钟最终答辩稿_2026-06-05.md` 覆盖 |
| 5 | done | P38.1 更新最终提交清单，标注哪些结果是 rolling、哪些是单切分 | 已新增 `最终提交清单_2026-06-06.md`，列出最终文件、demo 顺序、可声称/不可声称结论和 pending label 回填 |

## P51 TSFM Transformer 主线纠偏

> 2026-06-04 重要纠偏：P31-P50 的 HGB / risk-aware / liquidity guard 结果只能作为 tabular baseline、风险审计和部署后处理，不能作为最终主模型叙事。后续主线切回 TSFM：用明确的时间序列 Transformer 作为 backbone，对齐 TimesFM / Chronos / Kronos 三篇论文的核心思想。

| 状态 | 步骤 | 产物/验收 |
|---|---|---|
| done | P51.1 新增真正的 patch Transformer 模型，而不是继续用 HGB 当主模型 | 已在 `src/tsfm_finance/models/finlite.py` 新增 `FinancialPatchTransformer`：patch 化时间轴、`TransformerEncoder`、CLS pooling、多 horizon 输出 |
| done | P51.2 新增多周期训练脚本 | 已新增 `scripts/train_p51_financial_patch_transformer.py`，一次输出 h5/h20/h30 return path，并支持 direction、volatility、rank loss |
| done | P51.3 加入论文对应训练目标 | P51 脚本支持 TimesFM-style patch/path、Chronos-style return-bin cross entropy、Kronos-style OHLCV/K线连续特征输入 |
| done | P51.4 远端 smoke test | 先用 CPU torch 跑通 1 epoch；随后修复 WSL CUDA 路径与 venv torch 后，`p51_smoke_remote_cuda` 已确认 `device=cuda`、`amp=True` |
| done | P51.5 personal pilot | 已跑 `p51_personal_patch_transformer_pilot_cpu`：13.3 万参数、context=60、patch=5、2-layer Transformer；test h5=-0.000892、h20=0.009289、h30=0.006730，说明真 Transformer 能跑但还未超过 P19/P21c |
| done | P51.6 修复 CUDA 训练环境 | 远端 WSL2 GPU 环境已修复，CUDA 在 `/usr/lib/wsl/lib`；已用无代理直连安装 `torch==2.12.0+cu126` 到 `.venv-p30`，验证 RTX 4060 `torch.cuda.is_available()=True` |
| done | P51.7 personal CUDA pilot | 已跑 `p51_personal_patch_transformer_cuda_pilot`：87.5 万参数、context=60、patch=5、4-layer Transformer；test h5=0.011911、h20=0.029798、h30=0.041680 |
| done | P51.8 all-A 300 CUDA pilot | 已跑 `p51_all_a_300_patch_transformer_cuda_pilot`：25.7 万 train / 16.6 万 test，多周期 test RankIC h5=0.097801、h20=0.117789、h30=0.121542 |
| done | P51.9 all-A 300 Ridge same-seed baseline | 已跑 `p51_compare_ridge_all_a_300_seed7`；Ridge h5=0.094292、h20=0.115004、h30=0.114152，P51 在 300 池略优，h30 lift 最大 |
| done | P51.10 远端 all-A 1000/3000 规模训练 | all-A 1000 已完成；P51 对 Ridge 仍为正 lift，但绝对 RankIC 低于 300 池，3000 暂缓到低内存/同日期审计后 |
| done | P51.11 benchmark-driven ablation | 已完成 no-CE、no-rank、patch10、single-horizon h20/h30、no-CE 多 seed；结论是 rank loss 有用，CE 不稳定，multi-horizon 优于单 h20/h30 |
| folded | P51.12 更新 demo/report/PPT 主线 | 已由 P53.14/P53.16/P60.9/P61/P62/P70/P55 分阶段完成；最终主线为 TSFM/PatchTST + token adapter + benchmark 审计，HGB/Ridge 只作为 baseline/risk guard |

### P51 训练路线

| 阶段 | 配置 | 目的 |
|---|---|---|
| smoke | context=20, patch=5, d_model=32, layer=1, epoch=1 | 验证工程链路 |
| pilot-personal | context=60, patch=5, d_model=128, layers=4, h5/h20/h30 | 和 P19/P21c 个人池 TSFM 结果对齐 |
| pilot-allA-300 | all-A 300 pool, context=60 | 检查全 A 数据上 Transformer 是否能超过 Ridge baseline |
| scale-allA-1000/3000 | 更大股票池，多 seed | 验证规模效应和稳定性 |
| ablation | no-CE / no-rank / single-horizon / no-patch | 写入最终报告的创新贡献拆解 |

### P51.10 all-A 规模训练详细拆分

| 状态 | 子步骤 | 验收 |
|---|---|---|
| done | P51.10.1 启动 all-A 1000 pool CUDA pilot | 已完成：test RankIC h5=0.092727、h20=0.105601、h30=0.102657；Dataset 构建阶段 RSS 约 10GB、swap 约 7GB |
| done | P51.10.2 跑 all-A 1000 same-seed Ridge baseline | 已完成：Ridge h5=0.087659、h20=0.105222、h30=0.099651 |
| done | P51.10.3 做 300 vs 1000 scale-effect 对照 | `results/metrics/p51_scale_effect_report.md`；300/1000 上 P51 lift 全为正，但 1000 绝对 RankIC 较 300 下降 |
| failed_lowmem | P51.10.4 启动 3000 pool low-memory CUDA pilot | h30-only Patch Transformer 仍在特征构建阶段打满 11GB 内存并 swap 到约 9.5GB，未进入 GPU epoch；已停止 PID=844631，后续需 chunked feature builder 或缩到 2000 |
| done | P51.10.5 统一样本日期审计 | 已生成 `results/metrics/p51_date_intersection_audit.md`；严格交集后 h5/h20 lift 转弱或为负，h30 在 300/1000 池仍为正 |
| done | P51.10.6 P51 Dataset 低内存重写 | 已实现共享 `MultiHorizonSequenceStore`，避免 train/val/test 三份 Dataset 重复复制大 arrays；后续 ablation 已用新版脚本跑通 |

### P51.11 消融实验详细拆分

| 状态 | 子步骤 | 验收 |
|---|---|---|
| done | P51.11.1 no-CE ablation | all-A 300：no-CE macro RankIC=0.115484，高于 baseline 0.112377，说明当前 CE 辅助头未帮到 RankIC |
| done | P51.11.2 no-rank ablation | all-A 300：no-rank macro RankIC=0.109850，低于 baseline，说明横截面 rank loss 有贡献 |
| done | P51.11.3 patch/stride ablation 初版 | all-A 300：patch10/stride5 macro RankIC=0.108130，低于 patch5/stride5，说明过粗 patch 损失 K线细节 |
| done | P51.11.4 single-horizon P51 | h20 single=0.121096、h30 single=0.118488，均未超过 multi-horizon no-CE 对应 h20=0.121694、h30=0.126207 |
| done | P51.11.5 多 seed 稳定性 | no-CE seed7/42/2026 macro 均值=0.101608、std=0.010625；seed7 高分不稳定，不能单独当最终结论 |

### P51.12 demo/report 迁移详细拆分

| 状态 | 子步骤 | 验收 |
|---|---|---|
| folded | P51.12.1 更新 demo 主模型卡片 | P61/P70/P55 已接管最终展示；P51/PatchTST 作为最终 TSFM 主线写入 P62 报告和 PPT |
| folded | P51.12.2 增加规模效应图 | 规模效应已在 P51.10/P60/P62/P72 清单中汇总；3000 因内存边界保守表述 |
| done | P51.12.3 增加论文对应页 | P56 benchmark dashboard、P61 teacher card、P62 PPT 已覆盖 TimesFM/Chronos/Kronos 对应关系 |
| done | P51.12.4 增加失败边界 | P60/P70/P71/P55 已写入个人池弱、single seed、frozen tail、split crossing、last20 失败等边界 |
| done | P51.12.5 更新 PPT/答辩稿 | 已由 `deliverables/FinLite_TSFm_Final_Defense_P62.pptx` 与 `P62_5分钟最终答辩稿_2026-06-05.md` 覆盖 |

## P52 Kronos-style Token LM 主线

> 2026-06-04 新增：开始直接借鉴官方 Kronos 代码思想。Kronos 的核心不是普通回归 Transformer，而是“历史窗口归一化 + K线离散 tokenizer + decoder-only causal next-token prediction + 两级 token head”。P52 做课程算力版复现，用确定性层级 tokenizer 先跑通语言模型训练协议；后续再升级到 learned tokenizer / official tokenizer adaptation。

| 状态 | 步骤 | 产物/验收 |
|---|---|---|
| done | P52.1 阅读官方 Kronos 代码结构 | 已确认官方仓库 MIT；关键模块为 `KronosTokenizer`、`Kronos`、`KronosPredictor`、`finetune/dataset.py`、`train_tokenizer.py`、`train_predictor.py` |
| done | P52.2 提取可借鉴训练机制 | 滑窗采样、past-only normalization、time stamp embedding、hierarchical tokens、causal Transformer、s1/s2 CE loss、OneCycleLR、梯度裁剪 |
| done | P52.3 实现课程算力版 Kronos-style Token LM | 已新增 `scripts/train_p52_kronos_style_token_lm.py`：deterministic hierarchical K-line tokens + causal Transformer + s1/s2 CE |
| done | P52.4 本地/远端 smoke test | 已跑 `p52_smoke_kronos_style_token_lm`：1 epoch CPU，loss=5.2196(test)，报告和模型已输出；RankIC 仅作小样本链路探针 |
| done | P52.5 all-A 300 token LM 训练 | 已完成 `p52_all_a_300_kronos_style_token_lm_cuda`：test loss=1.864152、ppl=6.450466、h1 RankIC=0.033489 |
| done | P52.6 P51 vs P52 对照 | 已完成自回归 probe：h1=0.033501、h5=0.038162、h20=0.037824、h30=0.036783；弱正但低于 P51 h30 |
| done | P52.8 all-A 1000 token LM 规模验证 | 已完成 `p52_all_a_1000_kronos_style_token_lm_cuda`：test loss=1.870534、ppl=6.491760、h1 RankIC=0.030709 |
| done | P52.9 P52 1000 vs P52 300 scale audit | P52 1000 自回归 probe h30=0.028647，低于 P52 300 h30=0.036783；当前 deterministic token LM 没有规模效应 |
| done | P52.10 P53 决策门槛 | 决策：不继续扩大到 3000，进入 P53 learned tokenizer / official tokenizer adaptation |

## P53 Learned / Official Tokenizer Adaptation

> P52 证明 Kronos-style token LM 训练范式可跑通，但 deterministic tokenizer 的 RankIC 较弱且 1000 池没有规模效应。P53 目标是把瓶颈从“模型大小/数据量”转向“tokenizer 质量”：学习更接近 Kronos 的 K线离散表示，或直接调用官方 NeoQuasar tokenizer 做特征/adapter。

| 状态 | 步骤 | 产物/验收 |
|---|---|---|
| done | P53.1 设计 tokenizer 对照协议 | 以 P52 deterministic tokenizer 为 baseline；P53 learned tokenizer 先看 reconstruction/token usage，再用同一 all-A 300 causal LM + probe 对照 |
| done | P53.2 实现 learned tokenizer 小模型 | 已新增 `scripts/train_p53_learned_kline_tokenizer.py`：两级 Gumbel-Softmax K线 tokenizer，s1/s2 token + decoder reconstruction |
| done | P53.3 learned tokenizer smoke | 已完成 `p53_all_a_300_learned_kline_tokenizer_smoke_cuda`：test weighted recon MSE=0.965633，s1 used=62/64，s2 used=101/128，未发生 token collapse |
| done_negative | P53.4 用 learned tokens 重训 P52 LM | `p53_all_a_300_learned_token_lm_cuda` 已完成；同口径 30k 自回归 probe h1=0.033039、h5=0.031124、h20=0.024332、h30=0.019156，h1 接近 P52 但 h5/h20/h30 明显弱于 P52 |
| done_mixed | P53.5 official tokenizer adaptation | 官方 `NeoQuasar/Kronos-Tokenizer-2k` cache/adapter 已完成；token 未 collapse，但 test weighted=0.054244，低于自有 return-aware tokenizer+adapter，说明官方 token 不会自动对齐 A 股横截面收益排序 |
| folded | P52.7 Learned tokenizer / official tokenizer adaptation | 已并入 P53，避免 P52/P53 双编号重复记录 |
| done_positive | P53.6 return-aware tokenizer | 已完成 `p53_all_a_300_return_aware_tokenizer_smoke_cuda`；test auxiliary RankIC h1=0.015477、h5=0.049833、h20=0.071144、h30=0.079060，证明 return-aware 目标比 reconstruction-only 更保留多步收益信息 |
| done_positive | P53.7 learned-token cache | 已完成 `p53_all_a_300_horizon_aware_token_cache`；train/val/test 分别 120000/30000/30000 样本，大 cache 保留在 SSH，本地只同步小报告 |
| done_mixed | P53.8 return-aware tokens 重训 P52 LM | 已完成 `p53_all_a_300_return_aware_token_lm_cuda`；30k 自回归 probe h1=0.036604、h5=0.045437 超过 P52，h20=0.035560、h30=0.034485 接近但略低于 P52 |
| done_positive | P53.9 horizon-aware return tokenizer | 已完成 `p53_all_a_300_horizon_aware_return_tokenizer_smoke_cuda`；test auxiliary RankIC h1=0.031674、h5=0.054733、h20=0.073549、h30=0.080989，相比 P53.6 全周期小幅提升 |
| done_mixed | P53.10 horizon-aware tokens 重训 P52 LM | 已完成 `p53_all_a_300_horizon_aware_token_lm_cuda`；自回归 probe h1=0.034526、h5=0.043050 仍超过 P52，但 h20=0.031205、h30=0.030021 低于 P52/P53.8，说明长周期辅助 head 优势没有传到 LM |
| done_positive | P53.11 cache + horizon-conditioned token adapter | 已完成 `p53_all_a_300_cached_horizon_adapter_cuda`；test RankIC h1=0.033185、h5=0.067748、h20=0.064642、h30=0.071511，显著强于 P52/P53 causal LM 的 h5/h20/h30；注意它不是 causal next-token LM，而是缓存 token 上的 horizon-conditioned sequence adapter |
| done_positive | P53.12 P53.11 稳定性审计 | 多 seed、日期切片、frozen-tail 120 均完成；h5/h20/h30 在全测试集和 frozen tail 中均为 3/3 seed 正，证明 P53.11 不是单 seed/少数日期偶然 |
| done_mixed | P53.13 P53.11 扩容实验 | 1000 pool token cache + adapter 已完成；h5/h20/h30 仍为正，但低于 all-A 300 多 seed 均值，说明简单扩容没有带来 RankIC 规模增益 |
| done | P53.14 P51/P52/P53 统一 TSFM 报告迁移 | 已新增 `P53_最终TSFM主线报告_2026-06-05.md`；HGB/Ridge/risk guard 只作为 baseline、风险审计和部署后处理 |
| done_mixed | P53.15 P53 cached adapter 实盘风格审计 | 已完成 P53.13.7 rank ensemble 的 top-k、换手率、成本后收益、回撤和 frozen-tail 审计；h20/h30 正向，h1 失败，h5 混合 |
| done | P53.16 demo / 答辩材料迁移 | 已新增 P53 teacher demo 和 5 分钟答辩稿；P53 页面保留为 TSFM-token-adapter 主线说明页，当前默认 demo 入口已由 P80 切到 P61 teacher benchmark card |

## P54 P53 TSFM 推荐部署层

> 2026-06-05 新增：P54 不改变 P53 的 Transformer/token-adapter 主模型，也不把 HGB 重新作为主线。它把 P53.13.7 多 seed rank ensemble 当作 alpha 来源，再加一个独立的 deployment guard，用于区分“研究分最高”和“更适合进入看盘候选”的股票。

| 状态 | 步骤 | 产物/验收 |
|---|---|---|
| done | P54.1 实现 P53 部署校准脚本 | `scripts/build_p54_p53_deployment_guard.py` |
| done | P54.2 远端读取全 A OHLCV 补近端风险特征 | 补充 `ret_5d`、`ret_20d`、`ret_60d`、`vol_20d`、`avg_amount_20d`、`drawdown_20d`、`range_pct_5d` |
| done | P54.3 输出 deployment score 与解释 | `results/scores/p54_p53_deployment_guard_20260603_scores.csv`、`results/scores/p54_p53_deployment_guard_20260603_top_candidates.csv` |
| done | P54.4 生成候选报告 | `results/metrics/p54_p53_deployment_guard_20260603_report.md`；997 只评分股票中 706 只通过 guard |
| done | P54.4b 全量 eligible latest inference | `results/scores/p53_latest_rank_ensemble_all_20260603_scores.csv`；同一 P53 adapter 对 4770 只 eligible 股票推断，4204 只通过 P53 基础过滤 |
| done | P54.4c 全量 eligible deployment guard | `results/scores/p54_p53_deployment_guard_all_20260603_scores.csv`、`results/metrics/p54_p53_deployment_guard_all_20260603_report.md`；4770 只评分，3388 只通过 P54 guard |
| done | P54.5 与用户自选股池做单独对照 | `scripts/build_p54_watchlist_report.py`；55 个关注代码中股票覆盖 17/18、ETF/fund 覆盖 0/37；覆盖股票里 13 只通过 guard |
| done | P54.6 做 P54 纸面 ledger | 已新增 `scripts/update_p54_paper_trading_ledger.py`；`results/scores/p54_paper_trading_ledger.csv` 锁定 129 条 pending 信号：全量 Top30 与用户关注池 guarded 13 只，各含 h5/h20/h30；h5 due=2026-06-10、h20 due=2026-07-01、h30 due=2026-07-15 |
| done_positive | P55 ETF-specific watchlist scorer | 已新增 `scripts/build_p55_etf_specific_scorer.py` 与 `demo/p55_etf_watchlist_scorer_demo.html`；覆盖用户关注池 37/37 个 ETF/fund，输出 standard 与 purged 两套报告：`results/metrics/p55_etf_specific_scorer_report.md`、`results/metrics/p55_etf_specific_scorer_purged_report.md`。这是 ETF 专用部署覆盖层，不是完整 P53 token 模型重训；严格 purged/embargo RankIC h5=0.034743、h20=0.078112、h30=0.070948，均高于简单 ETF 因子 |

## P56 Paper Benchmark Alignment

> 2026-06-05 新增：后续训练继续向论文 benchmark 靠拢。TimesFM / Chronos 主要是通用 forecasting benchmark，Kronos 才是金融 K-line benchmark。P56 的目标是把我们现有 P51/P52/P53 结果重新放到论文式表格里比较，而不是只追一个单独 RankIC。

| 状态 | 步骤 | 产物/验收 |
|---|---|---|
| done | P56.1 梳理三篇论文原始 benchmark | 已新增 `论文Benchmark对齐路线_2026-06-05.md`；明确 TimesFM=Monash/Darts/ETT scaled MAE，Chronos=42 datasets WQL/MASE，Kronos=IC/RankIC/volatility/investment simulation |
| done | P56.2 生成 paper benchmark matrix | 已新增 `configs/p56_paper_benchmark_matrix.csv`，汇总每张 card 的 dataset、universe、metric、baseline、current result、next action |
| done_mixed | P56.3 做 all-A same-date return forecasting table | 已新增 `scripts/build_p56_same_date_return_benchmark.py` 和 `results/metrics/p56_same_date_return_benchmark_report.md`；同日期比较已完成，并保留 sampled P52/P53 作为历史审计行 |
| done_negative | P56.3b 做 P53 full-universe same-date 复测 | 已生成 full-test cache `p56b_p53_all_a_300_horizon_aware_token_cache_fulltest`，mean assets≈299.7；P53 rank ensemble h5=0.067735、h20=0.079889、h30=0.088785，仍低于 Ridge/P51 |
| done_mixed | P56.4 补 Kronos-style realized volatility benchmark | 已新增 `scripts/build_p56_volatility_benchmark.py` 和 `results/metrics/p56_kronos_style_volatility_benchmark_report.md`；P51 vol head 好过 rolling naive，但 MAE/R2 输给 Ridge K-line vol baseline |
| done_negative | P56.4b 训练 dedicated Transformer volatility objective | 已新增 `scripts/train_p56_volatility_patch_transformer.py`；vol-only Transformer 优于旧 P51 vol head，但仍输给 Ridge K-line vol：h5 MAE=0.025383、h20=0.044729、h30=0.051775 |
| done_positive | P56.4c 尝试 volatility residual / calibration | 已新增 `scripts/evaluate_p56_volatility_residual_calibration.py`；val-linear stack 在 MAE 上超过 Ridge：h5 0.023648、h20 0.041759、h30 0.048575，但 R2 仍低于 Ridge |
| done_positive | P56.4d 正则化审计 volatility calibration | 已用 `--stack-alphas 0.01 0.1 1.0 10.0` 重跑 `p56d_volatility_regularized_calibration`；stack alpha 三个 horizon 均为 0.01，MAE 仍保持 h5=0.023648、h20=0.041759、h30=0.048575 |
| done_mixed | P56.4e rolling/frozen volatility calibration audit | 已新增 `scripts/evaluate_p56_volatility_rolling_frozen_audit.py` 和 `results/metrics/p56e_volatility_frozen_slice_audit_report.md`；`val_linear_stack` h5/h20/h30 平均 MAE lift 均为正，半年度 MAE 胜率分别为 4/5、3/5、3/5，但 2024H1 和 2026H1 存在失效段 |
| done_negative | P56.4f regime-aware volatility calibration | 已新增 `scripts/evaluate_p56_volatility_regime_gate.py` 和 `results/metrics/p56f_volatility_regime_gate_report.md`；validation 选择 h5/h20 `always_stack`，h30 选择 market vol gate 但 test MAE=0.048928，低于 unconditional stack=0.048575 且低于 Ridge=0.048768，说明简单 gate 不能写成主模型 |
| done_mixed | P56.5 补 Chronos-style probabilistic benchmark | 已新增 `scripts/build_p56_chronos_style_probabilistic_benchmark.py` 和 `results/metrics/p56_5_chronos_style_probabilistic_benchmark_report.md`；all18 tail2 上 FinLiteAdaptive rel WQL vs random walk=0.8216，WQL 改善 17.84%，但 drift_30 更强且该表是统一 residual quantile wrapper，不是 Chronos/TimesFM 原生 sample-path WQL |
| done | P56.6 更新 demo/PPT benchmark 页 | 已新增 `demo/p56_benchmark_dashboard.html`，并在 `demo/p53_tsfm_teacher_demo.html` 侧栏加入入口；页面展示 TimesFM/Chronos/Kronos benchmark card、return RankIC、volatility MAE audit 和 P56.5 WQL 结果 |

## P57 Transformer Backend / Long-context Upgrade

> 2026-06-05 新增：评估 FlashAttention 是否有必要。结论：远端 `.venv-p30` 已经是 `torch 2.12.0+cu126`，PyTorch native Flash SDP 可用；当前 P51/P52/P53 序列长度只有 13/60，独立安装 `flash-attn` 不是优先项。真正值得做的是 long-context Transformer 和后端 guard。

| 状态 | 步骤 | 产物/验收 |
|---|---|---|
| done | P57.1 检查远端 Transformer attention 后端 | 已新增 `Transformer后端升级评估_2026-06-05.md`；确认 RTX 4060、CUDA 12.6、PyTorch native Flash SDP 可用，`flash_attn` 包未安装 |
| done | P57.2 做短/长序列 microbenchmark | seq=60 默认 SDPA 比 math-only 快约 1.3-1.4x；seq=240/512 快约 2-3x 且省显存；seq=13 太短，Flash 无明显收益 |
| done | P57.3 在 P51/P52/P53 训练脚本打印 attention backend guard | 已新增 `src/tsfm_finance/utils/torch_backend.py`，并接入 P51/P52/P53 learned/P53 cached 四个训练入口；`--backend-check-only` 已在远端 `.venv-p30` 验证 CUDA/Flash SDP 输出正常 |
| done_negative | P57.4 P51 long-context pilot | 已完成 all-A 300 context=240/patch=5/no-CE 远端 CUDA pilot；工程成功且 backend guard 正常，但 test RankIC h5=0.048918、h20=0.060239、h30=0.063631，明显低于 context=60 no-CE 的 h5=0.098550、h20=0.121694、h30=0.126207，说明长日线窗口直接堆入会引入 regime 噪声 |
| done_negative | P57.5 P53 long-token adapter pilot | 已新增 `scripts/launch_p57_p53_longtoken_ctx120_pilot_detached.sh` 和 `scripts/status_p57_p53_longtoken_ctx120_pilot.sh`；context=120 token cache/adapter 已完成，test weighted RankIC=0.048560、h5=0.033511、h20=0.048257、h30=0.054753，低于 context60 adapter weighted=0.066711 |
| closed_future_work | P57.6 gradient checkpointing / torch.compile smoke | 条件任务：只在 long-context 显存或速度再次成为瓶颈时启用；当前 P57.4/P57.5 已证明直接加长 context 是负结果，P57.8 已用 recency-gated residual 处理长上下文信息 |
| done_mixed | P57.7 multi-resolution / recency-gated context adapter | 已新增 `scripts/evaluate_p57_multires_context_gate.py` 并在 SSH 跑完。val 选择 `gate_high_disagreement_q0.60_a0.50`，test weighted RankIC=0.066478，略低于 short_only=0.066711；但 test 事后最优 `blend_w0.50` 到 0.071359。关键问题：val overlap 只有 31,780 行、mean assets/date=16.42，说明 short/long val cache 未完全对齐，不能把 test 事后最优写成正式提升 |
| done_positive | P57.8 common-val/full-cache multi-resolution audit | 已在 SSH 完成严格 full/common val-test 审计。overlap：val 534,484 rows、484 dates、mean assets/date=276.08；test 661,780 rows、552 dates、mean assets/date=299.72。validation 选中 `gate_high_disagreement_q0.20_a0.50`，test weighted RankIC=0.070192，高于 short_only=0.065522，证明 long context 虽不能单独预测，但可作为 recency-gated residual 信息 |

### P57.8 详细步骤

| 状态 | 子步骤 | 验收标准 |
|---|---|---|
| done | P57.8.1 生成 full/common val cache | short context=60 full-val samples=136,593；long context=120 full-val samples=133,621；merge 后 val rows=534,484 |
| done | P57.8.2 生成/确认 common test cache | long context=120 full-test samples=165,445；short 使用 P56b full-test cache；merge 后 test rows=661,780 |
| done | P57.8.3 重新运行 validation-selected blend/gate | 已使用 split-specific cache prefix 跑 `p57_common_full_context_gate`，只用 validation 选择权重 |
| done_positive | P57.8.4 写严格结论 | validation-selected gate 的 test weighted RankIC=0.070192，超过 short_only=0.065522；long_only=0.046014，说明创新点是“长上下文 residual gate”，不是“长上下文直接预测” |
| done | P57.8.5 决定下一条训练路线 | 转入 P58：horizon-specific / learnable recency gate，目标是在不扩大 backbone 的前提下把 P57.8 的手工 gate 变成可解释、验证集冻结的轻量 adapter |

## P58 Horizon-specific / Learnable Recency Gate

| 状态 | 子步骤 | 验收标准 |
|---|---|---|
| done_positive | P58.1 horizon-specific validation blend/gate | 已新增 `scripts/build_p58_horizon_specific_context_gate.py` 并在 SSH 完成。按 horizon 选择：h1/h20=`blend_w0.35`，h5=`gate_high_disagreement_q0.20_a0.25`，h30=`gate_high_disagreement_q0.20_a0.50`；test weighted RankIC=0.070514，高于 P57.8 global gate=0.070192 和 short_only=0.065522 |
| done_mixed | P58.2 rolling frozen audit | 已新增 `scripts/evaluate_p58_horizon_gate_slices.py` 并在 SSH 完成。overall P58.1 仍为 0.070514，但半年度切片不稳定：P58.1 在 2024H1/2025H2 最好，short_only 在 2025H1/2026H1 最好，long_only 在 2024H2 最好。因此不能直接部署固定 horizon gate |
| done_mixed | P58.3 guarded gate prototype | 已新增 `scripts/evaluate_p58_guarded_context_gate.py` 并在 SSH 完成。validation 选中 `guard_global_gate_std_delta_high_q0.20`；test weighted RankIC=0.069596，高于 short_only=0.065522，但低于 P57.8 global gate=0.070192 和 P58.1 horizon gate=0.070514；2026H1 仍输给 short_only，因此不能部署，只能作为 guardrail 负/混合消融 |
| done | P58.4 compare against P51/P53 benchmarks | 已更新 `scripts/build_p56_same_date_return_benchmark.py` 并重建 `results/metrics/p56_same_date_return_benchmark_report.md`。P58 multi-resolution rows 已进入 same-date 表：它们优于 P53 single short context，但低于 P53 full-test multi-seed ensemble、Ridge 和 P51 no-CE |
| done | P58.5 demo/report upgrade | 已新增 `demo/p58_multiresolution_gate_demo.html` 并把 `demo/index.html` 默认入口切到 P58 展示页；页面展示 short/long/global/horizon/guarded gate、2026H1 失败边界和 P56 same-date benchmark 位置 |

## P59 Rolling Actual-style Context Selector

> 2026-06-05 新增：P58 的主要矛盾不是“长上下文完全无用”，而是不同市场阶段该信不同专家。P59 不重新训练 Transformer，而是在 P58 的逐日期 RankIC 上做在线选择：对每个 horizon/date，只允许使用过去已经揭晓的 RankIC，并按 horizon 设置 embargo，模拟实际盘中“根据近期表现切换专家”的策略。

| 状态 | 步骤 | 产物/验收 |
|---|---|---|
| done | P59.1 实现 rolling selector | `scripts/evaluate_p59_rolling_context_selector.py`；候选包括 short_only、long_only、global_gate、horizon_gate、guarded_gate |
| done | P59.2 加入 horizon embargo | 默认 h20/h30 不使用最近 20/30 个交易日尚未揭晓的标签，避免在线选择器偷看未来 |
| done_mixed | P59.3 SSH 跑 full actual-style audit | `results/metrics/p59_rolling_context_selector_report.md`；best rolling=`rolling_lb40_penalty0.25_fallback_horizon_gate`，weighted=0.068486，低于 static horizon_gate=0.070514 |
| done_positive | P59.4 近期失效段诊断 | 2026H1 static horizon_gate weighted=0.057031，best rolling=0.071606，说明 rolling selector 能缓解近期 regime 失效 |
| done_mixed | P59.5 最终定位 | rolling selector 牺牲 2024H1/2025H1 等强势阶段换取 2026H1 修复，因此不能替代 P58.1 默认模型；应作为“实盘风格自适应审计”和未来 meta-gate 的证据 |

## P60 Same-test Paper Baseline Expansion

> 2026-06-05 新增：用户要求“在相同测试集下和前面几篇论文的基础上做对比”。P60 的重点不是直接宣称超过 TimesFM/Chronos/Kronos，而是把官方可运行模型、论文常用 baseline 和我们自己的 TSFM 模型放到同一测试集/同一指标里。

| 状态 | 步骤 | 产物/验收 |
|---|---|---|
| done | P60.0 写同测试集对比报告 | `P60_同测试集论文对比与异同点_2026-06-05.md`；区分 Bitcoin forecasting、all-A RankIC、volatility 和 investment-style 审计 |
| done | P60.1.1 跑 Kronos-mini h12 smoke | `p60_smoke_all_a_300_kronos_mini_h12_n1`；链路跑通，单窗口 RankIC=0.002064 |
| done_mixed | P60.1.2 跑官方 Kronos-small h12 minimal subset | `p60_all_a_300_kronos_small_h12_n4`；4 个窗口 mean RankIC=0.053773，4/4 为正，但 MAE=0.043802 弱于 zero_return=0.026476 |
| done_mixed | P60.1.3 加同窗口 K-line 规则 baseline | `results/metrics/p60_all_a_300_kronos_small_h12_n4_same_window_baselines_report.md`；`reversal_40` RankIC=0.096488、`reversal_5`=0.076413，均高于 Kronos-small |
| done_mixed | P60.1b 扩大 Kronos-small h12 calendar windows | `p60_all_a_300_kronos_small_h12_n8` 已完成；Kronos-small RankIC=0.038767、正窗口率=62.5%，低于同窗口 `reversal_5`=0.071345、`reversal_40`=0.067057，说明 n4 正结果偏乐观 |
| done | P60.2 DLinear same-date baseline | 已新增 `FinancialDLinear` 和 P60 DLinear launch/status 脚本；full rank-loss DLinear 已同步，epoch1 为最佳，test/common h5=0.097202、h20=0.108891、h30=0.115999 |
| done_positive | P60.2b PatchTST same-date baseline | 已新增 `FinancialPatchTST` 和 PatchTST launch/status 脚本；date-batch 重版 OOM，但 tiny random-batch smoke 完成：h5=0.104281、h20=0.124948、h30=0.126427 |
| done_positive | P60.2c PatchTST full/multi-seed/frozen audit | seed7/42/2026 已完成；single-seed all-test 均为正，rank-mean ensemble common h5=0.110129、h20=0.130091、h30=0.127746；frozen_tail_120 仍为正但明显下降 |
| done_positive | P60.2d PatchTST capacity ablation | d_model=32 random-batch seed7/42/2026 已完成；common h5=0.108277 低于 tiny h5=0.110129，但 h20=0.134906、h30=0.139007 明显高于 tiny/P51/Ridge，形成 horizon-specific capacity 正结果 |
| done_mixed | P60.2e PatchTST investment-style audit | 已新增 `scripts/evaluate_p60_patchtst_investment_audit.py`；horizon selector 在 nonoverlap/10bps/all 下 h5/h20/h30 long-only 与 long-short 均为正，但 frozen h5/h30 多空为负，部署需 guard |
| done_mixed | P60.2f PatchTST regime/cost guard | 已新增 `scripts/build_p60_patchtst_guarded_policy.py`；research_all_long_short 全窗口强，但 frozen 有 2 个 horizon 为负；conservative_all_long_only frozen 三周期均为正，适合作为部署 guard 候选 |
| done_mixed | P60.2g locked validation guard | 已新增 `scripts/build_p60_patchtst_locked_validation_guard.py`；dev_test 锁定后 h20/h30 frozen 为正，但 h5 仍选择 long-short 并在 frozen 转负，说明需要稳定性/drawdown guard |
| done_mixed | P60.2h stability/drawdown guard | 已新增 `scripts/build_p60_patchtst_stability_drawdown_guard.py`；普通 recent/drawdown guard 仍选 h5 long-short 并 frozen 失败，strict short-leg guard 冻结评估负 horizon=0，但代价是全 long-only、研究收益下降 |
| done_mixed | P60.2i rank-loss/date micro-batch | 已跑 tiny date-rank smoke：rw=0.03 test h5/h20/h30=0.091165/0.105009/0.116607；rw=0.01=0.091938/0.105746/0.116492，均低于 random seed7，但 h30 frozen 更好 |
| done_mixed | P60.2j random-pretrain + date-rank fine-tune | 已给 `scripts/train_p51_financial_patch_transformer.py` 增加 `--init-checkpoint`；seed7 fine-tune 提升 h5 full-test 与 h20/h30 frozen，但 h20/h30 full-test 略降 |
| done_mixed | P60.2k fine-tune multi-seed ensemble | 已完成三 seed fine-tune ensemble；test h20/h30 略高于 tiny random ensemble、frozen h20 明显提高，但未超过 dm32 中长线 |
| done_positive | P60.2l fine-tune investment audit | fine-tune ensemble 在投资审计中修复 frozen h5/h30 多空负收益，且 h30 full/frozen long-only 与 long-short 都显著优于原 selector |
| done_positive | P60.2m locked model/horizon investment selector | 已新增 `scripts/build_p60_patchtst_locked_model_horizon_selector.py`；dev_mean_net_selector 不看 frozen，锁定 h5 fine-tune LS、h20 dm32 LS、h30 fine-tune LO，frozen 三周期全正 |
| done_positive | P60.3a residual quantile calibration / WQL audit | 已跑 Chronos/TimesFM-style WQL 审计；校准后的 PatchTST 分位数预测三周期均小幅优于 zero quantile baseline |
| done_mixed | P60.3b native quantile / sample-path head | 已给 `FinancialPatchTransformer` / `FinancialPatchTST` 增加 `quantile_head`，训练脚本支持 P10/P50/P90 pinball loss 与 WQL/coverage 汇总；w5 h5 WQL=0.674824 明显优于 P60.3a calibration=0.691836，但 h20/h30 弱 |
| done_mixed | P60.3c horizon/quantile weighted native head | 已新增 per-horizon/per-quantile loss 权重并跑 weighted-tail smoke；h20 WQL 略有改善到 0.690544，但 h5/h30 与 RankIC 下降，说明简单加权会破坏排序表征 |
| done_mixed | P60.3d checkpoint-init native quantile adapter | 已从 `p60_patchtst_tiny_robust...seed7.pt` 初始化训练原生概率头；RankIC 保留较好，但 WQL 没有超过 residual calibration，说明概率头需要更强校准/多 seed 或 hybrid selector |
| done_positive | P60.3e hybrid probabilistic selector | 已新增 `scripts/build_p60_hybrid_probabilistic_selector.py`；validation-locked 选择 h5=`init_tiny_w5`、h20/h30=`dm32_affine_residual_quantile`，test macro WQL=0.678227；test oracle 仅为诊断，不作为部署规则 |
| done_positive | P60.4 OHLC price-series benchmark | 已完成 `results/metrics/p60_ohlc_price_series_benchmark_report.md`；Ridge K线在 h5/h20/h30 的相对 current-price MAE=0.965243/0.972384/0.977961，PatchTST calibrated score 在 OHLC date RankIC 上最强 |
| done_positive | P60.5 Qlib-style investment simulation | 已完成 Qlib-like top/drop 投资仿真：locked policy 在 10bps/nonoverlap/all 下 AER h5/h20/h30=0.457981/0.273528/0.307421，frozen=0.036715/0.188319/0.268033；对照策略表保留 top20/topdrop/long-short |
| done_mixed | P60.6 short-leg calibration audit | 已完成 long/short leg 拆解与 dev-locked score-gap guard：h5 frozen 有改善，h20 frozen 下降，h30 多空诊断改善但仍不如 locked long-only；结论是 short leg 需要训练时校准 |
| done_mixed | P60.7 asymmetric short-leg loss seed7 smoke | 新增 pairwise rank bottom-tail 加权；seed7 RankIC h5/h20/h30=0.105866/0.121099/0.121500，低于原 fine-tune seed7，但 frozen long-short mean net h5/h20/h30=0.001262/0.024240/0.007889，均较 date-rank seed7 改善 |
| done_mixed | P60.8 asymmetric short-leg multi-seed + locked selector | 已完成 seed42/2026 与 3-seed ensemble：asym frozen long-short h5/h20/h30=0.000980/0.016827/0.013800，均高于 date-rank fine-tune 的 0.000728/0.015702/0.008601；但 dev-locked frozen mean 略低于原 P60.2m |
| done | P60.9 final benchmark card / demo report upgrade | `P60_最终Benchmark卡片_2026-06-05.md` 已整理默认策略、benchmark、创新分支和答辩口径 |
| done | P61 teacher-facing demo card | 已新增 `demo/p61_teacher_benchmark_card.html`，并把默认 demo 入口切到 P61；用于把 P60 最终 benchmark card 转成老师可快速理解的展示页 |
| done | P62 final report / PPT convergence | 已完成 `P62_最终报告PPT统一口径_2026-06-05.md`、`P62_5分钟最终答辩稿_2026-06-05.md`、`deliverables/FinLite_TSFm_Final_Defense_P62.pptx`、`总结实验结论.md` 和 `P62_最终课程报告正文_2026-06-06.md` |

## P63 Industry / Paper Model Apples-to-Apples Benchmark

> 2026-06-06 新增：用户要求用业界模型做非常严谨的对照。P63 不再把 h5/h20/h30 与 Kronos h12 混比，而是冻结 all-A 300 h12 same-window protocol，把 Kronos-base、Kronos-small、reversal、Ridge、DLinear、PatchTST 放到同一股票池、同一窗口、同一目标、同一指标下比较。

| 状态 | 步骤 | 产物/验收 |
|---|---|---|
| done | P63.0 冻结 h12 benchmark protocol | 固定 all-A 300 symbols、target_end dates、horizon=12、context=40、calendar_step=20、n8、RankIC/MAE/direction/long-short 指标；禁止 test 后验改窗口 |
| done | P63.1 检查远端 Kronos-base 可加载性 | 远端直连 HuggingFace 卡住，改用 `HF_ENDPOINT=https://hf-mirror.com` 下载；n1 dry-run 成功，cache≈391M，单窗口 RankIC=0.167047，仅作可运行性验证 |
| done | P63.2 跑 Kronos-base h12 n8 direct benchmark | Kronos-base n8 已完成：RankIC=0.049741，高于 Kronos-small=0.038767，但低于 reversal_5=0.071345/reversal_40=0.067057；MAE/MASE 弱于 zero-return |
| done | P63.3 补 h12 Ridge / DLinear / PatchTST baseline | full-test h12 已完成：DLinear=0.107014、Ridge=0.103813、PatchTST seed7/42/2026=0.094492/0.059098/0.100583 |
| done | P63.4 构建 apples-to-apples leaderboard | strict n8 final：reversal_5=0.071345、Kronos-base=0.049741、PatchTST seed2026=0.044481、Kronos-small=0.038767、Ridge=0.035952、DLinear=0.027558 |
| moved_to_P64 | P63.5 必要时扩窗到 n16/n24 | n8 已揭示窗口敏感性；扩窗严谨性工作独立成 P64，避免 P63 的已完成结论和新长跑混在一起 |
| done | P63.6 更新最终报告口径 | 已更新 `总结实验结论.md`、`实验结论.md`、`P63_业界模型严谨对照计划_2026-06-06.md` 和 TODO；结论是不能声称超过 Kronos-base，但已完成严谨同 benchmark 对照 |

## P64 Kronos h12 扩窗严谨对照

> 2026-06-06 新增：P63 已经完成 n8 apples-to-apples 对照，但 n8 只有 8 个 calendar windows，结论容易被质疑为窗口偶然。P64 的目标不是换题，而是在同一 all-A 300 / h12 / context40 / calendar-window 协议下，把公开 Kronos-small/base 与我们的 h12 模型扩到 n16，必要时再 n24。

| 状态 | 步骤 | 产物/验收 |
|---|---|---|
| done | P64.1 启动 Kronos-base h12 n16 direct benchmark | 已完成 `p60_all_a_300_kronos_base_h12_n16`：Kronos-base mean RankIC=0.063438、positive=62.5%、long-short=0.011275；MAE=0.052285/MASE=1.735467，仍弱于 zero-return MAE=0.022254 |
| done | P64.2 启动 Kronos-small h12 n16 direct benchmark | 已完成 `p60_all_a_300_kronos_small_h12_n16`：Kronos-small mean RankIC=0.067314、positive=75.0%、long-short=0.011259；MAE=0.045559/MASE=1.518687，仍弱于 zero-return |
| done | P64.3 构建 n16 same-window baselines | 新增并运行 `scripts/build_p64_h12_n16_leaderboard.sh`；最终 n16 表已包含 small/base/reversal/Ridge/DLinear/PatchTST |
| done_mixed | P64.4 输出 n16 leaderboard 与窗口稳定性审计 | n16 最终：reversal_40=0.099058、DLinear=0.095704、Ridge=0.088878、PatchTST seed2026=0.086796、PatchTST seed7=0.075454、reversal_5=0.072406、Kronos-small=0.067314、Kronos-base=0.063438；已新增 `scripts/build_p64_window_stability_report.py` 和 `results/metrics/p64_h12_window_stability_report.md`，量化 n8->n16 排名翻转 |
| done_mixed | P64.5 决定是否继续 n24 或改做 Kronos finetune | n24 已完成，实际有效 23 windows：reversal_40=0.081169、Ridge=0.065556、reversal_5=0.063333、DLinear=0.060017、Kronos-small=0.057195、PatchTST seed2026=0.056216、Kronos-base=0.052138。n24 支持“本地模型高于 base direct”，但不支持“所有本地模型高于 small”；下一步若继续提升，应显式建模 reversal/regime 或做 Kronos finetune |
| done | P64.6 更新报告与答辩话术 | n24 结论已写入 `总结实验结论.md`、`实验结论.md`、P62 报告和 P60 benchmark card；`results/metrics/p64_h12_window_stability_report.md` 已包含 n8/n16/n24 稳定性审计 |

## P65 Reversal-aware Regime / Rolling Selector

> 2026-06-06 新增：P64 证明公开 Kronos direct transfer 不是 A 股 h12 的无条件最优，但也暴露出更尖锐的问题：`reversal_40` 在 n16/n24 中仍是最强 RankIC 基线。P65 的目标不是再堆模型，而是围绕这个强基线做科学控制：什么时候反转强，什么时候模型强，能否用不偷看未来标签的 rolling selector 或 residual adapter 超过它。

| 状态 | 步骤 | 产物/验收 |
|---|---|---|
| done | P65.1 reversal/model 窗口诊断 | 新增 `scripts/build_p65_reversal_aware_selector.py`，输出 `results/metrics/p65_reversal_aware_selector_report.md`；oracle 上限 RankIC=0.179889，说明窗口间确有可切换空间，但不是可部署结果 |
| done_negative | P65.2 rolling selector 审计 | 只用过去 k 个窗口选择模型，最好 `rolling_rankic_ir_lb3_warm3` RankIC=0.056904，低于同日期固定 reversal_40=0.076819；简单滚动选择不可靠 |
| done_mixed | P65.3 residual/adapter 设计决策 | 新增 `scripts/build_p65_reversal_residual_blend.py`；dev 锁定 `score=rank(reversal_40)+1.0*rank(reversal_5)`，test RankIC=0.086468，略低于 reversal_40=0.088695；grid 里有 test 更强组合但不能后验选择 |
| done | P65.4 更新最终报告 | P65 结果已写入 `实验结论.md`；结论是下一步要训练 reversal residual adapter 或做 Kronos finetune，而不是把 rolling selector 当最终模型 |

## P66 Reversal Residual Adapter / Finetune Candidate

> P65 说明简单 rolling selector 和 validation-locked rank blend 都不能稳胜 `reversal_40`。下一步如果继续提升实验效果，应把 `reversal_40` 当成 strong prior，在训练目标里学习 residual，而不是事后选模型。

| 状态 | 步骤 | 产物/验收 |
|---|---|---|
| done | P66.1 构建 residual label | 已在 `scripts/train_p66_reversal_residual_adapter.py` 构造 `residual_label = rank(true_h12_return) - rank(reversal_40)`，只保留每窗不少于 250 只股票的有效窗口 |
| done | P66.2 训练轻量 residual adapter | Ridge residual adapter 使用 Ridge/DLinear/PatchTST/Kronos/short-reversal/vol signals；验证集锁定 alpha=100、shrink=0.75 |
| done_positive | P66.3 strict train/val/test 验证 | train8/val5/test10：train-only adapter test RankIC=0.076898，refit train+val adapter=0.071828，均高于同段 reversal_40=0.060284 |
| done_mixed | P66.4 报告对照 | 结果写入 `results/metrics/p66_reversal_residual_adapter_report.md`；P66 超过 reversal_40 和 Kronos direct transfer，但未超过同段 reversal_5=0.087083，说明下一步应做 dual-reversal / blocked validation |

## P67 Dual-Reversal / Blocked Validation Adapter

> P66 证明 residual adapter 可以修复 `reversal_40` 的部分错误，但同段 `reversal_5` 更强；同时 P66 grid 里 test 事后最优 shrink=1.0 可到约 0.107762，而验证集锁定 shrink=0.75 只能到 0.076898，说明问题不只是模型表达力，也包括验证集选择规则和短/长反转 regime 切换。

| 状态 | 步骤 | 产物/验收 |
|---|---|---|
| done | P67.1 双基线 residual label | 已构造 `base=(1-mix)*rank(reversal_40)+mix*rank(reversal_5)`，residual label 为 `rank(true)-base` |
| done_mixed | P67.2 blocked/rolling validation | 三段 blocked validation 锁定 mix_weight=0、alpha=1000、shrink=0.75；说明 pretest 仍偏向长反转 |
| done_mixed | P67.3 dual-base gated adapter | P67 不是学习式 gate，而是先做 dual-base mix 网格；结果没有选择 reversal_5，暴露 regime shift |
| done_negative | P67.4 same-window leaderboard 更新 | test10：P67=0.071059，高于 reversal_40/Kronos，但低于 reversal_5=0.087083，也低于 P66 train-only=0.076898 |
| done | P67.5 报告边界 | P67 失败边界已明确：短/长反转朴素因子非常强，且 pretest 与 test 的反转周期偏好发生切换；下一步需要显式 market-regime classifier 或 TSFM finetune |

## P68 Explicit Reversal-Regime Classifier / TSFM Finetune Decision

> P67 说明单纯 blocked validation 不足以捕捉短/长反转切换。下一步有两条路：一条是继续围绕反转做市场状态分类器，另一条是回到 TSFM 主线，对 PatchTST/Kronos-style 模型做 h12 finetune，让模型自己学习这类切换。优先级应由低成本 regime audit 决定。

| 状态 | 步骤 | 产物/验收 |
|---|---|---|
| done | P68.1 日期级 regime 诊断 | 已生成 `results/metrics/p68_reversal_regime_audit_date_table.csv`，逐日期列出 reversal_5/reversal_40 谁赢；pretest 长反转强，test 短反转阶段性增强 |
| done_positive | P68.2 regime classifier smoke | validation 锁定规则 `p63_dlinear_h12_corr_long<=0.367708`；pretest selected RankIC=0.116119，test=0.099317 |
| done_positive | P68.3 deployment-safe selector | 规则只使用 context-time model-score correlation，不直接使用未来收益作特征；test 超过 always short/long 和 P66/P67 |
| done_positive | P68.4 selector directions / leaderboard | 已生成 `results/metrics/p68_reversal_regime_selector_report.md`；test RankIC=0.099317、IR=0.961377，高于 P66/P67 与 reversal_5/40；source windows test 选择 reversal_40=7、reversal_5=3 |
| done_mixed | P68.5 rolling/frozen / investment 审计 | 已新增 `scripts/audit_p68_reversal_regime_selector_investment.py` 和 `results/metrics/p68_reversal_regime_selector_investment_audit_report.md`。all/test Top20 10bps long-only 与 long-short 均超过 reversal_5/40；5-window rolling RankIC/long-short net 均保持正；但 frozen_last5 long-short net 低于 reversal_5，3-window rolling 仍有负块 |

## P69 Expanded h12 Regime Selector / Finetune Decision

> P68 已经在 23 个 h12 same-window 上形成正结果，但样本仍偏少，且 frozen_last5 多空不占优。P69 的目标是决定这个 regime selector 能不能成为最终 h12 创新主线，还是应该转向 PatchTST/Kronos-style h12 finetune。

| 状态 | 步骤 | 产物/验收 |
|---|---|---|
| done | P69.1 检查远端 full h12 directions | 已确认并使用 P63 full-test Ridge/DLinear/PatchTST h12 directions，同时重建 reversal_5/reversal_40 full-test directions |
| done_mixed | P69.2 扩展 P68 到更多日期 | 已生成 `results/metrics/p69_expanded_h12_regime_selector_report.md`。test_all=571 dates、post_lock=214 dates；selector post-lock RankIC=0.054461，高于 reversal_5 但低于 DLinear/Ridge/reversal_40/PatchTST |
| folded | P69.3 frozen-tail selector guard | 已转入 P70 统一处理 last60/last20 全模型退化和 short-leg 风险；P70.2/P70.3/P70.4 已完成 recent guard、residual adapter 和 same-benchmark report |
| done_mixed | P69.4 finetune decision | 扩窗后 P68/P69 不足以作为最终 h12 主模型；决策转向 P70：围绕 DLinear/Ridge/PatchTST/reversal_40 做 expanded-window TSFM fine-tune 与 frozen-aware guard |

## P70 h12 Expanded Benchmark Improvement

> P69 说明 P68 在 23 个 h12 same-window 上的提升是真实的局部结果，但扩到 571 个 test dates / 214 个 post-lock dates 后不足以作为最终 h12 主模型。P70 的目标是直接围绕更强的 full-test baseline 提升：DLinear、Ridge、PatchTST seed2026、reversal_40，而不是继续只扩大 P68 selector。

| 状态 | 步骤 | 产物/验收 |
|---|---|---|
| done | P70.1 expanded h12 leaderboard freeze | 已新增 `scripts/build_p70_h12_expanded_benchmark_freeze.py`，生成 `results/metrics/p70_h12_expanded_benchmark_freeze_report.md`、leaderboard 和 decision table；明确 P70 必须超过 post-lock DLinear/Ridge/reversal_40 等强锚点 |
| done_mixed | P70.2 frozen-aware recent guard | 已新增 `scripts/build_p70_recent_guard_audit.py`。first120 validation 选出的 guarded policy 可把 after120 mean net 提到 0.021263，但 last20 仍为 -0.050745；last20 no-trade 转正 0.004025 是 oracle 诊断，不能写成可部署提升 |
| done_mixed | P70.3 TSFM h12 fine-tune target | 已新增并修复 `scripts/train_p70_h12_residual_adapter.py`，在 SSH 上训练 residual rank adapter；用 pre-lock 训练、calibration 锁 alpha/shrink。post-lock 214 dates 上 residual-DLinear RankIC=0.094046，高于 DLinear=0.086123、Ridge=0.077450、reversal_40=0.070614；但 last20 residual 仍为负 |
| done | P70.4 same-benchmark report | 已新增 `scripts/build_p70_same_benchmark_report.py`，输出 `results/metrics/p70_same_benchmark_report.md`、leaderboard 和 decision table；exact common 11-window 对照中 residual-Ridge=0.103189，高于 Kronos-small=0.052370、Kronos-base=0.033989，但该表是 post-lock 子集，不等于完整 n24 SOTA |
| done | P70.5 demo/report update | 已新增 `demo/p70_h12_residual_adapter_demo.html` 并把 `demo/index.html` 默认入口切到 P70；页面展示 post-lock RankIC、long-short net、Kronos exact common 11-window 对照和 last20 failure boundary。`P62_最终课程报告正文_2026-06-06.md` 与 `P60_最终Benchmark卡片_2026-06-05.md` 已同步 P70 口径 |

## P71 Benchmark Correctness Audit

> P71 的目标是先证明当前 benchmark 口径可信，再继续优化模型强度。审计范围包括 RankIC 汇总、投资仿真净收益/换手/回撤口径、P64 h12 同窗口对照、P69/P70 扩窗表、简单反转因子是否偷看未来、split 边界污染和所有 summary 是否能从底层 CSV 复算。

| 状态 | 步骤 | 产物/验收 |
|---|---|---|
| done | P71.1 修复 P56 overlap 元数据 | `scripts/build_p56_same_date_return_benchmark.py` 已修复 `models` 字段：现在按每个 horizon 的实际模型集合输出；远端 h1=7 个模型，h5/h20/h30=14 个模型，common dates 均为 552 |
| done | P71.2 统一审计脚本 | 已新增 `scripts/audit_p71_benchmark_correctness.py`，输出 `results/metrics/p71_benchmark_correctness_audit_report.md`、`checks.csv` 和 `recompute_diffs.csv` |
| done | P71.3 本地与 SSH 复核 | 本地和远端均通过；最终远端审计为 17 PASS / 1 WARN / 0 FAIL / 0 MISSING |
| done | P71.4 反转因子泄漏审计 | `target_return_12` 重算 mismatch=0，`reversal_40=-past_return_40` 重算 mismatch=0；结论是强反转 baseline 来自历史价格结构，不是未来标签泄漏 |
| done_mixed | P71.5 split 边界风险标注 | train/val 中 h12 标签窗口跨 split 边界共 6732 行，test crossing=0；这不推翻 test benchmark，但后续训练/模型选择应使用 purged/embargo 或把风险写进报告 |

### P62 final report / PPT convergence 详细拆分

| 状态 | 子步骤 | 验收标准 |
|---|---|---|
| done | P62.1 拆分最终答辩口径 | TODO 明确区分“P53 token adapter 主线”和“P60 PatchTST/benchmark 最终结果”，不再混用 HGB 作为主模型 |
| done | P62.2 生成最终报告/PPT统一口径稿 | 新增 `P62_最终报告PPT统一口径_2026-06-05.md`，包含论文异同、核心指标、创新点、边界和 slide-by-slide 结构 |
| done | P62.3 生成新版 5 分钟答辩稿 | 新增 `P62_5分钟最终答辩稿_2026-06-05.md`，把 P53/P60/P61 收敛成一套可讲述脚本 |
| done | P62.4 更新正式 PPTX | 已生成 `deliverables/FinLite_TSFm_Final_Defense_P62.pptx`，9 页最终答辩 deck；artifact-tool 导出成功，布局检查 0 error / 7 warning，预览确认可读 |
| done | P62.5 更新课程报告正文 | 已新增 `P62_最终课程报告正文_2026-06-06.md`，将旧 HGB 主线收敛为最终 TSFM/PatchTST + token adapter + benchmark 审计报告；旧 P37 文件保留为历史版本 |

### P53 当前优先级详细拆分

| 优先级 | 状态 | 子步骤 | 验收标准 |
|---:|---|---|---|
| 1 | done | P53.11.1 预计算 learned-token cache | `results/metrics/p53_all_a_300_horizon_aware_token_cache_report.md`；train/val/test cache 均无 return NaN，s1/s2 token 未 collapse |
| 1 | done | P53.11.2 训练 cached horizon-conditioned adapter | `results/metrics/p53_all_a_300_cached_horizon_adapter_cuda_report.md`；test h5=0.067748、h20=0.064642、h30=0.071511 |
| 1 | done | P53.12.1 写入 P53 对照报告和实验结论 | 已更新 `实验结论.md`、`P53_近期工作流与创新点总结_2026-06-04.md` 和 P53 对照报告；明确区分 causal LM probe 与 cached adapter |
| 1 | done | P53.12.2 多 seed cached adapter | 已完成 seed 7/42/2026；test mean RankIC h5=0.056166、h20=0.064928、h30=0.071111，三个 seed 的 h5/h20/h30 全部为正 |
| 1 | done | P53.12.3 frozen-tail/date-slice 审计 | 已生成 `results/metrics/p53_all_a_300_cached_horizon_adapter_cuda_multiseed_date_slices_report.md`；frozen-tail 120 mean RankIC h5=0.033100、h20=0.043983、h30=0.048764，均为 3/3 seed 正 |
| 2 | done | P53.13.1 1000 pool token cache | 已完成 `p53_all_a_1000_horizon_aware_token_cache`；train/val/test=240000/60000/60000，return NaN rate=0，大 cache 只保留在 SSH |
| 2 | done_mixed | P53.13.2 1000 pool cached adapter | 已完成 `p53_all_a_1000_cached_horizon_adapter_cuda`；test h5=0.049411、h20=0.057523、h30=0.057920，正向但低于 300 pool 多 seed均值 h5=0.056166、h20=0.064928、h30=0.071111 |
| 2 | done_mixed | P53.13.3 pool-specific tokenizer/adaptation | tokenizer adaptation 正结果：test h5=0.058518、h20=0.077587、h30=0.070252，s1/s2 used=64/128；adapted adapter test h5=0.040373、h20=0.057406、h30=0.067603，说明 domain adaptation 修复 h30 但牺牲 h5 |
| 2 | done_mixed | P53.13.4 horizon-specific domain selector audit | 已生成 `results/metrics/p53_1000_horizon_domain_selector_report.md`；validation 会全选 adapted，test-oracle 显示 h5/h20 用 original、h30 用 adapted 可把 weighted 提到 0.059561，但不能用 test 作弊选择 |
| 2 | done_positive | P53.13.5 h5-aware tokenizer adaptation | 已完成短周期偏置 tokenizer；test h5=0.068323，证明 h5 下降不是不可避免的规模扩容副作用 |
| 2 | done_mixed | P53.13.6 rolling/frozen horizon selector | 可部署 selector 未超过 adapted 单专家；test oracle 上限 weighted=0.060359，说明不能用 test 作弊选择专家 |
| 2 | done_positive | P53.13.7 adapted 1000 multi-seed rank ensemble | rank_mean_ensemble test weighted=0.075281，成为当前 P53 1000 pool 主结果 |
| 3 | done | P53.14.1 写 P51/P52/P53 统一模型卡 | `P53_最终TSFM主线报告_2026-06-05.md` 已解释 P51/P52/P53 异同 |
| 3 | done | P53.14.2 更新 demo 主线页面 | `demo/p53_tsfm_teacher_demo.html` 展示 TSFM/Transformer/token adapter，HGB 仅作为历史 baseline；默认 `demo/index.html` 后续已切到 P58 多分辨率 gate demo |
| 3 | done | P53.14.3 更新答辩稿 | `P53_5分钟答辩稿_2026-06-05.md` 已加入 P53 多 seed、交易审计和失败边界 |
| 4 | done | P53.15.1 生成 P53 adapter 逐日期/逐标的方向表 | 已在 SSH 生成方向、事件、持仓和成本审计大文件；本地只同步小指标 |
| 4 | done | P53.15.2 top-k long-only / top-bottom 审计 | 已按 h1/h5/h20/h30 计算 Top20 long-only 和 top-bottom20 |
| 4 | done | P53.15.3 成本、换手率、回撤审计 | 已加入 10 bps 主口径、turnover、max drawdown、positive rate 和 frozen-tail |
| 4 | done_mixed | P53.15.4 与 P51/P47 deployment 口径对照 | P53 rank ensemble 作为最终研究主模型；h20/h30 可讲交易审计，h1 不部署，h5 只作辅助 |
