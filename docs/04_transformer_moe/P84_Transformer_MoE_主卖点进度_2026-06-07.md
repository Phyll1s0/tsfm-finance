# P84 Transformer-MoE 主卖点进度

更新时间：2026-06-07

## 1. 当前结论

P84 已经完成工程链路、本地合成数据 smoke、真实关注池 Kline-v2 smoke、真实 all-A official CUDA benchmark，以及 P83 no-condition same-capacity 对照。当前 P84 industry-aware MoE 和 P83 no-condition MoE 都已在 all-A 300/1000、seed7、2 epochs、6 experts 的同协议下完成。

因此现在可以说：

```text
我们已经把 MoE 迁移到 Transformer / TSFM 主线上，并完成行业/主题条件 gate、P60 初始化入口、preflight、gate 审计、synthetic pipeline smoke、真实关注池 pipeline smoke，以及 all-A 300/1000 official CUDA smoke 与同容量 P83 对照。
```

现在不能说：

```text
P84 Transformer-MoE 已经超过 Kronos/完整金融 SOTA。
P84 gate 已经形成清晰行业专家分工。
```

## 2. 模型原理

P84 的核心结构是：

```text
K-line feature sequence x
-> shared PatchTST encoder
-> hidden representation h
-> condition embeddings: industry_l1, industry_l2, board_group, volatility_regime, liquidity_regime
-> soft MoE gate
-> multiple expert heads
-> multi-horizon return / direction / volatility outputs
```

可以写成：

```text
h = PatchTST(x)
c = concat(Emb(industry_l1), Emb(industry_l2), Emb(board_group), Emb(volatility_regime), Emb(liquidity_regime))
g = softmax(MLP([h, c]) / tau)
y_hat_horizon = sum_e g_e * Expert_e(h)
```

训练损失现在是：

```text
L = Huber(return)
  + lambda_dir * BCE(direction)
  + lambda_rank * pairwise_rank_loss(return_rank)
  + lambda_balance * gate_balance_penalty
```

这个设计和 P44 HGB-MoE 的差别是：P44 是 tabular/HGB 后处理专家，P84 是 Transformer 表征本体上的条件专家，才更适合作为 TSFM 论文主创新候选。

## 3. 已完成证据

| 模块 | 状态 | 证据 |
|---|---|---|
| 行业标签 | done | `configs/a_share_industry_labels.csv`，baostock 覆盖 5207/5207 |
| 行业/主题条件标签 | done | `configs/p84_condition_labels.csv`，A股行业 + ETF/跨市场主题，共 5275 行 |
| 训练脚本合并行业标签 | done | `train_p51_financial_patch_transformer.py --industry-labels` |
| P60 checkpoint 初始化入口 | done | `scripts/launch_p84_industry_transformer_moe_detached.sh` |
| 远端训练手册 | done | `P84_Remote_Runbook_2026-06-07.md` |
| 小结果同步 | done | `scripts/sync_p84_results_from_ssh.sh` |
| preflight | done | `results/metrics/p84_preflight_report.md` |
| 本地 synthetic smoke | done | `results/metrics/p84_local_synthetic_patchtst_moe_smoke_report.md` |
| 本地 P60-init synthetic smoke | done | `results/metrics/p84_local_synthetic_p60init_patchtst_moe_smoke_report.md` |
| 本地真实数据 smoke | done | `results/metrics/p84_local_realdata_personal_watchlist_p60init_theme_smoke_report.md` |
| P60-init 覆盖率审计 | done | `results/metrics/p84_p60_init_coverage_report.md` |
| gate/condition 审计 | smoke done | `results/metrics/p82_gate_condition_audit_report.md` |
| 老师展示 demo | done | `demo/p84_transformer_moe_teacher_demo.html` |
| goal 完成度审计 | done | `results/metrics/p84_goal_completion_audit_report.md` |
| P83/P84 本地条件消融 | done | `results/metrics/p84_local_condition_ablation_report.md` |
| 主卖点严格判定脚本 | done | `scripts/build_p84_main_selling_point_decision.py` / `results/metrics/p84_main_selling_point_decision_report.md`，P83/P84/gate 指标补齐后输出 300=`STRONG_MAIN_SELLING_POINT`、1000=`USEFUL_ENHANCEMENT_BRANCH`；人工结论保持谨慎 |
| P81/P82/P83/P84 环境统一 | done | 四个远端启动脚本已统一 `.venv-p84`、依赖自检安装和 `DEVICE=auto` |
| official MoE benchmark suite | done | `scripts/launch_p84_official_moe_benchmark_suite_detached.sh` / `scripts/status_p84_official_moe_benchmark_suite.sh`，负责 preflight -> P84/P83/P81/P82 -> gate/decision/report |
| P83/P84 same-capacity 对照 | done | P83 no-condition 默认改为 6 experts、`moe-balance-weight=0.02`，与 P84 默认一致 |
| 远端 all-A 数据恢复 | done | raw baostock 已补到 5207/5207，失败 0；OHLCV 和 300/1000-sample P51 features 已重建 |
| 旧单 P84 恢复后 watcher | replaced | 已停止，避免恢复后和 official suite 重复启动 P84 |
| official suite-after-recovery watcher | paused_for_retry | 因末段 baostock session 失效导致 141 个股票缺失，已暂停 watcher；已改为补缺后手动启动 official suite |
| all-A P84/P83 smoke | done_positive | P84/P83 official CUDA suite 已完成；P84 相对 P83 的 macro delta：300=+0.002813、1000=+0.007275 |

## 3.1 Partial Official CUDA 结果

当前已经完成的是 P84 industry-aware P60-init Transformer-MoE 的 all-A 300 与 all-A 1000 窗口：

| split | h5 RankIC | h20 RankIC | h30 RankIC | date_count |
|---|---:|---:|---:|---:|
| 300 val | 0.087848 | 0.112347 | 0.124220 | 484 |
| 300 test | 0.110969 | 0.148037 | 0.139842 | 555 |
| 1000 val | 0.092011 | 0.121171 | 0.122757 | 484 |
| 1000 test | 0.115541 | 0.132595 | 0.120364 | 555 |

训练条件：

```text
model = P60 checkpoint initialized PatchTST-MoE
conditions = industry_l1, industry_l2, board_group, volatility_regime, liquidity_regime
experts = 6
scale = all-A 300 / 1000
seed = 7
epochs = 2
device = CUDA + AMP
```

这说明 P84 在真实 all-A 横截面排序上有正信号。300 窗口 h20/h30 最强，1000 窗口 h5 更强；这不是单调规模效应，说明后续还需要做容量、epoch、正则和 gate 设计调参。

但必须同时记录风险：

```text
300 test mean gate entropy = 1.770592
1000 test mean gate entropy = 1.753575
log(6) = 1.791759
```

6 个 expert 的平均权重约为：

```text
[0.1577, 0.1770, 0.1564, 0.1758, 0.1549, 0.1782]
```

official gate audit 进一步显示：

```text
normalized gate entropy = 0.983438
max condition spread = 0.181972
```

最强 separation 来自 `industry_l2`：1000 窗口中，gate_expert_4 在 `B06_煤炭开采和洗选业` 与 `M74_专业技术服务业` 之间的均值从 0.086992 到 0.268964。

这表示 gate 没有塌缩到单一 expert，同时存在行业条件差异；但它仍是高熵软混合，不是硬行业专家。因此正式论文里应该写成“soft industry-aware specialization”，而不是“每个行业对应一个固定专家”。

当前主卖点判定器已加严：P83 对照缺失时会强制 `PENDING_P83_COMPARISON`，避免提前宣布主卖点。现在 P83/P84 对照已经补齐，脚本给出 300 窗口 `STRONG_MAIN_SELLING_POINT`、1000 窗口 `USEFUL_ENHANCEMENT_BRANCH`；人工解读仍应保守，因为 300 的 delta 很小、目前只有 single seed smoke。

## 3.2 P83 Same-Capacity No-Condition 对照

P83 是公平对照：

```text
同一个 P60 checkpoint 初始化
同样 PatchTST-MoE backbone
同样 6 experts
同样 epochs / batch / loss / seed
唯一主要差别：P83 gate 不输入 industry/board/regime condition
```

P83/P84 same-capacity official 对照结果如下：

| scale | model | h5 | h20 | h30 | macro |
|---:|---|---:|---:|---:|---:|
| 300 | P83 no-condition | 0.114402 | 0.144102 | 0.131906 | 0.130136 |
| 300 | P84 industry-aware | 0.110969 | 0.148037 | 0.139842 | 0.132949 |
| 300 | P84 - P83 | -0.003433 | +0.003935 | +0.007936 | +0.002813 |
| 1000 | P83 no-condition | 0.111816 | 0.123365 | 0.111494 | 0.115558 |
| 1000 | P84 industry-aware | 0.115541 | 0.132595 | 0.120364 | 0.122833 |
| 1000 | P84 - P83 | +0.003725 | +0.009231 | +0.008870 | +0.007275 |

解释：

```text
300 窗口上，行业/板块/regime condition gate 是微弱正向；
它主要改善 h20/h30，但 h5 反而略输。
1000 窗口上，P84 在 h5/h20/h30 全部超过 P83，macro delta=+0.007275，说明行业条件在更大样本下更有希望成为稳定增益。
```

所以当前可以说：

```text
P84 shows a positive industry-aware gate effect over a same-capacity
no-condition Transformer-MoE in official all-A 300/1000 smoke, with the
stronger evidence appearing at scale=1000.
```

下一步不是继续等待 P83，而是进入 P85：做 condition ablation、gate temperature/balance sweep、condition dropout 和 horizon-specific gate，在 full scale / multi-seed 中复核这个 delta 是否稳定。

## 4. P60 Checkpoint 初始化审计

P84 的 P60 初始化不是口头假设，已经用 `scripts/audit_p84_p60_init_coverage.py` 做了 key-level 审计。

| 项目 | 数值 |
|---|---:|
| P60 checkpoint keys | 28 |
| P84 model keys | 67 |
| 实际匹配加载 keys | 22 |
| 实际加载参数量 | 68300 |
| 占 P60 参数比例 | 0.991508 |
| 占 P84 参数比例 | 0.889508 |

解释：

```text
P60 的 input_norm / patch_projection / position_embedding /
channel_embedding / encoder / output_norm / shared_head 全部可以加载。
P60 的 return_head / direction_head / volatility_head 不加载。
P84 新增 condition_embeddings / gate / return_experts /
direction_experts / volatility_experts，必须在 P84 训练中学习。
```

所以论文里应该写：

```text
P84 initializes its shared PatchTST representation from P60, while learning new
industry/theme-conditioned MoE gates and expert heads.
```

不应该写：

```text
P84 完整继承了 P60 的全部预测头。
```

## 5. 行业/主题标签补强

原始 `a_share_industry_labels.csv` 只覆盖 A 股股票，适合 all-A 主实验，但个人关注池包含大量 ETF，直接用它会让关注池里的 `industry_l1` 覆盖率只有约 0.45。

因此新增：

```text
scripts/build_p84_condition_labels.py
configs/p84_condition_labels.csv
```

生成规则：

```text
A股股票 -> 使用 baostock 证监会行业分类
ETF/跨市场关注池 -> 使用 stock_universes.csv 的 region/theme/baskets 主题标签
```

结果：

```text
rows = 5275
baostock_query_stock_industry = 5207
stock_universes_theme = 68
```

主题标签版真实关注池 smoke 中，行业/主题覆盖率达到 1.000。

## 6. 本地 smoke 结果

这个结果只用于证明链路，不用于论文主表。

| run | horizon | synthetic RankIC | sample_count | mean_gate_entropy |
|---|---:|---:|---:|---:|
| no-init smoke | h5 | 0.243754 | 3405 | 1.372568 |
| no-init smoke | h20 | 0.165985 | 3405 | 1.372568 |
| no-init smoke | h30 | 0.170579 | 3405 | 1.372568 |
| P60-init smoke | h5 | 0.324103 | 3405 | 1.775609 |
| P60-init smoke | h20 | 0.215780 | 3405 | 1.775609 |
| P60-init smoke | h30 | 0.119792 | 3405 | 1.775609 |

真实关注池 Kline-v2 smoke：

| run | h5 | h20 | h30 | 备注 |
|---|---:|---:|---:|---|
| P60-init real-data smoke | 0.058901 | 0.101781 | 0.109853 | 只用 A股行业标签，ETF 多为 unknown |
| P60-init theme-label real-data smoke | 0.089267 | 0.099995 | 0.079146 | A股行业 + ETF/主题标签，覆盖率 1.000 |

这两个真实数据 smoke 仍然不是 all-A benchmark，只能说明 P84 在真实 K线数据上能完成 P60 初始化、训练、预测和 gate 审计。

no-init smoke 使用 4 个专家，最大熵约为：

```text
log(4) = 1.386294
```

synthetic smoke 的平均 gate entropy 约为 1.372568，说明 smoke 中 gate 没有塌缩到单一专家。

P60-init smoke 使用 6 个专家，最大熵约为：

```text
log(6) = 1.791759
```

P60-init smoke 的平均 gate entropy 约为 1.775609，也没有塌缩到单一专家。

gate 审计已经能输出条件分工。例如 synthetic smoke 中：

```text
volatility_regime 对 gate_expert_1 的 spread 约为 0.111791
industry_l1 对 gate_expert_3 的 spread 约为 0.034416
```

这证明审计工具能看到行业/波动 regime 下的专家权重差异。但由于数据是生成的，所以它不能证明真实市场有效。

真实关注池 theme-label smoke 中，gate 审计也能看到二级行业/主题上的专家差异。例如：

```text
industry_l2 对 gate_expert_0 的 spread 约为 0.123910
industry_l2 对 gate_expert_5 的 spread 约为 0.090454
industry_l2 对 gate_expert_3 的 spread 约为 0.086850
```

这仍然只是 pipeline/debug 证据，但它说明 `industry_l2` 已经进入 gate 并产生可审计分工。

## 7. P83/P84 本地条件消融

新增：

```text
scripts/run_p84_local_condition_ablation.sh
scripts/build_p84_local_condition_ablation_report.py
results/metrics/p84_local_condition_ablation.csv
results/metrics/p84_local_condition_ablation_report.md
```

实验口径：

```text
同一份真实关注池 Kline-v2 smoke 数据
同一个 P60 checkpoint 初始化
同样 6 experts / d_model=16 / layer=1 / epoch=1
只比较 gate 是否使用 industry/theme/board/regime 条件
```

结果：

| split | horizon | P83 no-condition | P84 conditioned | delta |
|---|---:|---:|---:|---:|
| test | h5 | 0.050361 | 0.089267 | +0.038906 |
| test | h20 | 0.091872 | 0.099995 | +0.008124 |
| test | h30 | 0.090117 | 0.079146 | -0.010971 |
| test macro | h5/h20/h30 | - | - | +0.012020 |

解释：

```text
这个 local debug ablation 支持继续做 industry/theme-conditioned MoE，
因为 h5/h20 有正增益、宏平均为正；但 h30 下降说明条件 gate
不是无脑增强，必须继续用 official all-A 和多 seed 验证。
```

不能写成：

```text
P84 已经在 all-A 上超过 P83。
```

只能写成：

```text
在本地真实关注池 smoke 中，conditioned MoE 相对 no-condition MoE
呈现 mixed-positive debug signal。
```

## 8. 展示 demo

已新增：

```text
scripts/build_p84_teacher_demo.py
demo/p84_transformer_moe_teacher_demo.html
```

这个页面专门用于向老师解释 P84 的研究主线：

```text
P60 PatchTST backbone
-> industry/theme/board/regime conditioned gate
-> Transformer-MoE expert heads
-> RankIC + gate specialization audit
```

页面明确标注 P84 official all-A 仍 pending，避免把 local smoke 当成正式 benchmark。

## 9. 严格完成度审计

已新增：

```text
scripts/build_p84_goal_completion_audit.py
results/metrics/p84_goal_completion_audit.csv
results/metrics/p84_goal_completion_audit_report.md
```

当前严格结论：

```text
Verdict: NOT COMPLETE
Done requirements: 5
Pipeline-only / remote-only requirements: 4
Missing or official-pending requirements: 3
```

审计表明已经能声称：

```text
P84 has an industry/theme-conditioned Transformer-MoE training chain,
P60 shared-backbone initialization, local synthetic/real-data smoke,
and local gate specialization audit.
```

还不能声称：

```text
P84 beats P60, P83, Kronos-style baselines, or any official all-A benchmark.
```

本机 `p84_preflight_report.md` 目前 FAIL 的原因是缺少正式 all-A feature 文件：

```text
p51_all_a_300_features_h5_h20_h30.csv
p51_all_a_1000_features_h5_h20_h30.csv
```

但行业标签、condition labels 和 P60 checkpoint 检查均已通过。这意味着本机不能替代远端跑 official all-A；恢复远端后需要在远端重新跑 preflight。

远端访问已经恢复，但远端 official all-A 数据文件缺失，因此新增并启动数据恢复流程：

```text
scripts/build_p51_all_a_features.py
scripts/launch_p84_all_a_data_recovery_detached.sh
scripts/status_p84_all_a_data_recovery.sh
```

恢复完成后应得到：

```text
data/processed/baostock_all_a_daily_ohlcv.csv
data/processed/p51_all_a_300_features_h5_h20_h30.csv
data/processed/p51_all_a_1000_features_h5_h20_h30.csv
results/metrics/p51_all_a_feature_recovery_summary.csv
results/metrics/p84_preflight_report.md
```

同时已启动 watcher：

```text
scripts/launch_p84_smoke_after_recovery_detached.sh
scripts/status_p84_smoke_after_recovery.sh
```

watcher 会等待数据恢复进程结束；如果 `p84_preflight_report.md` 为 PASS，就自动启动：

```text
SCALES="300 1000" SEEDS="7" EPOCHS=2 bash scripts/launch_p84_industry_transformer_moe_detached.sh
```

## 10. 成为主卖点的真实验收标准

P84 想成为主卖点，需要在远端 all-A benchmark 上满足：

| 档位 | 标准 | 论文写法 |
|---|---|---|
| strong | P84 超过 same-scale P60/P83，且 gate 在 industry/regime 上有清晰分工 | 主创新：Industry-aware Transformer-MoE |
| positive | P84 RankIC 为正但低于 P60 ensemble，gate 分工清楚 | 重要增强分支 |
| mixed | P84 有正 RankIC 但 gate 接近塌缩 | 写成条件 MoE 的边界和未来工作 |
| negative | P84 低于 P60/P83 且 gate 无分工 | 不作为主卖点 |

正式比较必须看：

```text
P84 vs P60 same-scale
P84 vs P83 no-industry MoE
P84 gate entropy
P84 industry_l1 / industry_l2 gate separation
P84 frozen-tail RankIC
```

## 11. P85 调参进展

P85 的目的不是再盲目扩大模型，而是回答：

```text
哪些条件真的让 Transformer-MoE 变强？
gate 应该保持高熵软混合，还是稍微更尖锐？
全条件 industry_l1 + industry_l2 + board + regime 是否反而带来噪声？
```

当前 P85 已在远端 CUDA 上启动 scale=300、seed7 sweep。已完成的 early results：

| variant | temperature | h5 | h20 | h30 | macro | delta vs P83-300 | delta vs P84-300 | gate entropy | expert spread |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| industry_l1 only | 1.0 | 0.109686 | 0.147648 | 0.142394 | 0.133243 | +0.003106 | +0.000294 | 1.779852 | 0.025158 |
| industry_l1 only | 0.7 | 0.108835 | 0.147352 | 0.143561 | 0.133250 | +0.003113 | +0.000300 | 1.770009 | 0.034097 |
| industry_l1 + industry_l2 | 1.0 | 0.108015 | 0.146814 | 0.141280 | 0.132036 | +0.001900 | -0.000913 | 1.777714 | 0.016556 |
| industry_l1 + industry_l2 | 0.7 | 0.108117 | 0.146768 | 0.140554 | 0.131813 | +0.001676 | -0.001136 | 1.770852 | 0.020157 |
| industry_l1 + industry_l2 + board | 1.0 | 0.105990 | 0.139136 | 0.133008 | 0.126044 | -0.004092 | -0.006905 | 1.776840 | 0.020283 |
| industry_l1 + industry_l2 + board | 0.7 | 0.105281 | 0.138879 | 0.133497 | 0.125886 | -0.004251 | -0.007064 | 1.770540 | 0.022839 |
| full condition | 1.0 | 0.110969 | 0.148037 | 0.139842 | 0.132949 | +0.002813 | +0.000000 | 1.770592 | 0.023271 |
| full condition | 0.7 | 0.111079 | 0.148515 | 0.140443 | 0.133345 | +0.003209 | +0.000396 | 1.762937 | 0.024709 |

解释：

```text
1. full condition + temp=0.7 当前单 seed 最强，但只比 P84 baseline 高 +0.000396，不能过度解释。
2. industry_l1 only 也略高于 P84 full-condition 300，说明“条件越多越好”并不成立。
3. temp=0.7 会让 gate 稍微更尖锐，但 normalized entropy 仍接近 0.98，本质仍是 soft MoE。
4. industry_l1 + industry_l2 低于 l1-only 和 P84 full-condition，说明过细行业层级可能带来稀疏噪声。
5. 再加入 board_group 后明显低于 P83，说明板块/市场条件不能无脑塞进 gate。
6. 当前增益很小，不能直接定稿；它更像是 P85 后续消融和多 seed 复核的方向信号。
```

## 12. 下一步

P85 seed7 sweep 已跑完，下一步改为多 seed 复核：

```text
candidate A: full condition, temperature=0.7
candidate B: industry_l1 only, temperature=0.7
seeds: 7, 42, 2026
scale: 300 first, then decide whether to expand to 1000/3000
```

完成后按以下规则推进：

| 条件 | 下一步 |
|---|---|
| P85 某分支同时超过 P83/P84，且 gate entropy 不塌缩 | 启动 multi-seed 300 full 复核 |
| l1 最强、full 较弱 | 论文主卖点写成 coarse industry-aware MoE，并解释过细条件会引入噪声 |
| full 最强 | 论文主卖点写成 industry + regime conditioned MoE |
| P85 只比 P83 强、低于 P84 | P84 保持主候选，P85 写成调参消融 |
| P85/P84 都不稳定 | MoE 降级为解释型增强分支，P60/P53 继续作为主模型 |

需要生成的最终材料：

```bash
python scripts/build_p82_gate_condition_audit_report.py
python scripts/build_p85_transformer_moe_tuning_report.py
python scripts/build_p84_main_selling_point_decision.py
python scripts/build_p84_industry_moe_report.py
python scripts/build_p84_teacher_demo.py
```
