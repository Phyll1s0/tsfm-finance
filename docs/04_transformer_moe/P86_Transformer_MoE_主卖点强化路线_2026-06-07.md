# P86 Transformer-MoE 主卖点强化路线

更新时间：2026-06-07 20:40

目标：把 P85 的 coarse `industry_l1` Transformer-MoE 从“候选创新点”推进成论文主卖点。核心原则是先保住科学严谨性，再扩大训练规模。

## 1. 当前候选

当前最稳的分支不是 full metadata，也不是单独 horizon gate，而是：

```text
P60 PatchTST checkpoint
+ FinancialPatchTSTMoE
+ condition columns = industry_l1
+ gate temperature = 0.7
+ balance weight = 0.02
+ 6 experts
```

scale=300、seed7/42/2026 下：

| 分支 | seeds | macro mean | macro std | vs P83 mean | vs P84 mean | 结论 |
|---|---|---:|---:|---:|---:|---|
| `industry_l1 temp=0.7` | 7/42/2026 | 0.129387 | 0.006301 | +0.004458 | +0.003209 | 当前主候选 |
| `full temp=0.7` | 7/42/2026 | 0.126118 | 0.007342 | +0.001188 | -0.000061 | 不主推 |
| `hgate only` | 7/42/2026 | 0.123017 | 0.006143 | -0.001912 | -0.003162 | 三 seed 负结果 |
| `condition dropout only` | 7/42/2026 | 0.127371 | 0.002980 | +0.002441 | +0.001192 | 方差较低但均值低于普通 l1，不主推 |
| `condition dropout + hgate` | 7/42/2026 | 0.128044 | 0.005891 | +0.003115 | +0.001866 | 相对 P83/P84 为正，但低于普通 l1，不主推 |

## 2. Go / No-Go

P85.8 已完成，P86 主线按以下规则落定：

| 条件 | P86 决策 |
|---|---|
| `condition_dropout+hgate` 三 seed mean 同时超过 P83/P84 和普通 l1 | P86 主线升级为 dropout+horizon-aware industry MoE |
| `condition_dropout+hgate` 只有 seed7 微正或 two-seed 低于普通 l1 | P86 主线保持普通 coarse `industry_l1` MoE，组合门控写成 mixed 消融 |
| 当前实际结果：`condition_dropout+hgate` 三 seed mean=0.128044，低于普通 l1=0.129387 | 选择普通 coarse `industry_l1` MoE 作为 P86 full-scale 默认分支 |
| 普通 `industry_l1` 在 1000/3000 仍正向 | 把 coarse industry-aware Transformer-MoE 写成主创新 |
| 普通 `industry_l1` 扩大后失败 | 回退到 P60 PatchTST 主线，P85/P86 写成有限算力下的 MoE 尝试和负结果 |

## 3. P86 训练步骤

1. P86.1 selected full-scale run  
   已新增并同步 `scripts/launch_p86_transformer_moe_full_detached.sh` 与 `scripts/status_p86_transformer_moe_full.sh`，本地和远端语法检查通过。P85.8 完成后已启动远端 full-scale，PID=497875；用 P85 最稳分支跑普通 coarse `industry_l1` MoE，`SCALES=1000 3000`、`SEEDS=7 42 2026`、`EPOCHS=3`，仍从 P60 same-seed checkpoint 初始化。2026-06-07 20:37 心跳复核显示 PID 497875 已不在运行，`scale=1000 seed7/42/2026` 三个 summary/rankic/report 已全部落盘并同步；`scale=3000` 因缺少 `p51_all_a_3000_features_h5_h20_h30.csv` 被跳过。P86.1 结论为 `done_mixed_negative`：1000 池相对 P30 Ridge reference 为正，但普通 coarse gate 没有通过同 scale/seed 神经 baseline 的主卖点验收。

2. P86.2 same-benchmark comparison  
   已新增并同步 `scripts/build_p86_transformer_moe_comparison_report.py`。它会与 P60 PatchTST、P83 no-condition MoE、P84 full-condition MoE 在同 scale、同 seed、同 date split 下比较 h5/h20/h30 date-mean RankIC；如果同 scale/seed baseline 缺失，报告会标记为 missing baseline，而不是偷换成跨 scale 结论。

2b. P86.2b same-scale baseline backfill  
   已新增并同步 `scripts/launch_p86_same_scale_baseline_backfill_detached.sh` 与 `scripts/status_p86_same_scale_baseline_backfill.sh`。P86 完成后，如果 1000/3000 结果值得进入论文主表，就补 P83 no-condition、P84 full-condition、P60 single-head PatchTST 的 `SCALES=1000 3000`、`SEEDS=7 42 2026` 对照。当前不启动：唯一已有的 1000/seed7 严格神经对照中，P86 低于 P83/P84；seed42/2026 虽缺 P83/P84 同 seed baseline，但 P86 macro 只达到 0.098647/0.114801，不足以优先消耗 GPU 做 ordinary coarse gate 的 backfill。算力应转向 P87/P88/P89 route-prior 系列。

3. P86.3 industry-level audit  
   对每个 `industry_l1` 统计样本数、行业内 pooled Spearman、dominant expert、gate spread、top2 gap，避免只用 overall RankIC 讲故事。

4. P86.4 economic sanity audit  
   对 P86 候选跑 top-k long-only / long-short、换手、回撤和行业暴露检查。若投资仿真弱，论文只主推预测 benchmark，不主推实盘。

5. P86.5 demo / paper integration  
   生成一张主表、一张行业-专家 heatmap、一张 gate entropy/spread 图，把 claim 限定为 soft industry-aware routing。

## 3b. P86 full-scale 三 seed 结果

| scale | seed | h5 | h20 | h30 | macro | vs P83 same scale/seed | vs P84 same scale/seed | vs P30 Ridge scale ref | 结论 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1000 | 7 | 0.100368 | 0.123154 | 0.117313 | 0.113612 | -0.001946 | -0.009222 | +0.017081 | 负向复核 |
| 1000 | 42 | 0.091506 | 0.103868 | 0.100566 | 0.098647 | baseline missing | baseline missing | +0.002116 | 弱正于 Ridge，缺神经同 seed 对照 |
| 1000 | 2026 | 0.110339 | 0.121820 | 0.112245 | 0.114801 | baseline missing | baseline missing | +0.018271 | 正于 Ridge，仍缺神经同 seed 对照 |

三 seed 聚合：

| scale | seed_count | h5_mean | h20_mean | h30_mean | macro_mean | macro_std | vs P30 Ridge scale ref mean |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 3 | 0.100738 | 0.116281 | 0.110041 | 0.109020 | 0.009003 | +0.012490 |

严格判断：P85 的 scale=300 正向结论不能直接外推到 1000 池。P86 普通 coarse `industry_l1` gate 在 1000 池仍高于 P30 Ridge scale reference，但唯一严格同 scale/seed 神经对照 seed7 低于 P83 no-condition MoE 和 P84 full-condition MoE；seed42/2026 又缺同 seed 神经 baseline，不能补成胜利叙事。因此 P86 不能作为最终主卖点，只能作为“普通 coarse gate 扩规模后不够稳”的 mixed/negative 证据。下一步主线应转向 P87/P88/P89：用 weakly supervised / balanced route-prior 让专家分工更可解释，同时必须验证 RankIC 不被 gate collapse 损害。

补充监控状态：2026-06-07 20:37 远端手工检查显示 P86 匹配进程已不存在；`nvidia-smi` 在当前 SSH 登录 PATH 下不可用，因此本次没有读取 GPU 温度/利用率。P86 小指标、report 和 logs 已同步；`*_directions.csv` 约 900MB/seed，按小文件同步规则未拉回本机。

## 4. 推荐远端命令模板

普通 coarse `industry_l1` full-scale：

```bash
PYTHON=.venv-p84-cu126/bin/python DEVICE=auto \
SCALES="1000 3000" SEEDS="7 42 2026" \
CONDITION_COLUMNS="industry_l1" VARIANT_TAG="l1" \
TEMPERATURE=0.7 BALANCE_WEIGHT=0.02 \
CONDITION_DROPOUT=0 HORIZON_SPECIFIC_GATE=0 \
EPOCHS=3 BATCH_SIZE=96 \
bash scripts/launch_p86_transformer_moe_full_detached.sh
```

P85.8 已证明组合门控没有超过普通 l1，因此下面命令只作为历史备选，不进入默认 P86：

```bash
PYTHON=.venv-p84-cu126/bin/python DEVICE=auto \
SCALES="1000 3000" SEEDS="7 42 2026" \
CONDITION_COLUMNS="industry_l1" VARIANT_TAG="l1_cdrop0p05_hgate1" \
TEMPERATURE=0.7 BALANCE_WEIGHT=0.02 \
CONDITION_DROPOUT=0.05 HORIZON_SPECIFIC_GATE=1 \
EPOCHS=3 BATCH_SIZE=96 \
bash scripts/launch_p86_transformer_moe_full_detached.sh
```

当前比较报告产物：

```text
scripts/build_p86_transformer_moe_comparison_report.py
scripts/launch_p86_same_scale_baseline_backfill_detached.sh
scripts/status_p86_same_scale_baseline_backfill.sh
results/metrics/p86_transformer_moe_full_comparison_report.md
results/metrics/p86_transformer_moe_full_comparison_summary.csv
results/metrics/p86_transformer_moe_full_stability.csv
```

## 5. 论文表述底线

可以写：

```text
We propose a lightweight industry-aware Transformer-MoE adapter initialized from a financial PatchTST checkpoint. Coarse industry-level routing improves over same-capacity no-condition MoE in a scale=300 multi-seed ablation. However, its scale=1000 full-scale audit is mixed: the three-seed mean remains above the Ridge scale reference but does not beat the available same-scale neural MoE baselines. This motivates route-prior and balanced-prior audits rather than claiming ordinary coarse gating as the final model.
```

不应写：

```text
每个行业都训练了独立 Transformer。
每个专家都已经对应固定行业。
MoE 已经超过完整 Kronos SOTA。
复杂 gate/dropout 模块一定有效。
```
