# P84 Industry-Aware Transformer-MoE Plan

更新时间：2026-06-07

## 1. 目标

把 MoE 从“早期 tabular/HGB 辅助实验”升级为最终 TSFM 论文里可讲的主创新候选：

```text
P60 PatchTST checkpoint
-> shared Transformer/K-line representation
-> industry / board / volatility / liquidity conditioned soft gate
-> multiple return expert heads
-> RankIC + gate specialization audit
```

## 2. 当前真实状态

| 分支 | 是否训练过 | 结论 |
|---|---|---|
| P44 soft-MoE HGB | 是 | 有正结果，但主要依赖 global expert，不是 TSFM 本体 |
| P81 PatchTST-MoE | 否 | 代码和启动脚本已完成，尚未训练 |
| P82 multi-scale conditioned MoE | 否 | 代码和审计脚本已完成，尚未训练 |
| P83 P60-init PatchTST-MoE | 否 | 启动脚本已完成，尚未训练 |
| P84 industry-aware Transformer-MoE | 待真实 all-A 训练 | 新增行业/主题标签、行业条件 gate、preflight、同步、报告和老师展示 demo；本地 synthetic 与真实关注池 pipeline smoke 已通过；远端访问曾恢复并已启动 all-A 数据恢复 + smoke-after-recovery watcher，但 2026-06-07 最新轮状态检查在 SSH 登录阶段超时，尚未读到 official all-A 新指标 |

## 3. 新增产物

```text
scripts/build_p84_industry_labels.py
scripts/build_p84_condition_labels.py
scripts/launch_p84_industry_transformer_moe_detached.sh
scripts/status_p84_industry_transformer_moe.sh
scripts/build_p84_industry_moe_report.py
scripts/preflight_p84_industry_transformer_moe.py
scripts/sync_p84_results_from_ssh.sh
scripts/build_p84_synthetic_ohlcv.py
scripts/run_p84_local_synthetic_smoke.sh
scripts/audit_p84_p60_init_coverage.py
scripts/build_p84_teacher_demo.py
scripts/build_p84_goal_completion_audit.py
scripts/run_p84_local_condition_ablation.sh
scripts/build_p84_local_condition_ablation_report.py
scripts/build_p84_main_selling_point_decision.py
scripts/build_p51_all_a_features.py
scripts/launch_p84_all_a_data_recovery_detached.sh
scripts/status_p84_all_a_data_recovery.sh
scripts/launch_p84_smoke_after_recovery_detached.sh
scripts/status_p84_smoke_after_recovery.sh
scripts/launch_p84_official_moe_benchmark_suite_detached.sh
scripts/status_p84_official_moe_benchmark_suite.sh
scripts/launch_p84_official_suite_after_recovery_detached.sh
scripts/status_p84_official_suite_after_recovery.sh
P84_Remote_Runbook_2026-06-07.md
P84_Transformer_MoE_主卖点进度_2026-06-07.md
demo/p84_transformer_moe_teacher_demo.html
results/metrics/p84_goal_completion_audit_report.md
results/metrics/p84_local_condition_ablation_report.md
```

## 4. 行业信息怎么来

优先使用 baostock 的 `query_stock_industry` 生成 A股行业标签：

```text
configs/a_share_industry_labels.csv
```

字段：

```text
symbol, name, industry_l1, industry_l2, industry_l3, industry_source, baostock_code
```

如果远端 baostock 行业接口不可用，则先用股票名称关键词做 fallback，保证训练链路不中断；但论文里只有 baostock 覆盖率足够时，才能把它写成“真实行业 MoE”。

本地 smoke 已验证 baostock 批量行业接口可用，`results/metrics/p84_industry_labels_baostock_smoke.csv` 生成 5207 行，覆盖率 1.000。fallback 只保留为工程兜底，不能作为最终论文里的行业标签证据。

同时新增 combined condition labels：

```text
configs/p84_condition_labels.csv
```

它把 5207 个 A股 baostock 行业标签和 68 个 `stock_universes.csv` 主题标签合并起来。正式 all-A 训练仍主要使用 A股行业；本地关注池/ETF demo 则可以用 ETF 主题标签避免 `unknown_industry` 占比过高。

## 5. 训练命令

preflight：

```bash
python scripts/build_p84_industry_labels.py --source baostock --output configs/a_share_industry_labels.csv
python scripts/build_p84_condition_labels.py
python scripts/preflight_p84_industry_transformer_moe.py --scales 300 1000 --seeds 7
```

本地 preflight 当前为 FAIL，但原因是本机缺少远端大特征文件：

```text
data/processed/p51_all_a_300_features_h5_h20_h30.csv
data/processed/p51_all_a_1000_features_h5_h20_h30.csv
```

P60 checkpoint 与 baostock 行业标签检查均已 PASS。因此这个 FAIL 不能解释为 P84 模型失败，只说明 full feature data 应继续放在远端训练机上检查。

本地 synthetic pipeline smoke：

```bash
REBUILD_FEATURES=1 EPOCHS=1 bash scripts/run_p84_local_synthetic_smoke.sh
```

这个 smoke 已通过，输出 `p84_local_synthetic_patchtst_moe_smoke_*`。它只证明训练器、行业标签合并、MoE gate 输出和 gate 审计能端到端运行；不能作为真实 all-A benchmark 分数。

P60 checkpoint 初始化覆盖率审计：

```bash
uv run --with pandas --with torch python scripts/audit_p84_p60_init_coverage.py
```

已确认 P60 的 shared PatchTST backbone 有 22 个 keys / 68300 参数实际加载到 P84，约占 P60 参数 99.15%、P84 参数 88.95%。P60 单头不加载，P84 的 condition embeddings、gate 和 experts 是新训练参数。

老师展示 demo：

```bash
python scripts/build_p84_teacher_demo.py
```

输出：

```text
demo/p84_transformer_moe_teacher_demo.html
```

该 demo 只展示 P84 的工程证据、P60 初始化审计、local smoke 和 gate preview；正式 all-A 分数仍显示为 pending。

严格 goal 完成度审计：

```bash
python scripts/build_p84_goal_completion_audit.py
```

输出：

```text
results/metrics/p84_goal_completion_audit_report.md
```

当前审计结论为 `NOT COMPLETE`：P84 的行业信息、P60 初始化、训练链路、local smoke、local gate audit 和展示材料已经成立；official all-A smoke/full、P83/P81/P82 同口径 MoE 对照和 official gate audit 仍然 pending。

本地 P83/P84 condition ablation：

```bash
bash scripts/run_p84_local_condition_ablation.sh
```

输出：

```text
results/metrics/p84_local_condition_ablation.csv
results/metrics/p84_local_condition_ablation_report.md
```

当前 local debug 结论：

```text
P84 conditioned - P83 no-condition test macro delta = +0.012020
h5 delta = +0.038906
h20 delta = +0.008124
h30 delta = -0.010971
```

这说明行业/主题条件 gate 在真实关注池 smoke 上有 mixed-positive 信号，值得继续跑 official all-A；但它仍然不能替代正式 all-A P83/P84 同 split 对照。

远端 all-A 数据恢复：

```bash
bash scripts/launch_p84_all_a_data_recovery_detached.sh
bash scripts/status_p84_all_a_data_recovery.sh
```

恢复目标：

```text
data/processed/baostock_all_a_daily_ohlcv.csv
data/processed/p51_all_a_300_features_h5_h20_h30.csv
data/processed/p51_all_a_1000_features_h5_h20_h30.csv
results/metrics/p51_all_a_feature_recovery_summary.csv
results/metrics/p84_preflight_report.md
```

恢复完成并 preflight PASS 后，再启动：

```bash
SCALES="300 1000" SEEDS="7" EPOCHS=2 bash scripts/launch_p84_industry_transformer_moe_detached.sh
```

如果希望恢复完成后自动启动 smoke，可运行：

```bash
bash scripts/launch_p84_smoke_after_recovery_detached.sh
bash scripts/status_p84_smoke_after_recovery.sh
```

当前监控备注：

```text
2026-06-07 最新检查：P84 goal 已 active；远端 all-A 数据恢复已从 5066/5207 补齐到 5207/5207，失败 0，并重建 OHLCV 与 300/1000-sample P51 features。
旧单 P84 smoke-after-recovery watcher 已停止；新的 official suite-after-recovery watcher 曾启动，但为避免 97.29% 覆盖率直接进入 official benchmark，已暂停 watcher。
P84 preflight 已 PASS，official suite smoke 已手动启动，当前正在跑 P84 industry-aware MoE + P83 no-condition MoE，并将在完成后重建 gate audit / main-selling-point decision / P84 report。
在读到 official all-A metrics 前，P84 仍保持 pending_official。
```

smoke：

```bash
SCALES="300 1000" SEEDS="7" EPOCHS=2 bash scripts/launch_p84_industry_transformer_moe_detached.sh
```

full：

```bash
SCALES="300 1000 3000" SEEDS="7 42 2026" EPOCHS=4 bash scripts/launch_p84_industry_transformer_moe_detached.sh
```

状态：

```bash
bash scripts/status_p84_industry_transformer_moe.sh
```

小结果同步：

```bash
bash scripts/sync_p84_results_from_ssh.sh <ssh-host> <remote-project-root>
```

默认只同步 `configs/a_share_industry_labels.csv`、`results/metrics/p84_*`、P81/P82/P84 报告和 `results/logs/p84_*`；不拉全量数据，不默认拉大 checkpoint。确实需要模型权重时再设置：

```bash
SYNC_MODELS=1 bash scripts/sync_p84_results_from_ssh.sh <ssh-host> <remote-project-root>
```

报告：

```bash
python scripts/build_p81_transformer_moe_comparison_report.py
python scripts/build_p82_gate_condition_audit_report.py
python scripts/build_p84_main_selling_point_decision.py
python scripts/build_p84_industry_moe_report.py
```

## 6. 成为主卖点的验收标准

| 档位 | 标准 | 论文定位 |
|---|---|---|
| strong | P84 超过 P60 same-scale 或接近 P60 ensemble，并且 gate 在 `industry_l1/industry_l2` 上有清晰分工 | 主创新 |
| positive | P84 RankIC 为正但低于 P60 ensemble，gate 分工清楚 | 重要增强分支 |
| mixed | P84 有正 RankIC 但 gate 塌缩到 global-like expert | 说明行业标签不足或 MoE 需要更大预训练 |
| negative | P84 低于 P83/P60 且 gate 无分工 | 降级为负结果/未来工作 |

## 7. 必须诚实的边界

不能把 P44 HGB-MoE 的结果说成 P84 的结果。

不能在 P84 训练前声称 Transformer-MoE 有效果。

不能只看总 RankIC；必须同时看：

```text
industry_l1 gate separation
industry_l2 gate separation
gate entropy
frozen-tail RankIC
same-scale P60/P83 comparison
```
