# P84 Remote Runbook

更新时间：2026-06-07

目标：在远端训练机上启动 P84 industry-aware Transformer-MoE，并只把小结果同步回本地。

## 1. 当前状态

本地已经完成：

```text
configs/a_share_industry_labels.csv
scripts/build_p84_industry_labels.py
scripts/preflight_p84_industry_transformer_moe.py
scripts/launch_p84_industry_transformer_moe_detached.sh
scripts/status_p84_industry_transformer_moe.sh
scripts/sync_p84_results_from_ssh.sh
scripts/run_p84_local_synthetic_smoke.sh
scripts/audit_p84_p60_init_coverage.py
scripts/build_p84_condition_labels.py
scripts/build_p84_main_selling_point_decision.py
scripts/launch_p84_official_moe_benchmark_suite_detached.sh
scripts/status_p84_official_moe_benchmark_suite.sh
scripts/launch_p84_official_suite_after_recovery_detached.sh
scripts/status_p84_official_suite_after_recovery.sh
```

行业标签已用 baostock smoke 验证，覆盖 5207/5207。

本地 synthetic pipeline smoke 已通过，说明训练器、行业标签合并、PatchTST-MoE gate 输出和 gate 审计链路可运行。

P60-init 覆盖率审计已通过，确认 P60 shared PatchTST backbone 的 22 个 keys / 68300 参数会实际加载到 P84；MoE gate 和 experts 是新增训练参数。

P84 condition labels 已补强：`configs/p84_condition_labels.csv` 合并 A股行业标签和 ETF/跨市场主题标签。all-A 主训练仍以 A股行业为主；关注池/demo 则能避免 ETF 大量落到 `unknown_industry`。

真实 all-A P84 指标尚未产出。远端 all-A 数据恢复已从 5066/5207 补齐到 5207/5207，失败 0；OHLCV 和 300/1000-sample P51 features 已重建。P84 preflight 已 PASS，P60 checkpoint seed7、industry labels 和 condition labels 均可用。旧单 P84 恢复后 watcher 已停止；新的 official suite-after-recovery watcher 曾暂停以避免覆盖率未补齐时启动，目前已手动启动 official P84+P83 smoke。

P81/P82/P83/P84 启动脚本已统一为 `.venv-p84`、自动补装 `pandas/numpy/torch`、`DEVICE=auto`，避免旧 venv 或无 `nvidia-smi` 时直接失败。

P83 no-condition official 对照已修正为 same-capacity：默认 6 experts、`moe-balance-weight=0.02`，与 P84 默认一致。这样 P84/P83 对照主要检验行业/市场状态条件 gate 是否有效。

## 2. 远端预检查

登录远端后，在项目根目录执行：

```bash
uv run --with pandas --with torch python scripts/audit_p84_p60_init_coverage.py
python scripts/build_p84_industry_labels.py --source baostock --output configs/a_share_industry_labels.csv
python scripts/build_p84_condition_labels.py
python scripts/preflight_p84_industry_transformer_moe.py --scales 300 1000 --seeds 7
```

preflight 必须至少满足：

```text
features_scale_300 PASS
features_scale_1000 PASS
p60_checkpoint_seed_7 PASS
industry_labels_coverage PASS
```

如果 feature 文件 FAIL，说明远端缺少 P51/P60 all-A 特征文件，需要先恢复数据准备链路；不要直接启动训练。

## 3. Smoke 训练

```bash
SCALES="300 1000" SEEDS="7" EPOCHS=2 bash scripts/launch_p84_industry_transformer_moe_detached.sh
bash scripts/status_p84_industry_transformer_moe.sh
```

更推荐的 official suite 入口：

```bash
MODE=smoke RUN_P84=1 RUN_P83=1 RUN_P81=0 RUN_P82=0 bash scripts/launch_p84_official_moe_benchmark_suite_detached.sh
bash scripts/status_p84_official_moe_benchmark_suite.sh
```

suite 会先跑 P84 preflight；只有 `Overall: PASS` 时才会继续启动 P84/P83，并在结束后重建 `p81_transformer_moe_scale_comparison_report.md`、`p82_gate_condition_audit_report.md`、`p84_main_selling_point_decision_report.md`、`p84_industry_transformer_moe_report.md` 和 goal audit/demo。

当前远端已经启动的恢复后自动入口：

```bash
MODE=smoke RUN_P84=1 RUN_P83=1 RUN_P81=0 RUN_P82=0 bash scripts/launch_p84_official_suite_after_recovery_detached.sh
bash scripts/status_p84_official_suite_after_recovery.sh
```

smoke 只用于验证：

```text
训练是否能跑完
RankIC 是否为正
gate 是否输出 expert 权重
industry_l1/industry_l2 是否能进入审计表
```

smoke 不能直接写成论文主结果。

## 4. Smoke 后报告

```bash
python scripts/build_p81_transformer_moe_comparison_report.py
python scripts/build_p82_gate_condition_audit_report.py
python scripts/build_p84_main_selling_point_decision.py
python scripts/build_p84_industry_moe_report.py
```

判断口径：

```text
P84 > P83/P60 same-scale + gate separation 清晰：主卖点候选
P84 为正但低于 P60 + gate separation 清晰：增强分支
P84 为正但 gate 塌缩：负结果/未来工作
P84 低于 P83/P60 且 gate 无分工：不作为主卖点
```

## 5. Full 训练

只有 smoke 正常后再跑：

```bash
SCALES="300 1000 3000" SEEDS="7 42 2026" EPOCHS=4 bash scripts/launch_p84_industry_transformer_moe_detached.sh
```

如果 smoke 判定为 positive，再用 suite 跑 full：

```bash
MODE=full RUN_P84=1 RUN_P83=1 RUN_P81=1 RUN_P82=1 bash scripts/launch_p84_official_moe_benchmark_suite_detached.sh
```

full 结束后重新生成 P81/P82/P84 报告。

## 6. 小结果同步

在本机执行：

```bash
bash scripts/sync_p84_results_from_ssh.sh <ssh-host> <remote-project-root>
```

默认只同步：

```text
configs/a_share_industry_labels.csv
results/metrics/p84_*
results/metrics/p83_patchtst_moe_from_p60_*
results/metrics/p81_patchtst_moe_*
results/metrics/p82_multiscale_conditioned_moe_*
results/metrics/p82_gate_condition_audit_*
results/metrics/p81_transformer_moe_comparison_report.md
results/metrics/p82_gate_condition_audit_report.md
results/logs/p84_*
results/logs/p83_*
results/logs/p81_*
results/logs/p82_*
```

默认不同步大数据和大 checkpoint。需要权重时再执行：

```bash
SYNC_MODELS=1 bash scripts/sync_p84_results_from_ssh.sh <ssh-host> <remote-project-root>
```
