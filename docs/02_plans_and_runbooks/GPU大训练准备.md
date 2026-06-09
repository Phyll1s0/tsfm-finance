# GPU 大训练准备

更新时间：2026-06-02

## 1. 当前状态

目前 P11/P12/P13 主要是轻量 adapter 实验：

```text
Ridge / LogisticRegression / low-capacity router
CPU 训练即可完成
```

这些实验跑得快是合理的，因为它们不是从头训练 Transformer，也不是大规模微调 Kronos/Chronos/TimesFM。

接下来 P15 才是正式 GPU 深度训练分支：

```text
FinLiteTSMixer sequence model
输入：OHLCV/Kline v2 序列特征
输出：h5/h20/h30 cross-sectional return
训练：date batch + pairwise rank loss + multi-seed sweep
设备：SSH CUDA GPU
```

## 2. P15 训练目标

P15 不追求“训练一个大到像 Kronos 的 foundation model”，而是训练一个课程算力可承担的金融神经 adapter：

| horizon | 主要对照 | 目标 |
|---:|---|---|
| h5 | P12 probability / within ranker | 看 TSMixer 是否能学到短线 K线序列结构 |
| h20 | flat Kline regression / P13 MoE | 看深度序列模型能否超过当前最强轻量模型 |
| h30 | flat Kline regression | 检查中线泛化是否稳定 |

## 3. 新增脚本

| 文件 | 作用 |
|---|---|
| `scripts/check_p15_gpu_training_ready.py` | 检查 CUDA、`nvidia-smi`、数据、特征、序列样本量、模型 forward |
| `scripts/run_p15_gpu_tsmixer_ssh.sh` | SSH/GPU 训练入口，支持 `smoke` 和 `full` |
| `scripts/launch_p15_gpu_full_detached.sh` | 在 SSH 上后台启动 full，避免 SSH 断开导致训练中断 |
| `scripts/status_p15_gpu_full.sh` | 查看 full 训练 PID、GPU 状态、日志尾部和已完成 summary 数量 |
| `scripts/sync_p15_results_from_ssh.sh` | full 结束后把 metrics、models、logs 安全同步回本地 |
| `scripts/collect_p15_gpu_tsmixer_results.py` | 汇总 sweep 的 summary、RankIC、GPU 训练元信息 |
| `scripts/train_finlite_tsmixer.py` | 已升级：记录 device/cuda_name/amp/参数量，支持 `--amp` 和 `--num-workers` |

## 4. 推荐执行顺序

### 4.1 远端 smoke test

先只跑一个 horizon、一个 context、一个 seed、3 个 epoch：

```bash
bash scripts/run_p15_gpu_tsmixer_ssh.sh smoke
```

检查点：

```text
1. 日志里是否出现 device=cuda。
2. readiness report 里 torch.cuda.is_available 是否为 True。
3. 训练是否能保存 summary、directions、rankic_summary、checkpoint。
4. loss 和 val_rank_ic 是否不是 NaN。
```

### 4.2 正式 GPU sweep

smoke 通过后，不建议用前台 SSH 直接跑 full。推荐在 SSH 机器上后台启动：

```bash
bash scripts/launch_p15_gpu_full_detached.sh
```

full 默认：

```text
horizons: 5, 20, 30
contexts: 20, 60
seeds: 7, 42, 2026
epochs: 160
d_model: 128
num_blocks: 4
rank_weight: 0.02
target_transform: cross_sectional_demean
selection_metric: val_rank_ic
```

这才是可能跑几个小时的部分。

监控：

```bash
bash scripts/status_p15_gpu_full.sh
```

同步回本地：

```bash
bash scripts/sync_p15_results_from_ssh.sh <ssh-host> <remote-project-dir>
```

断点续跑：

```text
scripts/run_p15_gpu_tsmixer_ssh.sh 默认 SKIP_COMPLETED=1。
如果某个组合已经生成 summary、directions、rankic_summary 和 checkpoint，
再次运行 full 会自动跳过该组合。
如确实要强制重跑，可设置 FORCE=1。
```

## 5. 成功标准

不能只看 loss，要按金融任务看：

| 指标 | 解释 |
|---|---|
| `best_val_rank_ic` | 验证集横截面排序能力 |
| `rankic_mean_rank_ic` | 测试集平均 RankIC |
| `rankic_positive_rank_ic_rate` | RankIC 为正的窗口比例 |
| `rankic_mean_long_short_spread` | top/bottom 研究组合纸面收益差 |
| `directional_accuracy` | 涨跌方向准确率，只做辅助 |
| `mae/rmse` | 点预测误差，不是主指标 |

建议写入报告的判断逻辑：

```text
如果 h20 TSMixer 的 test RankIC 超过 flat Kline regression，
并且 positive rate 和 long-short spread 不恶化，才可以说 GPU 神经 adapter 有主力价值。

如果没有超过，则仍然有价值：
说明有限样本下轻量金融结构 adapter 比小型神经网络更稳。
```

## 6. 风险

| 风险 | 处理 |
|---|---|
| CUDA 不可用 | 先修环境，不进入 full |
| validation RankIC 高但 test 低 | 视为验证集过拟合，不能包装成提升 |
| h5 提升但 h20/h30 不提升 | 写成 horizon-specific adapter |
| 训练很久但指标不如 Ridge | 保留为负结果，强调金融小样本和结构先验的重要性 |

## 7. 下一步

```text
P15.0: SSH 上跑 readiness check - 已完成
P15.1: SSH 上跑 smoke - 已完成
P15.2: smoke 确认 device=cuda 后，再跑 full - 已确认
P15.pre: 后台启动、状态监控、断点续跑、结果同步脚本 - 已完成
P15.3: 后台启动 full，持续监控并同步结果
```

## 8. 已完成的 GPU Smoke 结果

2026-06-02 已在 SSH 上完成 P15 smoke：

```text
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
CUDA torch: 2.7.1+cu126
device: cuda
amp: True
train_samples: 9228
val_samples: 11269
test_samples: 17988
parameters: 68087
```

smoke 配置：

```text
horizon: h5
context_length: 20
d_model: 64
num_blocks: 3
epochs: 3
seed: 7
```

smoke 结果：

| metric | value |
|---|---:|
| best_epoch | 1 |
| best_val_rank_ic | 0.034606 |
| test mean RankIC | 0.041412 |
| positive RankIC rate | 56.02% |
| mean long-short spread | 0.002814 |
| directional accuracy | 50.93% |

产物：

```text
results/metrics/p15_gpu_training_readiness_ssh.md
results/metrics/p15_gpu_training_readiness_smoke.md
results/metrics/p15_gpu_tsmixer_personal_watchlist_etf_smoke_report.md
results/metrics/p15_gpu_tsmixer_personal_watchlist_etf_smoke_comparison.csv
results/models/p15_gpu_tsmixer_personal_watchlist_etf_smoke_h5_ctx20_dm64_b3_seed7.pt
```

结论：

```text
P15 大训练链路已经打通。
现在可以进入 full sweep，但 full 会明显更耗时，应作为下一阶段长任务运行并监控。
```

## 9. Full Sweep 结果

2026-06-02 19:20 CST 启动，2026-06-02 19:48 CST 完成 P15 full sweep：

```text
pid: 214658
log: results/logs/p15_gpu_full_20260602_192006.log
mode: full
horizons: 5, 20, 30
contexts: 20, 60
seeds: 7, 42, 2026
epochs: 160
device: cuda
amp: True
completed summaries: 18/18
completed rankic summaries: 18/18
```

最终状态检查：

```text
process: not running because sweep finished
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
GPU utilization: 0%
GPU temperature: 51C
warnings/errors: no warning or error found in status/log tail
```

本地同步产物：

```text
results/metrics/p15_gpu_tsmixer_personal_watchlist_etf_full_report.md
results/metrics/p15_gpu_tsmixer_personal_watchlist_etf_full_comparison.csv
results/metrics/p15_gpu_tsmixer_personal_watchlist_etf_full_partial_report.md
results/metrics/p15_gpu_tsmixer_personal_watchlist_etf_full_partial_comparison.csv
results/logs/p15_gpu_full_20260602_192006.log
results/models/p15_gpu_tsmixer_personal_watchlist_etf_full_*.pt
```

### 9.1 三种子聚合结果

| horizon | context | test mean RankIC | positive rate | long-short spread | directional accuracy | best val RankIC |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 20 | 0.044832 +/- 0.012097 | 55.11% +/- 1.45% | 0.000918 +/- 0.000788 | 52.53% +/- 0.69% | 0.037134 +/- 0.007361 |
| 5 | 60 | 0.034810 +/- 0.008632 | 52.92% +/- 2.69% | 0.002239 +/- 0.000213 | 51.67% +/- 1.20% | 0.062854 +/- 0.030945 |
| 20 | 20 | 0.025106 +/- 0.028562 | 53.83% +/- 4.35% | 0.003405 +/- 0.004841 | 50.84% +/- 0.21% | 0.139761 +/- 0.030763 |
| 20 | 60 | 0.008660 +/- 0.012619 | 52.31% +/- 3.53% | 0.000311 +/- 0.002585 | 49.41% +/- 0.24% | 0.120926 +/- 0.015735 |
| 30 | 20 | 0.034614 +/- 0.025778 | 56.93% +/- 6.03% | 0.006258 +/- 0.002290 | 51.46% +/- 1.26% | 0.153705 +/- 0.023558 |
| 30 | 60 | 0.004667 +/- 0.017299 | 50.85% +/- 1.80% | 0.002807 +/- 0.003745 | 50.56% +/- 1.11% | 0.119281 +/- 0.033576 |

### 9.2 关键观察

```text
1. context=20 在 h5/h20/h30 三个 horizon 上都比 context=60 更稳。
2. h5/context20 是最稳定的短线排序组合，平均 RankIC 0.044832。
3. h30/context20 的 long-short spread 最高，平均 0.006258，但 seed 波动也更大。
4. h20/context20 出现 seed2026 负 RankIC，说明中线模型仍存在随机种子和验证集选择风险。
5. context=60 的验证集 RankIC 不低，但测试集普遍回落，说明长上下文在当前小样本里更容易验证集过拟合。
```

单次最高测试 RankIC：

| horizon | context | seed | test mean RankIC | positive rate | long-short spread | best val RankIC |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | 20 | 42 | 0.059638 | 62.77% | 0.007517 | 0.168993 |
| 5 | 20 | 42 | 0.058762 | 54.56% | 0.001102 | 0.044973 |
| 20 | 20 | 42 | 0.046994 | 57.12% | 0.005563 | 0.167028 |

报告口径：

```text
P15 不能只写“GPU 大模型更强”。
更科学的结论是：FinLiteTSMixer 在有限样本下能学到可用的 K线序列排序信号，
但最佳窗口更偏短上下文 context=20；长上下文 context=60 的验证集表现不等于测试集泛化。
下一步 P15.5 必须把 h5/h20/h30 的最佳 context=20 模型和 P9/P12/P13 轻量 adapter 做同协议对照。
```
