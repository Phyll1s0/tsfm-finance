# P77 Reproducibility and Open-source Checklist

更新时间：2026-06-06

本文数据截止：2026-06-05。

本文件用于开源前检查和论文 reproducibility 章节。目标不是把所有历史运行痕迹都公开，而是公开足够复现主实验的代码、配置、指标摘要和说明，同时排除大数据、模型权重、远端机器信息和任何投资建议式输出。

## 1. 当前检查结论

| 检查项 | 结论 | 处理 |
|---|---|---|
| 明文密码 | 未在当前开源范围内发现 | 不写入任何文档或脚本 |
| API token | 未发现真实 token；Tiingo 脚本仅从环境变量读取 `TIINGO_API_TOKEN` | 保留环境变量方式 |
| SSH host / remote path | 发现部分同步脚本和文档中有个人远端默认值 | 已把 P15/P16/P18/P19 sync 脚本改为强制传参；当前 TODO/准备文档改为占位符 |
| `.env` | 未发现需要发布的 `.env` 文件 | `.gitignore` 已忽略 `.env` |
| 原始数据 | 本地 `data/` 存在但被 `.gitignore` 忽略 | 不直接开源原始行情 |
| 大模型权重 | `results/models/*.pt` 存在但不应直接发布 | 只发布权重命名、summary 和复现命令 |
| 结果大文件 | `results/metrics/`、`results/forecasts/` 中有大量 CSV | 只精选小型 `.md` 和 summary CSV |
| external Kronos | `external/Kronos` 是官方仓库副本 | 开源时建议作为 submodule / 复现说明，不把第三方 repo 混进主代码 |
| LICENSE | 当前项目根目录没有 LICENSE | 建议课程提交前选择 MIT 或 Apache-2.0，并说明数据/第三方模型不在许可范围内 |

## 2. 已完成的安全修正

已修正以下脚本，使它们不再包含个人远端默认值：

| 文件 | 修正 |
|---|---|
| `scripts/sync_p15_results_from_ssh.sh` | 改为 `bash ... <ssh-host> <remote-project-dir>` |
| `scripts/sync_p16_results_from_ssh.sh` | 改为强制传入 host/path |
| `scripts/sync_p18_results_from_ssh.sh` | 改为强制传入 host/path |
| `scripts/sync_p19_results_from_ssh.sh` | 移除示例中的密码环境说明，改为普通 SSH 参数 |
| `GPU大训练准备.md` | 同步命令改为占位符 |
| `Transformer后端升级评估_2026-06-05.md` | host/path 改为占位符 |
| `TODO_机器学习大作业.md` | 远端环境记录改为泛化表述 |

扫描说明：许多文件包含 `token` 这个词，但属于 tokenizer / token LM / Kronos-Tokenizer 的模型术语，不是密钥。

## 3. 建议开源范围

### 3.1 可以开源

| 路径 | 原因 |
|---|---|
| `src/` | 核心模型、数据处理和指标函数 |
| `scripts/` | 训练、评估、下载、benchmark 和 audit 脚本 |
| `configs/stock_universes.csv` | 股票池/主题配置，可解释 ETF scorer |
| `configs/p56_paper_benchmark_matrix.csv` | benchmark 对齐配置 |
| `demo/` | 答辩和结果展示页面 |
| `README.md` | 需要更新成最终复现入口 |
| `requirements.txt` | 当前基础依赖 |
| `P73_Benchmark_Rationale_2026-06-06.md` | benchmark rationale |
| `P74_Innovation_Evidence_Matrix_2026-06-06.md` | 创新点证据矩阵 |
| `P75_Result_Visualization_Pack_2026-06-06.md` | 论文图表包 |
| `P76_Final_Paper_Draft_2026-06-06.md` | 论文初稿 |
| 精选 `results/metrics/*.md` | 小型可读报告，支持论文表格 |

### 3.2 不建议直接开源

| 路径/内容 | 原因 | 替代方式 |
|---|---|---|
| `data/raw/` | 原始行情数据体量大，且受数据源条款影响 | 发布下载脚本和 cutoff |
| `data/processed/` | 处理后全 A 数据仍很大 | 发布 feature builder 脚本 |
| `results/models/*.pt` | 权重较大，且不一定需要 | 发布 checkpoint 命名和训练命令 |
| `results/forecasts/` | 大量逐标的预测，可能被误解为投资建议 | 只发布汇总指标 |
| 大型 `results/metrics/*.csv` | 很多是逐日/逐标的明细 | 只保留 summary CSV 或 `.md` report |
| `external/Kronos/` | 第三方仓库 | 用 README 写明 clone 命令 |
| 历史草稿与早期路线文档 | 有些包含远端执行描述或已过期结论 | 论文提交包只放 P73-P80 与最终报告 |

## 4. 复现入口建议

### 4.1 环境

当前仓库有 `requirements.txt`，但还没有 `pyproject.toml` 或 lock 文件。课程提交建议保留简洁依赖：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

如果需要 CUDA 训练，建议在 README 中单独说明：

```bash
# 示例，不写具体远端机器
pip install torch --index-url <pytorch-cuda-wheel-index>
```

### 4.2 数据下载

全 A 数据不直接发布。复现者应运行：

```bash
python scripts/download_baostock_all_a_daily.py \
  --output data/processed/baostock_all_a_daily_ohlcv.csv
```

美国股票或 ETF 可选：

```bash
python scripts/download_yfinance_data.py \
  --symbols AAPL MSFT NVDA \
  --start 2018-01-01
```

Tiingo 只通过环境变量读取 token：

```bash
export TIINGO_API_TOKEN=<your-token>
python scripts/download_tiingo_eod.py --symbols AAPL MSFT --start 2018-01-01
```

### 4.3 主 benchmark 复现路径

建议 README 中提供三档复现：

| 档位 | 目标 | 命令入口 |
|---|---|---|
| smoke | 验证环境、数据和指标函数 | `scripts/run_chronos_smoke_test.py`、`scripts/run_synthetic_rolling_eval.py` |
| core | 复现 all-A 300 RankIC 主表 | `scripts/build_p56_same_date_return_benchmark.py` |
| paper | 复现论文关键表 | P60/P63/P64/P70/P71 对应脚本和已有 summary |

推荐 paper 级别复现顺序：

```text
1. download/build data
2. train/evaluate P60 PatchTST or use existing small summaries
3. build P56 same-date benchmark
4. build P60 Qlib-style investment simulation
5. build P64 h12 same-window leaderboard
6. run P71 benchmark correctness audit
```

### 4.4 远端 GPU 工作流

远端同步脚本现已强制传入 host/path：

```bash
bash scripts/sync_to_ssh.sh --full <ssh-host> <remote-project-dir>
bash scripts/sync_p15_results_from_ssh.sh <ssh-host> <remote-project-dir>
```

不要在 README、脚本或论文中写入个人 SSH 地址、用户名、密码或默认远端路径。

## 5. 精选结果文件建议

为了让论文可复核，但不把大 CSV 全塞进仓库，建议开源以下小型报告：

| 文件 | 用途 |
|---|---|
| `results/metrics/p56_same_date_return_benchmark_report.md` | all-A 300 RankIC 主表 |
| `results/metrics/p64_all_a_300_h12_n24_same_window_leaderboard_report.md` | Kronos h12 direct transfer 对照 |
| `results/metrics/p70_same_benchmark_report.md` | h12 residual adapter 对照 |
| `results/metrics/p71_benchmark_correctness_audit_report.md` | benchmark 可复算审计 |
| `results/metrics/p53_official_kronos_tokenizer_adaptation_report.md` | official tokenizer 对照 |
| `results/metrics/p53_return_aware_tokenizer_lm_comparison_report.md` | token branch ablation |
| `results/metrics/p57_long_context_comparison_report.md` | multi-resolution gate 消融 |
| `results/metrics/p60_hybrid_probabilistic_selector_report.md` | WQL/quantile 分支 |
| `results/metrics/p55_etf_specific_scorer_purged_report.md` | ETF coverage |

如果 `.gitignore` 继续忽略 `results/metrics/*`，可以把这些文件复制到 `paper_artifacts/metrics/`，或者在提交时显式 force-add 精选文件。

## 6. README 需要补的内容

当前 `README.md` 仍偏早期 milestone。建议后续 P80 前更新为：

1. 项目一句话：有限算力金融 TSFM 迁移与 A 股横截面排序 benchmark。
2. 目录结构：`src/`、`scripts/`、`configs/`、`demo/`、`paper docs`。
3. 快速开始：安装依赖、下载小样本、跑 smoke。
4. 复现主表：P56/P60/P64/P70/P71。
5. 数据说明：截止 2026-06-05，不直接发布全 A 原始数据。
6. 模型说明：PatchTST 主线、token branch、Kronos direct transfer。
7. Claim boundary：非投资建议，不声称超过完整 TimesFM/Chronos/Kronos SOTA。

## 7. 论文 reproducibility 段落可直接使用

```text
For reproducibility, we release the model code, benchmark scripts, configuration files, demo pages, and selected summary reports. Raw all-A OHLCV data and large model checkpoints are not redistributed; instead, we provide data downloading scripts based on public data providers and report the fixed data cutoff date of 2026-06-05. All paper claims are based on same-date or same-window evaluation scripts, and the benchmark correctness audit recomputes the key RankIC and investment-simulation tables from lower-level rows.
```

中文版本：

```text
为保证可复现性，本文计划公开模型代码、benchmark 脚本、配置文件、demo 页面和精选 summary 报告。全 A 原始行情和大型模型权重不直接发布，而是提供公开数据源下载脚本，并固定数据截止日期为 2026-06-05。所有论文结论均来自 same-date 或 same-window 评价脚本，P71 benchmark correctness audit 会从底层明细重新计算关键 RankIC 和投资仿真表。
```

## 8. P77 状态

| 子任务 | 状态 | 结论 |
|---|---|---|
| P77.1 检查密码/API token/SSH 信息 | done | 已检查并清理当前开源范围内的远端默认值；真实 token 只允许环境变量 |
| P77.2 开源代码范围 | done | 建议公开 `src/`、`scripts/`、`configs/`、`demo/`、P73-P76 文档和精选小报告 |
| P77.3 数据开源范围 | done | 不发布原始全 A 数据，只发布下载脚本和 cutoff |
| P77.4 模型权重开源范围 | done | 默认不发布大权重，可选发布小 checkpoint 或命令 |
| P77.5 README 复现入口 | done_plan | 已列出 README 需要更新的结构 |
| P77.6 License | done_plan | 根目录尚无 LICENSE；建议用户确认 MIT 或 Apache-2.0 |
