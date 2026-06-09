# TSFM-Finance

面向 A 股横截面收益率排序的金融时间序列基础模型课程项目。

本项目从 TimesFM、Chronos、Kronos 等时间序列基础模型出发，围绕 A 股日线 K 线数据构建同日期、同股票池的 benchmark，重点研究 PatchTST/Transformer、行业条件化 Transformer-MoE、行业先验路由、规模效应、交易成本和稳健性审计。

## 当前主线

- 任务：给定历史 OHLCV/K 线序列，对未来 `h5/h20/h30` 收益率做横截面排序。
- 核心指标：date-wise RankIC、投资模拟收益、换手率、回撤、行业/板块暴露。
- 主模型：`FinancialPatchTSTMoE` / IC-MoE PatchTST，位于 `src/tsfm_finance/models/finlite.py`。
- 最终主线：P87 industry-conditioned PatchTST-MoE / industry-prior routing。
- 创新主线：行业条件化 Transformer-MoE、soft expert routing、同日期 RankIC benchmark、sector-neutral 与交易成本审计。

## 项目结构

```text
src/                  核心 Python 包：模型、数据、评估工具
scripts/              训练、下载、benchmark、审计、demo 构建脚本
configs/              股票池、行业标签、benchmark 协议配置
data/                 本地数据缓存，GitHub 版只保留占位符
results/              实验结果、模型、日志、指标，GitHub 版只保留占位符
demo/                 教师展示用 HTML demo
papers/               相关论文 PDF 与论文说明
docs/                 已整理的项目文档、实验记录、报告和答辩材料
deliverables/         最终 poster、答辩 PPT、提交 zip 等交付物
submission/           课程提交包目录
templates/            课程模板和外部模板
build/                编译缓存、论文文本抽取、LaTeX 临时文件
external/             外部 baseline 仓库，例如 Kronos
```

根目录只保留项目入口文件：

```text
README.md
PROJECT_INDEX.md
paper.tex / paper.pdf / ref.bib / neurips_2023.sty
requirements.txt
```

## 快速运行检查

这个 smoke test 不依赖真实 A 股大数据，会生成一个合成 panel，实例化 Transformer-MoE 并输出 RankIC：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas torch scikit-learn
export PYTHONPATH="$PWD/src"

python scripts/run_submission_smoke.py \
  --output results/metrics/submission_smoke_rankic_local.csv
```

完整 GPU 实验主要在远程机器 `remote GPU workspace` 上运行，使用 `uv` 和 CUDA 环境。GitHub 仓库不包含原始 A 股数据、HuggingFace 缓存、模型 checkpoint、`*_directions.csv` 大型中间结果或课程提交 zip；这些文件可在远程实验机或课程提交包中单独保留。

## 关键入口

- 项目总索引：`PROJECT_INDEX.md`
- 文档目录说明：`docs/README.md`
- 脚本目录说明：`scripts/README.md`
- 最终论文：`paper.pdf`
- 最终课程提交包：本地 `submission/CS3308_ML_Final_Project_LouHao.zip`，不提交到 GitHub。
- 备份提交包：本地 `deliverables/CS3308_ML_Final_Project_LouHao.zip`，不提交到 GitHub。

## 关键实验脚本

```bash
# all-A PatchTST / Transformer 主 baseline
bash scripts/launch_p60_patchtst_all_a_300_detached.sh
bash scripts/status_p60_patchtst_all_a_300.sh

# full-scale industry-conditioned Transformer-MoE
bash scripts/launch_p86_transformer_moe_full_detached.sh
bash scripts/status_p86_transformer_moe_full.sh

# industry-prior MoE follow-up
bash scripts/launch_p87_industry_prior_moe_detached.sh
bash scripts/status_p87_industry_prior_moe.sh

# benchmark / report rebuild
python scripts/build_p56_same_date_return_benchmark.py
python scripts/build_p86_transformer_moe_comparison_report.py
python scripts/build_p87_industry_prior_moe_report.py
```

## 最终提交

课程提交包已经生成：

```text
submission/CS3308_ML_Final_Project_LouHao.zip
```

包内包含 poster、minipaper、可运行代码、README、关键指标、demo 和按主题整理后的文档。
