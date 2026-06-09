# Project Index

这是整个项目的整理版索引。它的目标是让你以后快速知道“代码在哪里、结果在哪里、论文材料在哪里、哪些文档应该先看”。

## 1. 最终交付物

```text
submission/CS3308_ML_Final_Project_LouHao.zip
deliverables/CS3308_ML_Final_Project_LouHao.zip
deliverables/TSFM_Finance_A_Share_Poster.pptx
paper.pdf
paper.tex
```

## 2. 代码入口

```text
src/tsfm_finance/models/finlite.py
scripts/train_p51_financial_patch_transformer.py
scripts/run_submission_smoke.py
scripts/build_p56_same_date_return_benchmark.py
scripts/build_p86_transformer_moe_comparison_report.py
scripts/build_p87_industry_prior_moe_report.py
```

`scripts/README.md` 里按用途列出了主要脚本。

## 3. 文档入口

```text
docs/00_project_management/
docs/01_literature/
docs/02_plans_and_runbooks/
docs/03_benchmark_and_results/
docs/04_transformer_moe/
docs/05_reports_and_paper/
docs/06_presentation/
docs/07_trading_watchlist/
docs/99_archive_misc/
```

最推荐先看：

```text
docs/03_benchmark_and_results/总结实验结论.md
docs/03_benchmark_and_results/P60_最终Benchmark卡片_2026-06-05.md
docs/04_transformer_moe/Transformer_MoE_主创新展示材料_2026-06-07.md
docs/05_reports_and_paper/论文质量检查报告_2026-06-07.md
```

## 4. 结果入口

```text
results/metrics/
results/logs/
results/models/
results/scores/
results/paper_trading/
```

`results/` 体积较大，主要保留完整实验输出。GitHub 版只保留目录占位符，完整指标、方向分数、模型权重和日志在远程实验机或本地备份中保存。

## 5. 数据入口

```text
data/raw/
data/processed/
configs/baostock_all_a_universe.csv
configs/a_share_industry_labels.csv
configs/p84_condition_labels.csv
configs/p87_industry_expert_labels.csv
```

完整 A 股数据缓存不建议放进课程提交 zip。

GitHub 版同样不提交完整 A 股数据、HuggingFace 缓存和大规模中间特征；代码默认保留可复现实验入口，数据需要按 README 或脚本说明重新下载/生成。

## 6. 推荐工作流

1. 读 `README.md` 和本文件。
2. 用 `scripts/run_submission_smoke.py` 验证代码可运行。
3. 看 `docs/03_benchmark_and_results/` 理解 benchmark。
4. 看 `docs/04_transformer_moe/` 理解创新点。
5. 用 `paper.pdf` 和 `deliverables/TSFM_Finance_A_Share_Poster.pptx` 做最终展示。
