# TSFM-Finance · 行业条件化的 A 股收益排序

给定同一交易日一组股票的历史 K 线，哪些股票在未来 5、20 或 30 个交易日的收益可能更高？这是上海交通大学 CS3308 机器学习课程项目（Hao Lou）研究的问题。主模型 **IC-MoE PatchTST** 为每只股票输出三个分数，每个周期单独排序。

[论文 PDF](paper.pdf) · [课程海报](CS3308-ML-poster.pdf) · [实验记录](docs/03_benchmark_and_results/) · [项目索引](PROJECT_INDEX.md)

## 课程海报

[![IC-MoE PatchTST 课程海报，包含模型架构与实验结果](poster_design/ic-moe-patchtst-poster.png)](CS3308-ML-poster.pdf)

点击海报可打开原始 PDF，放大查看公式和实验表格。

## 模型如何打分

1. **学习 K 线形态。** 各股票共用一个 PatchTST 编码器。它把过去 60 个交易日的量价特征按每 15 日一段切分，将连续数值投影为向量，再通过 Transformer 提取时间特征。
2. **加入行业信息。** 每只股票按行业大类查得一个可学习的向量。小型网络把它转换成修正量，以 0.10 的系数加到时间特征上。这样，同样的量价形态可以随行业背景得到不同的评分。
3. **混合专家输出。** 路由网络结合修正后的特征与行业向量，为六个专家打权重，再对专家输出加权求和。论文主结果采用允许股票自由混合专家的版本（实验编号 P96）。实际评分脚本汇总三个随机种子的同日排名。

[模型实现](src/tsfm_finance/models/finlite.py) · [行业分组规则](scripts/build_p87_industry_expert_labels.py) · [训练脚本](scripts/train_p51_financial_patch_transformer.py) · [评分脚本](scripts/score_p87_latest_icmoe.py)

## 同一股票池上的排序效果

论文的 all-A 300 实验使用固定的 300 只 A 股，数据截止到 2026-06-05，按时间划分训练、验证和测试集。下表节选论文主表，覆盖 552 个共同测试日。每个测试日先按模型分数给股票排序，再和同日股票的实际未来收益排名计算 Spearman 相关系数，最后对日期取平均，得到 **RankIC**。Macro 是三个预测周期的等权平均，值越高表示排序越接近实际。

| 模型 | 5 日 RankIC | 20 日 RankIC | 30 日 RankIC | Macro |
| --- | ---: | ---: | ---: | ---: |
| DLinear | 0.0972 | 0.1089 | 0.1160 | 0.1074 |
| Ridge（K 线特征） | 0.0992 | 0.1184 | 0.1144 | 0.1107 |
| PatchTST 基线 | 0.1101 | 0.1349 | 0.1390 | 0.1280 |
| **IC-MoE PatchTST** | **0.1166** | **0.1549** | **0.1549** | **0.1422** |

相对表中的 PatchTST 基线，IC-MoE 的 Macro RankIC 增加了 0.0142，相对提升约 **11.1%**。提升最大的是 20 日周期。按行业对分数做中性化处理后，Macro RankIC 为 0.1359，保留约 95.6% 的原始指标值。这个检查用来区分选对行业与选对行业内个股的贡献。[评估协议](docs/03_benchmark_and_results/P73_Benchmark_Rationale_2026-06-06.md) · [行业中性审计](scripts/build_p102_sector_neutral_audit.py)

## 快速运行检查

在仓库根目录使用 Python 3.12 和 CPU 即可运行。以下命令适用于 macOS 或 Linux。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas torch
python scripts/run_submission_smoke.py
```

脚本随机初始化模型，用 60 个合成资产、24 个日期做一次前向计算。终端应显示 `sample_count=1440`、`expert_count=6` 对应的两列，以及各专家获得最高权重的次数。结果写入 `results/metrics/submission_smoke_rankic.csv`。这里的 `mean_rankic` 用于验证评估流程。[合成测试源码](scripts/run_submission_smoke.py)

## 在真实行情上复现

论文实验的数据截止日为 2026-06-05。从 GitHub 克隆后，`data/` 和 `results/` 中的实验目录只有占位文件。按目标准备输入即可。

| 目标 | 需要准备的输入 | 运行入口 |
| --- | --- | --- |
| 构建 300 只股票的特征 | 使用 BaoStock 全 A 日线，下载时指定 `--end-date 2026-06-05`。精确对齐论文还需要使用当时的股票池快照。 | [下载日线](scripts/download_baostock_all_a_daily.py) → [构建特征](scripts/build_p51_all_a_features.py)（`--sample-sizes 300`） |
| 训练论文中的行业适配模型 | 300 股特征、行业标签及 PatchTST 初始化权重。P96 使用 `industry_supergroup`、32 维适配器隐藏层、0.10 残差系数和 0 路由先验权重。 | [训练启动脚本](scripts/launch_p87_industry_prior_moe_detached.sh) · [配置与消融记录](docs/04_transformer_moe/P100_创新点审计收口报告_2026-06-07.md) |
| 用训练好的模型评分 | 将三个 P96 权重（种子 7、42、2026）放入 `results/models/`，并准备覆盖目标日期的特征文件。 | [评分脚本](scripts/score_p87_latest_icmoe.py) 的 `--features` 和 `--as-of-date` 参数指定输入和日期，`--allow-stale-days 0` 只纳入当天有特征的股票。 |

## 仓库导航

| 想看什么 | 入口 |
| --- | --- |
| 论文中的评估协议与模型对照 | [论文源码](paper.tex) |
| 行业条件、路由先验和数据规模的消融实验 | [Transformer-MoE 实验笔记](docs/04_transformer_moe/) |
| 课堂演示 | 在本地浏览器打开 [demo/index.html](demo/index.html) |
| 数据下载、特征构建与实验脚本 | [脚本索引](scripts/README.md) |
| 股票池与行业标签 | [配置目录](configs/) |
