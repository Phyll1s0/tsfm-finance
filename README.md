# TSFM-Finance · 行业条件化的 A 股收益排序

给定同一交易日一组股票的历史 K 线，哪些股票在未来 5、20 或 30 个交易日的收益可能更高？这是上海交通大学 CS3308 机器学习课程项目（Hao Lou）研究的问题。主模型 **IC-MoE PatchTST** 为每只股票输出三个分数，每个周期单独排序。

[论文 PDF](paper.pdf) · [课程海报](CS3308-ML-poster.pdf) · [实验记录](docs/03_benchmark_and_results/) · [项目索引](PROJECT_INDEX.md)

## 模型如何打分

1. **学习 K 线形态。** 各股票共用一个 PatchTST 编码器。它把过去 60 个交易日的量价特征按每 15 日一段切分，将连续数值投影为向量，再通过 Transformer 提取时间特征。
2. **加入行业信息。** 每只股票按行业大类查得一个可学习的向量。小型网络把它转换成修正量，以 0.10 的系数加到时间特征上。这样，同样的量价形态可以随行业背景得到不同的评分。
3. **混合专家输出。** 路由网络结合修正后的特征与行业向量，为六个专家打权重，再对专家输出加权求和。论文主结果采用允许股票自由混合专家的版本（实验编号 P96）。实际评分脚本汇总三个随机种子的同日排名。

[模型实现](src/tsfm_finance/models/finlite.py) · [行业分组规则](scripts/build_p87_industry_expert_labels.py) · [训练脚本](scripts/train_p51_financial_patch_transformer.py) · [评分脚本](scripts/score_p87_latest_icmoe.py)

## 快速运行检查

从仓库根目录执行以下命令，可以在合成数据上检查模型前向计算。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas torch
python scripts/run_submission_smoke.py
```

## 仓库导航

| 想看什么 | 入口 |
| --- | --- |
| 论文中的评估协议与模型对照 | [论文源码](paper.tex) |
| 行业条件、路由先验和数据规模的消融实验 | [Transformer-MoE 实验笔记](docs/04_transformer_moe/) |
| 课堂演示 | 在本地浏览器打开 [demo/index.html](demo/index.html) |
| 数据下载、特征构建与实验脚本 | [脚本索引](scripts/README.md) |
| 股票池与行业标签 | [配置目录](configs/) |
