# P53 Tokenizer Adaptation Protocol

## 背景

P52 复现了 Kronos-style 的 K线语言建模范式：past-only normalization、hierarchical K-line tokens、causal next-token CE、自回归 probe。
但 P52 all-A 1000 没有超过 all-A 300，说明当前 deterministic tokenizer 是主要瓶颈之一。

## 核心问题

```text
如果 tokenizer 更接近 Kronos 官方的 learned financial K-line tokenizer，
P52 token LM 的自回归 RankIC probe 是否会提升？
```

## 对照组

| tokenizer | 说明 | 当前状态 |
|---|---|---|
| deterministic | P52 当前版本：close_z + body/range/volume 手工分桶 | 已完成 300/1000 |
| learned-lite | 课程版轻量 autoencoder / VQ / BSQ tokenizer，从 OHLCV 窗口学习 token | P53 待实现 |
| official | `NeoQuasar/Kronos-Tokenizer-base` 或 mini tokenizer | P53 待验证环境/加载 |

## 固定协议

| 项目 | 固定设置 |
|---|---|
| 数据 | all-A 300，seed=7，start=2016-01-01 |
| split | train<=2021-12-31, val<=2023-12-31, test>2023-12-31 |
| context | 60 |
| pred horizon probe | h1/h5/h20/h30 |
| LM backbone | d_model=64, layers=2, heads=4 |
| 训练上限 | train 120k, val 30k, test 30k |
| 主指标 | autoregressive probe mean RankIC |
| 辅助指标 | token loss/perplexity, token entropy, token usage, reconstruction loss |

## 决策门槛

| 结果 | 后续 |
|---|---|
| learned-lite h30 > deterministic h30 by >= 0.01 | 扩到 all-A 1000 |
| official tokenizer probe 明显优于 deterministic | 做 official-token adapter |
| tokenizer 只降低 recon loss 但 RankIC 不升 | 保留为负结果，不继续扩大 |
| token usage collapse | 加 entropy regularization 或降低 vocab |

## 当前基线

| pool | tokenizer | h1 | h5 | h20 | h30 |
|---:|---|---:|---:|---:|---:|
| 300 | deterministic | 0.033501 | 0.038162 | 0.037824 | 0.036783 |
| 1000 | deterministic | 0.030711 | 0.032703 | 0.029712 | 0.028647 |

## 实验结论写法

如果 P53 成功：

```text
P52 证明了 Kronos-style token LM 的训练范式；P53 进一步证明 tokenizer 质量决定了金融市场语言模型是否能产生稳定排序信号。
```

如果 P53 失败：

```text
我们复现了 Kronos-style tokenization/LM pipeline，但课程算力下的 tokenizer 学习不足以接近官方 Kronos 表示，因此最终 ranking 主模型仍采用 P51 continuous Patch Transformer。
```
