# P85 Transformer-MoE 行业训练实话说明

更新时间：2026-06-07

这份说明专门回答一个关键问题：我们现在的 MoE 到底有没有按行业训练？结论要分清楚：

```text
已经做了：
一个共享 PatchTST / Transformer backbone + 多专家 MoE head。
行业/主题标签作为 gate 条件输入，让模型学习“某个样本应该更相信哪些专家”。

还没有做：
不是每个行业单独训练一个完全独立的 Transformer。
不是已经证明每个专家都对应一个清晰行业。
```

## 1. 行业信息从哪里来

当前行业/主题标签文件是：

```text
configs/p84_condition_labels.csv
```

统计口径：

| 项 | 数量 |
|---|---:|
| 总标签行数 | 5275 |
| A 股行业标签 | 5207 |
| 关注池/ETF/海外主题标签 | 68 |
| `industry_l1` 粗行业/主题数 | 24 |

生成链路：

1. `scripts/build_p84_industry_labels.py`
   读取 all-A 股票池，优先用 baostock 行业查询生成 A 股行业标签；如果外部行业查询不可用，则用股票名称关键词和证监会行业大类做 fallback。

2. `scripts/build_p84_condition_labels.py`
   把 A 股行业标签和 `configs/stock_universes.csv` 里的关注池/ETF 主题合并，得到统一的 `industry_l1 / industry_l2 / industry_l3 / industry_source`。

3. `scripts/train_p51_financial_patch_transformer.py`
   训练前通过 `--industry-labels configs/p84_condition_labels.csv` 把标签按 `symbol` 合并到 all-A 特征表中。

当前覆盖率是可用的：远端训练日志显示 `industry_l1_coverage=1.000`。

## 2. 现在不是“每个行业单独一个模型”

目前不是这样：

```text
科技股训练一个 Transformer
金融股训练一个 Transformer
医药股训练一个 Transformer
然后手动拼起来
```

目前是这样：

```text
所有股票共用同一个 PatchTST/Transformer backbone
每个样本带一个行业/主题 condition id
condition id 被嵌入成向量
gate 根据 K 线 hidden state + 行业 embedding 给出专家权重
多个专家头共同输出 h5/h20/h30 的收益、方向和波动预测
```

这种设计更符合有限算力：如果每个行业单独训练一个 Transformer，很多行业样本会很少，过拟合会更严重；共享 backbone 则能先学习通用 K 线结构，再让 MoE gate 学行业差异。

## 3. 模型公式

设输入 K 线窗口为 \(X\)，行业条件为 \(c\)。

PatchTST backbone 先提取序列表示：

```text
h = TransformerPatchEncoder(X)
```

行业条件通过 embedding 进入 gate：

```text
e_c = Embedding(c)
g = softmax(Gate([h, e_c]) / temperature)
```

第 \(k\) 个专家头输出一个预测：

```text
y_k = Expert_k(h)
```

最终预测是 soft mixture：

```text
y_hat = sum_k g_k * y_k
```

P85.8 还尝试了 horizon-specific gate：

```text
g_h = softmax(Gate_h([h, e_c]) / temperature)
y_hat_h = sum_k g_{h,k} * Expert_k(h)_h
```

也就是 h5/h20/h30 可以有不同专家权重。但 seed7/42 的 hgate-only 结果都为负，所以它目前只是消融分支；如果后续有价值，更可能来自 `condition_dropout + horizon-specific gate` 的联合作用。

## 4. 训练了哪些参数

P85 使用 P60 PatchTST checkpoint 初始化主干：

```text
loaded init_checkpoint=results/models/p60_patchtst_date_rank_finetune_from_random_...
strict=False
```

加载进来的主要是 PatchTST backbone 参数。新训练的主要部分包括：

```text
condition_embeddings
gate
return_experts
direction_experts
volatility_experts
```

因此它不是从零训练大模型，而是：

```text
P60 金融 PatchTST backbone
+ 新训练行业条件 embedding
+ 新训练 MoE gate
+ 新训练多专家预测头
```

这正好适合课程项目的叙事：有限算力下做领域迁移和结构创新，而不是硬凑超大预训练。

## 5. 当前实验结果

same-seed 对照：

| 分支 | seed | macro RankIC |
|---|---:|---:|
| P83 no-condition MoE | 7 | 0.130136 |
| P84 full-condition MoE | 7 | 0.132949 |
| P85 `industry_l1 temp=0.7` | 7 | 0.133250 |
| P85 `industry_l1 temp=0.7` | 42 | 0.122116 |
| P85 `industry_l1 temp=0.7` | 2026 | 0.132796 |

三 seed 汇总：

| 分支 | mean macro RankIC | std | vs P83 mean | vs P84 mean |
|---|---:|---:|---:|---:|
| P85 `industry_l1 temp=0.7` | 0.129387 | 0.006301 | +0.004458 | +0.003209 |
| P85 `full temp=0.7` | 0.126118 | 0.007342 | +0.001188 | -0.000061 |

当前结论：

```text
粗行业 industry_l1 gate 是当前主候选；
full metadata 并不稳定；
更细行业 + board 信息出现负迁移；
MoE 主卖点可以讲，但必须讲成 soft industry-aware routing，而不是硬行业专家已经完全形成。
```

P85.8 最新状态：

| 分支 | seed | h5 | h20 | h30 | macro | 结论 |
|---|---:|---:|---:|---:|---:|---|
| `industry_l1 cdrop=0 hgate=1` | 7 | 0.105829 | 0.143402 | 0.140975 | 0.130069 | 低于普通 l1 seed7，暂记负结果 |
| `industry_l1 cdrop=0 hgate=1` | 42 | 0.107502 | 0.125587 | 0.123393 | 0.118879 | 低于普通 l1 seed42，hgate-only 不主推 |
| `industry_l1 cdrop=0 hgate=1` | 2026 | 0.106142 | 0.128155 | 0.126169 | 0.120155 | 低于普通 l1 seed2026，hgate-only 三 seed 确认负结果 |
| `industry_l1 cdrop=0.05 hgate=0` | 7 | 0.102589 | 0.142356 | 0.143789 | 0.129578 | 修复 bug 后可训练，但低于普通 l1 seed7，暂记负结果 |
| `industry_l1 cdrop=0.05 hgate=0` | 42 | 0.103082 | 0.133957 | 0.134905 | 0.123981 | 高于普通 l1 seed42，但整体仍不主推 |
| `industry_l1 cdrop=0.05 hgate=0` | 2026 | 0.109849 | 0.138109 | 0.137702 | 0.128553 | 高于 P83/P84 seed2026，但三 seed mean 低于普通 l1 |
| `industry_l1 cdrop=0.05 hgate=1` | 7 | 0.114077 | 0.145922 | 0.139839 | 0.133279 | 略高于普通 l1 seed7=0.133250，是 single-seed 微正结果 |
| `industry_l1 cdrop=0.05 hgate=1` | 42 | 0.104235 | 0.130072 | 0.130690 | 0.121666 | 低于普通 l1 seed42 和 P83 seed42，组合门控不主推 |
| `industry_l1 cdrop=0.05 hgate=1` | 2026 | 0.109982 | 0.137256 | 0.140327 | 0.129188 | 高于 P83/P84 seed2026，但三 seed mean 低于普通 l1 |

补充调试记录：`condition_dropout=0.05` 第一次远端启动时暴露了 `condition_dropout_ids` 的 batch 形状 bug。原因是 Dataset 对每个样本返回同一个 dropout token 向量，DataLoader 会把它堆成 `[batch, condition_count]`，旧代码又额外 `unsqueeze(0)`，导致 expand 维度不匹配。已修复 `scripts/train_p51_financial_patch_transformer.py`，并在远端重启 P85.8，继续跑剩余 dropout/hgate 组合。

行业路由审计：已新增 `scripts/build_p85_industry_routing_audit.py`。它按 `industry_l1` 汇总 test split 的 gate mean、dominant expert、gate spread、top2 gate gap 和 pooled Spearman。这里的 pooled Spearman 只是行业解释统计，不等同于正式 date-mean RankIC。当前初步结论是 gate 仍是高熵 soft routing，但不同行业/seed/horizon 已出现不同 dominant expert；后续要用最终 P85 候选重跑并画 heatmap。

## 6. 下一步怎么把它变成主卖点

1. 跑完 P85.8：
   已完成。单独 horizon gate 在 seed7/42/2026 都为负；单独 dropout 三 seed mean=0.127371，低于普通 l1 mean=0.129387；二者组合 seed7/2026 为正但 seed42 转负，三 seed mean=0.128044，仍低于普通 l1。当前主线明确偏向普通 coarse `industry_l1`。

2. 做 P85.9 industry routing audit：
   按 `industry_l1` 汇总每个行业的 mean gate weight、dominant expert、行业内 RankIC 和样本数。

3. 做行业级可视化：
   如果某些行业对专家权重明显不同，就画 heatmap；如果 gate 高熵，则诚实写成 soft routing 和条件化校准。

4. 做更强版本：
   在 `industry_l1` 主候选上尝试更长训练、1000 pool、多 seed 和 P60/P60.2d 不同容量 checkpoint 初始化。

5. 写进论文：
   主 claim 不写“我们训练出了行业专属大模型”，而写“我们提出了粗行业条件化的 Transformer-MoE，在有限算力下通过共享序列表征和软专家路由提升金融横截面排序”。
