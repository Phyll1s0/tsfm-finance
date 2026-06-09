# P85 Transformer-MoE 论文插入草稿

更新时间：2026-06-07

本文档用于把 P84/P85 的行业感知 Transformer-MoE 写成论文中的方法、实验和讨论小节。当前不是最终定稿，原因是 P85.8 多 seed 仍在远端继续跑；但这里的表述已经按“可防守、不过度声称”的口径整理。

## 方法：行业感知 Transformer-MoE Adapter

我们提出一个轻量级 industry-aware Transformer-MoE adapter，用于在有限算力下把金融 K 线 Transformer 从统一预测函数扩展为条件化的软专家模型。模型首先使用 PatchTST/Transformer backbone 对输入 K 线窗口 \(X_{i,t}\) 编码：

```text
h_{i,t} = f_\theta(X_{i,t})
```

其中 \(i\) 表示股票，\(t\) 表示预测日期。行业或主题条件 \(c_i\) 被映射为 embedding：

```text
e_i = Embedding(c_i)
```

MoE gate 根据序列表征和行业条件产生专家权重：

```text
g_{i,t} = softmax(G_\phi([h_{i,t}, e_i]) / tau)
```

第 \(k\) 个专家头输出多 horizon 的收益、方向和波动预测：

```text
r_{i,t}^{(k)}, d_{i,t}^{(k)}, v_{i,t}^{(k)} = E_k(h_{i,t})
```

最终输出为 soft mixture：

```text
\hat r_{i,t} = sum_k g_{i,t,k} r_{i,t}^{(k)}
```

P85.8 进一步测试 horizon-specific gate：

```text
g_{i,t,h} = softmax(G_{\phi,h}([h_{i,t}, e_i]) / tau)
\hat r_{i,t,h} = sum_k g_{i,t,h,k} r_{i,t,h}^{(k)}
```

该设计允许 h5/h20/h30 使用不同专家组合。注意这仍然是 soft routing，不是把某个行业硬分配给某个专家。

## 行业条件来源

行业信息来自 `configs/p84_condition_labels.csv`。A 股部分通过 baostock 行业查询获得，ETF 和关注池补充样本通过 `configs/stock_universes.csv` 的 theme/region 兜底。

| 项 | 数量 |
|---|---:|
| 总标签行数 | 5275 |
| A 股行业标签 | 5207 |
| 关注池/ETF/跨市场主题标签 | 68 |
| `industry_l1` 粗行业/主题数 | 24 |

在训练中，行业标签只作为模型输入条件，不使用未来收益信息。我们将其定位为 external metadata，而不是未来泄漏特征。

## 初始化策略

P84/P85 不从零训练大模型，而是从 P60 PatchTST checkpoint 非严格初始化：

```text
P60 shared PatchTST backbone: loaded
P60 single-task output heads: not loaded
MoE condition embeddings / gate / experts: newly trained
```

这使得模型能复用已经学到的 K 线序列表征，同时只新增轻量级的行业条件 embedding、gate 和专家头。

## 训练目标

训练仍沿用 P60 金融排序任务，目标覆盖 h5/h20/h30：

```text
L = L_return + lambda_dir L_direction + lambda_vol L_volatility + lambda_rank L_rank
```

其中 `L_rank` 用于加强同日期横截面排序能力，评价指标以 date-mean RankIC 为主。P85.8 的 `condition_dropout` 在训练期随机将 condition id 替换为 learned dropped-condition token，用于测试 gate 是否过度依赖行业 ID；验证/测试时不做 dropout。

## 消融实验结果

### 粗行业条件优于 full metadata

scale=300、h5/h20/h30、same-seed 协议下，P85 的三 seed 结果显示粗粒度 `industry_l1` 比 full metadata 更稳：

| 分支 | seeds | macro mean | macro std | vs P83 mean | vs P84 mean | 结论 |
|---|---|---:|---:|---:|---:|---|
| `industry_l1 temp=0.7` | 7/42/2026 | 0.129387 | 0.006301 | +0.004458 | +0.003209 | 当前主候选 |
| `full temp=0.7` | 7/42/2026 | 0.126118 | 0.007342 | +0.001188 | -0.000061 | 不主推 |

这个结果支持一个重要发现：金融 metadata injection 不是越多越好。粗行业条件能提供稳定路由信号，而细行业、板块、波动和流动性条件一起输入可能引入噪声。

### P85.8 dropout / horizon gate

P85.8 在 `industry_l1 temp=0.7` 上测试 condition dropout 与 horizon-specific gate：

| 分支 | seed | h5 | h20 | h30 | macro | 判断 |
|---|---:|---:|---:|---:|---:|---|
| baseline `industry_l1` | 7 | 0.108835 | 0.147352 | 0.143561 | 0.133250 | seed7 基准 |
| hgate only | 7 | 0.105829 | 0.143402 | 0.140975 | 0.130069 | 负迁移 |
| hgate only | 42 | 0.107502 | 0.125587 | 0.123393 | 0.118879 | 负迁移 |
| hgate only | 2026 | 0.106142 | 0.128155 | 0.126169 | 0.120155 | 负迁移 |
| condition dropout only | 7 | 0.102589 | 0.142356 | 0.143789 | 0.129578 | 负迁移 |
| condition dropout only | 42 | 0.103082 | 0.133957 | 0.134905 | 0.123981 | seed42 改善但整体不稳 |
| condition dropout only | 2026 | 0.109849 | 0.138109 | 0.137702 | 0.128553 | seed2026 正向但均值低于普通 l1 |
| condition dropout + hgate | 7 | 0.114077 | 0.145922 | 0.139839 | 0.133279 | single-seed 微正 |
| condition dropout + hgate | 42 | 0.104235 | 0.130072 | 0.130690 | 0.121666 | seed42 负迁移 |
| condition dropout + hgate | 2026 | 0.109982 | 0.137256 | 0.140327 | 0.129188 | seed2026 为正但均值低于普通 l1 |

当前结论是：单独 horizon gate 已经三 seed 为负，macro mean=0.123017，相对 P83/P84 mean 均为负，不能主推；单独 condition dropout 在 seed42/2026 上能改善或保持正向，但三 seed mean=0.127371，低于普通 l1 三 seed mean=0.129387，因此也不能主推。二者组合在 seed7/2026 上为正，但 seed42 转负，三 seed mean=0.128044，仍低于普通 `industry_l1` 三 seed mean=0.129387。因此 P85.8 应写成 mixed/负向消融，而不是主贡献。

## Gate / 行业分工审计

为了避免把 MoE 写成不可解释黑盒，我们新增了 gate routing audit：

```text
scripts/build_p85_industry_routing_audit.py
results/metrics/p85_industry_routing_audit.md
demo/p85_industry_moe_routing_heatmap.html
```

该审计按 `industry_l1` 汇总 test split 中每个行业的平均 gate weight、dominant expert、gate spread、top2 gate gap 和 pooled Spearman。这里的 pooled Spearman 只是行业内解释统计，不等同于正式 benchmark 的 date-mean RankIC。

当前可写结论：

```text
The gate remains a high-entropy soft mixture, but different industries show non-identical dominant experts and gate spreads. Therefore, the model is better described as soft industry-aware routing, not hard industry-specialized experts.
```

## 推荐论文 claim

可以写：

```text
We introduce a lightweight industry-aware Transformer-MoE adapter initialized from a financial PatchTST checkpoint. Under the all-A same-date RankIC benchmark, coarse industry-level routing improves over a same-capacity no-condition MoE and is more stable than injecting all metadata fields. Gate audits further show soft, non-identical expert usage across industry groups.
```

不应写：

```text
每个行业都训练了一个独立模型。
每个专家已经对应一个清晰行业。
P85 已经超过 Kronos/TimesFM/Chronos。
condition dropout 或 horizon-specific gate 单独有效。
```

## 当前下一步

1. P86 full-scale 使用普通 `coarse industry_l1 soft MoE`，不要使用 dropout/hgate 作为默认主线。
2. 把 P85.8 写成“复杂门控不一定有效”的消融，说明我们的设计选择经过负结果筛选。
3. 用最终 direction 文件重跑 heatmap，选择 1 张行业-专家路由图进入 PPT/论文。
4. 在 P86 的 1000/3000 scale、多 seed 结果上决定最终论文主表。
