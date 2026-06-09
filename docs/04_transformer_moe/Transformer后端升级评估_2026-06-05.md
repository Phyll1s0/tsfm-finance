# Transformer 后端升级评估

更新时间：2026-06-05

## 0. 结论

当前阶段不建议优先安装独立 `flash-attn` 包。原因是：

1. 远端训练环境已经支持 PyTorch native Flash SDP。
2. 我们当前 P51/P52/P53 的有效序列长度很短：
   - P51 Patch Transformer：context=60、patch=5、stride=5，实际 attention token 约 12 + CLS = 13。
   - P52/P53 Token LM / Cached Adapter：token length 约 60。
3. 对 seq=13/60 的当前模型，FlashAttention 不是主要瓶颈；训练耗时更可能来自数据构建、特征拼接、DataLoader、rank loss 和多 seed / 多窗口重复训练。
4. 如果下一步把 context 扩到 240/512，或者做更深的 Transformer，Flash SDP 的收益会明显变大。

因此，当前升级策略应为：

```text
保留 PyTorch native SDPA/Flash SDP
+ 加 attention backend benchmark/status 记录
+ 优先做 long-context Transformer、gradient checkpointing、torch.compile/compile smoke
+ 不急着安装独立 flash-attn，避免构建时间和兼容性风险
```

## 1. 远端环境检查

SSH host: `<ssh-host>`  
项目路径：`<remote-project-dir>`  
实际训练 Python：`.venv-p30/bin/python`

```text
torch: 2.12.0+cu126
cuda: True
cuda version: 12.6
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
compute capability: 8.9
PyTorch scaled_dot_product_attention: True
flash_sdp_enabled: True
mem_efficient_sdp_enabled: True
math_sdp_enabled: True
is_flash_attention_available: True
flash_attn package: not installed
```

注意：裸 `python` 和 `uv run python` 当前不是训练环境，可能拿不到 CUDA torch。后续远端训练/检测应继续使用 `.venv-p30/bin/python` 或修正 uv venv 绑定。

## 2. Microbenchmark 结果

测试方式：在 RTX 4060 上用 `nn.TransformerEncoderLayer`，AMP autocast，与当前训练接近；比较默认 PyTorch SDP、math-only、flash-preferred。

| case | seq | batch | d_model | layers | causal | default ms/iter | math ms/iter | flash-pref ms/iter | default vs math | peak mem default | peak mem math |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| P51 patch current | 13 | 512 | 64 | 2 | no | 4.609 | 3.366 | 3.737 | 0.73x | 82.0 MiB | 72.4 MiB |
| P52/P53 token current | 60 | 512 | 96 | 2 | no | 12.971 | 18.372 | 13.382 | 1.42x | 292.7 MiB | 382.5 MiB |
| P52 causal current | 60 | 256 | 64 | 2 | yes | 4.477 | 5.791 | 4.400 | 1.29x | 111.6 MiB | 158.5 MiB |
| long context candidate | 240 | 256 | 128 | 4 | no | 72.087 | 157.483 | 70.854 | 2.18x | 1297.2 MiB | 2781.1 MiB |
| very long context candidate | 512 | 128 | 128 | 4 | no | 80.167 | 267.929 | 82.605 | 3.34x | 1375.7 MiB | 4857.3 MiB |

## 3. 怎么解释这些结果

### 当前 seq=13 的 P51

P51 patch 后 token 只有 13 个，attention 矩阵非常小。这里 FlashAttention 没有优势，甚至默认后端比 math-only 慢一些。这很正常，因为小矩阵上 kernel 启动/调度开销可能超过节省下来的 attention 计算。

### 当前 seq=60 的 P52/P53

PyTorch 默认 SDPA 已经有效，约比 math-only 快 1.3 到 1.4 倍，显存也更低。也就是说我们已经吃到了 native flash/efficient attention 的一部分收益。

### 长 context 240/512

seq=240/512 时默认/flash-pref 明显优于 math-only：

```text
seq=240: speed +2.18x，显存 1297 MiB vs 2781 MiB
seq=512: speed +3.34x，显存 1376 MiB vs 4857 MiB
```

这说明 FlashAttention 对未来长 context 有意义，但它不是当前短 context 模型最优先的性能瓶颈。

## 4. 下一步建议

### P57.1 Attention Backend Guard

在训练脚本启动时打印：

```text
torch version
cuda version
device name
flash_sdp_enabled
mem_efficient_sdp_enabled
math_sdp_enabled
is_flash_attention_available
```

目的：防止以后误用 CPU torch 或普通 `uv run python`。

### P57.2 Long-context P51/P53 Pilot

做一个真正需要 flash 的实验：

| model | context | patch | effective seq | 目的 |
|---|---:|---:|---:|---|
| P51-long | 240 | 5 | 48 + CLS | 看更长 K线记忆是否提升 h20/h30 |
| P51-long | 512 | 8/16 | 32-64 + CLS | 在不爆显存下测试长周期结构 |
| P53-long-token | 120/240 | token sequence | 120/240 | 看 token adapter 是否能吸收更长 regime |

### P57.4 P51 Long-context Pilot 结果

已在 SSH 完成：

```text
prefix: p57_p51_all_a_300_longctx240_patch5_no_ce_cuda_pilot
universe: all-A 300
context: 240
patch: 5
effective seq: 48 + CLS
d_model: 128
layers: 4
CE: 0.0
backend: torch 2.12.0+cu126, Flash SDP available
```

结果：

| model | context | patch | h5 test RankIC | h20 test RankIC | h30 test RankIC |
|---|---:|---:|---:|---:|---:|
| P51 no-CE baseline | 60 | 5 | 0.098550 | 0.121694 | 0.126207 |
| P57 long-context pilot | 240 | 5 | 0.048918 | 0.060239 | 0.063631 |

结论：long-context 工程链路成功，但直接把日线窗口从 60 拉到 240 是负结果，h5/h20/h30 基本下降到约一半。更长历史可能带来跨 regime 噪声，下一步应改成 multi-resolution 或 recency-gated 结构，而不是直接跑 context=512 大模型。

### P57.5 P53 Long-token Adapter Pilot 结果

已在 SSH 完成：

```text
cache_prefix: p57_p53_all_a_300_longtoken_ctx120_token_cache_pilot
adapter_prefix: p57_p53_all_a_300_longtoken_ctx120_cached_adapter_pilot
universe: all-A 300
tokenizer: p53_all_a_300_horizon_aware_return_tokenizer_smoke_cuda
context: 120
window_length: 151
train/val/test samples: 120000 / 30000 / 30000
backend: torch 2.12.0+cu126, Flash SDP available
```

token cache 质量：

| split | samples | window | s1 used | s2 used | return NaN rate |
|---|---:|---:|---:|---:|---:|
| train | 120000 | 151 | 63 | 101 | 0.000000 |
| val | 30000 | 151 | 62 | 100 | 0.000000 |
| test | 30000 | 151 | 62 | 98 | 0.000000 |

结果：

| model | context | h5 test RankIC | h20 test RankIC | h30 test RankIC | weighted |
|---|---:|---:|---:|---:|---:|
| P53 cached adapter baseline | 60 | 0.067748 | 0.064642 | 0.071511 | 0.066711 |
| P57 P53 long-token pilot | 120 | 0.033511 | 0.048257 | 0.054753 | 0.048560 |

训练日志显示 best_epoch=1，后续 epoch 的 validation weighted RankIC 从 0.054035 降到 0.049977、0.036071、0.044967、0.045277、0.046233。结论与 P57.4 一致：更长历史直接输入并不提升 all-A 日频排序，反而会引入跨 regime 噪声。P53 token adapter 能处理更长 token 序列，但不代表应该无条件使用更长序列。

因此 P57 的下一步不应继续跑 context=240/512，而应改成：

```text
short context alpha backbone
+ long context regime summary
+ validation-selected low-weight / recency gate
```

也就是让长历史只提供市场状态背景，不直接覆盖近端排序 alpha。

### P57.7 Multi-resolution Gate 初步结果

已在 SSH 完成 `p57_multires_context_gate`：

```text
short adapter: P53 context=60
long adapter: P57.5 P53 context=120
selection: validation-only blend/gate search
selected: gate_high_disagreement_q0.60_a0.50
```

| candidate | validation weighted | test weighted | h5 test | h20 test | h30 test |
|---|---:|---:|---:|---:|---:|
| short_only | 0.058386 | 0.066711 | 0.067748 | 0.064642 | 0.071511 |
| long_only |  | 0.048561 | 0.033511 | 0.048257 | 0.054755 |
| val-selected gate | 0.067981 | 0.066478 | 0.060314 | 0.066606 | 0.071325 |
| test diagnostic blend_w0.50 | 0.062554 | 0.071359 | 0.066843 | 0.070173 | 0.076814 |

结论要谨慎：验证集选择的 gate 在 test 上没有超过 short_only，说明当前 gate 不能作为主结果；但 test 诊断里低权重/中权重 blend 有正信号。更大的问题是 validation overlap 只有 31,780 行，mean assets/date=16.42，而 test overlap 是 120,000 行，mean assets/date=54.35，说明 validation 的 short/long token cache 没有严格同样本对齐。因此 P57.8 的下一步是生成 common/full validation cache，冻结 validation 选择后再测 common test。

### P57.8 Common-val/full-cache 严格结果

P57.8 修复 P57.7 的验证集样本不对齐问题，重新生成：

- short context=60 full-val cache：136,593 samples
- long context=120 full-val cache：133,621 samples
- long context=120 full-test cache：165,445 samples
- short context=60 full-test cache：复用 P56b full-test cache

overlap：

| split | merged rows | dates | mean assets/date |
|---|---:|---:|---:|
| val | 534,484 | 484 | 276.08 |
| test | 661,780 | 552 | 299.72 |

validation 选择 `gate_high_disagreement_q0.20_a0.50`，冻结到 test：

| model | test weighted | h1 | h5 | h20 | h30 |
|---|---:|---:|---:|---:|---:|
| short_only | 0.065522 | 0.025780 | 0.060073 | 0.063562 | 0.072155 |
| long_only | 0.046014 | 0.018299 | 0.039889 | 0.045189 | 0.050671 |
| val-selected gate | 0.070192 | 0.027866 | 0.062226 | 0.069148 | 0.076854 |

这个结果说明：长上下文直接做横截面排序仍然失败，但长上下文和短上下文分歧较高时，允许长上下文以 residual 形式参与，能够提升完整 common test 的 RankIC。项目叙事应从“更长 context 更强”改成“短窗口负责近端 alpha，长窗口负责 regime-aware residual gate”。

### P58.1 Horizon-specific Gate

P58.1 不重新训练 backbone，而是在 P57.8 的候选表上按 horizon 分别做 validation selection：

| horizon | selected candidate | val RankIC | test RankIC |
|---:|---|---:|---:|
| h1 | blend_w0.35 | 0.026190 | 0.029509 |
| h5 | gate_high_disagreement_q0.20_a0.25 | 0.049267 | 0.063604 |
| h20 | blend_w0.35 | 0.071807 | 0.069442 |
| h30 | gate_high_disagreement_q0.20_a0.50 | 0.088091 | 0.076854 |

| model | test weighted | h1 | h5 | h20 | h30 |
|---|---:|---:|---:|---:|---:|
| short_only | 0.065522 | 0.025780 | 0.060073 | 0.063562 | 0.072155 |
| P57.8 global gate | 0.070192 | 0.027866 | 0.062226 | 0.069148 | 0.076854 |
| P58.1 horizon-specific gate | 0.070514 | 0.029509 | 0.063604 | 0.069442 | 0.076854 |

结论：horizon-specific gate 只带来小幅提升，但方向是正的。它为下一步 learnable horizon-aware gate 提供了动机：不同 horizon 对长上下文 residual 的信任程度不一样，不能只用一个全局权重。

### P58.2 Rolling Slice Audit

P58.2 对 P58.1 做半年度切片审计：

| slice | best model | best weighted | P58.1 weighted | short_only weighted | long_only weighted |
|---|---|---:|---:|---:|---:|
| 2024H1 | P58.1 horizon gate | 0.097000 | 0.097000 | 0.090275 | 0.070269 |
| 2024H2 | long_only | 0.057586 | 0.040044 | 0.014616 | 0.057586 |
| 2025H1 | short_only | 0.095696 | 0.094207 | 0.095696 | 0.028702 |
| 2025H2 | P58.1 horizon gate | 0.061317 | 0.061317 | 0.060737 | 0.039957 |
| 2026H1 | short_only | 0.073581 | 0.057031 | 0.073581 | 0.023694 |

结论：P58.1 的 all-test 提升不是虚假的，但不是跨 regime 稳定胜出。尤其 2026H1 short_only 显著更强，说明固定 gate 在近期会拖累 h20/h30。下一步 P58.3 应转为 guarded/learnable gate：当 regime 不适合 long-context residual 时自动回退到 short-only。

### P58.3 Guarded Gate

P58.3 做 validation-only guard search。选中：

```text
guard_global_gate_std_delta_high_q0.20
```

含义：当 short/long residual 的日期内标准差处于较高分歧 regime 时启用 P57.8 global gate，否则退回 short-only。

| model | test weighted | h1 | h5 | h20 | h30 |
|---|---:|---:|---:|---:|---:|
| horizon_gate | 0.070514 | 0.029509 | 0.063604 | 0.069442 | 0.076854 |
| global_gate | 0.070192 | 0.027866 | 0.062226 | 0.069148 | 0.076854 |
| guarded gate | 0.069596 | 0.027168 | 0.062674 | 0.068439 | 0.076149 |
| short_only | 0.065522 | 0.025780 | 0.060073 | 0.063562 | 0.072155 |

P58.3 没有解决核心问题：2026H1 仍然是 short_only 最强，guarded gate weighted=0.056449，而 short_only=0.073581。因此 P58.3 只能作为 guardrail 消融，不能作为部署模型。

### P58.4 Same-date Benchmark Position

P58 rows 已加入 `results/metrics/p56_same_date_return_benchmark_report.md`。位置如下：

| horizon | P58.1 horizon gate | P53 single short | P53 full multi-seed | Ridge/P51 best |
|---:|---:|---:|---:|---:|
| h5 | 0.063604 | 0.060073 | 0.067735 | Ridge 0.099169 |
| h20 | 0.069442 | 0.063562 | 0.079889 | P51 0.121893 |
| h30 | 0.076854 | 0.072155 | 0.088785 | P51 0.126279 |

结论：multi-resolution gate 是 P53 单模型增强，不是当前全项目最强模型。答辩中应强调它的科学价值：证明“长上下文直接预测失败，但作为 residual/regime 信号可以增强短上下文模型”，并如实说明它距离 P51/Ridge 主 benchmark 仍有差距。

### P58.5 Demo / Report Upgrade

已新增 `demo/p58_multiresolution_gate_demo.html`，并把 `demo/index.html` 默认入口切到该页面。demo 展示：

1. P58.1 / P57.8 / P58.3 / short_only / long_only 的 weighted RankIC 对照。
2. short context alpha、long context regime、residual gate、horizon adapter 四层机制。
3. 2024H1 到 2026H1 的半年度稳定性切片，明确标出 2026H1 失败边界。
4. P56 same-date benchmark 位置：P58 改善 P53 single，但低于 P53 multi-seed、Ridge 和 P51。

### P59 Rolling Context Selector

P59 进一步做 actual-style rolling 专家选择：不重新训练 Transformer，只在 P58 的逐日期 RankIC 上选择 short_only、long_only、global_gate、horizon_gate、guarded_gate。选择器只使用过去已经揭晓的日期，并按 horizon 做 embargo，避免 h20/h30 标签窗口重叠污染。

| policy | weighted | h1 | h5 | h20 | h30 |
|---|---:|---:|---:|---:|---:|
| static horizon_gate | 0.070514 | 0.029509 | 0.063604 | 0.069442 | 0.076854 |
| best rolling selector | 0.068486 | 0.023646 | 0.057515 | 0.065525 | 0.077533 |

P59 overall 没有超过 P58.1，因此不能替代固定 validation-selected gate。但它在 2026H1 把 weighted RankIC 从 static horizon_gate 的 0.057031 提升到 0.071606，说明 rolling selector 可以作为“近期 regime 失效修复器”。下一步如果继续做 meta-gate，应围绕减少切片失败和控制切换成本，而不是只追求全测试平均。

### P57.6 Gradient Checkpointing

如果 context 扩大后显存吃紧，再给 `TransformerEncoder` 加 checkpointing，而不是先装 `flash-attn`。

### P57.6 torch.compile Smoke

对 P51/P53 做小规模 `torch.compile` smoke。它可能改善前向/反向图融合，但也可能因为动态 DataLoader/date batch 和 Python rank loss 收益不明显。只做 smoke，不作为默认。

## 5. 课程报告表述

```text
我们检查了 Transformer 训练后端。远端 RTX 4060 + PyTorch 2.12 已支持 native Flash SDP。
由于当前金融 Transformer 的序列长度只有 13 到 60，FlashAttention 不是主要瓶颈；
microbenchmark 显示 seq=60 时默认 SDPA 已比 math-only 快约 1.3-1.4 倍，
而 seq=240/512 时可提升到约 2-3 倍并显著省显存。
因此本项目把 FlashAttention 作为 long-context 扩展的工程前提，
而不是当前短序列模型的主要创新点。
```
