# Scripts Index

`scripts/` 保留所有实验脚本的原始运行路径。因为很多脚本之间依赖相对路径，不建议把脚本文件移动到子目录；本文件只做索引。

## Smoke Test

```text
run_submission_smoke.py
```

用于课程提交包的最小可运行检查。

## Data Download and Feature Building

```text
download_baostock_all_a_daily.py
download_yfinance_data.py
download_monash_bitcoin.py
build_p51_all_a_features.py
build_p84_industry_labels.py
build_p87_industry_expert_labels.py
```

## Main Transformer Training

```text
train_p51_financial_patch_transformer.py
launch_p60_patchtst_all_a_300_detached.sh
status_p60_patchtst_all_a_300.sh
launch_p86_transformer_moe_full_detached.sh
status_p86_transformer_moe_full.sh
launch_p87_industry_prior_moe_detached.sh
status_p87_industry_prior_moe.sh
```

`train_p51_financial_patch_transformer.py` 是 P51/P60/P83/P84/P86/P87 共用的核心训练管线。

## Benchmarks and Reports

```text
build_p56_same_date_return_benchmark.py
build_p60_h12_same_window_baselines.py
audit_p60_patchtst_robustness.py
build_p60_qlib_style_investment_simulation.py
build_p86_transformer_moe_comparison_report.py
build_p87_industry_prior_moe_report.py
build_p95_data_scale_effect_report.py
build_p97_moe_economic_industry_audit.py
build_p102_sector_neutral_audit.py
```

## Baselines and Older Exploration

```text
train_finlite_ridge_baseline.py
train_p52_kronos_style_token_lm.py
train_p53_cached_horizon_adapter.py
build_p53_cached_horizon_adapter_multiseed_report.py
run_monash_bitcoin_chronos_eval.py
run_monash_bitcoin_timesfm_eval.py
```

## Demo Builders

```text
build_p84_teacher_demo.py
build_p85_industry_routing_demo.py
build_p87_moe_teacher_demo.py
```

HTML outputs are in `demo/`.
