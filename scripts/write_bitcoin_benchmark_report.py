from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS = PROJECT_ROOT / "results" / "metrics"


def _fmt(value: object, digits: int = 4) -> str:
    if pd.isna(value):
        return ""
    number = float(value)
    if number != 0.0 and (abs(number) >= 1_000_000 or abs(number) < 0.001):
        return f"{number:.4e}"
    return f"{number:.{digits}f}"


def markdown_table(frame: pd.DataFrame, columns: list[str], formats: dict[str, int] | None = None) -> str:
    formats = formats or {}
    display = frame[columns].copy()
    for column in display.columns:
        if pd.api.types.is_numeric_dtype(display[column]):
            display[column] = display[column].map(lambda value, col=column: _fmt(value, formats.get(col, 4)))
        else:
            display[column] = display[column].fillna("").astype(str)
    widths = {column: max(len(column), *(len(value) for value in display[column])) for column in columns}
    lines = [
        "| " + " | ".join(column.ljust(widths[column]) for column in columns) + " |",
        "| " + " | ".join("-" * widths[column] for column in columns) + " |",
    ]
    for _, row in display.iterrows():
        lines.append("| " + " | ".join(str(row[column]).ljust(widths[column]) for column in columns) + " |")
    return "\n".join(lines)


def load_comparison(path: str) -> pd.DataFrame:
    frame = pd.read_csv(METRICS / path)
    keep = [
        "run_label",
        "model",
        "mean_mae",
        "mean_rmse",
        "mean_mase",
        "mean_scaled_mae_vs_random_walk",
        "improvement_vs_random_walk_pct",
        "window_count",
    ]
    return frame[keep].copy()


def btcusd_chronos_kronos() -> pd.DataFrame:
    chronos = pd.read_csv(METRICS / "bitcoin_btcusd_chronos_tiny_log_return_h30_calendar4_summary.csv")
    kronos = pd.read_csv(METRICS / "bitcoin_btcusd_kronos_mini_log_return_h30_calendar4_summary.csv")
    combined = pd.concat([chronos.assign(source="Chronos calendar"), kronos.assign(source="Kronos calendar")])
    combined = combined.drop_duplicates(subset=["model", "mae", "rmse", "mase"], keep="first")
    combined = combined.sort_values("mae").reset_index(drop=True)
    combined["relative_mae_vs_zero_return"] = pd.NA
    zero = combined[combined["model"] == "zero_return"]
    if not zero.empty:
        zero_mae = float(zero.iloc[0]["mae"])
        combined["relative_mae_vs_zero_return"] = combined["mae"].astype(float) / zero_mae
        combined["improvement_vs_zero_return_pct"] = (1.0 - combined["relative_mae_vs_zero_return"]) * 100.0
    else:
        combined["improvement_vs_zero_return_pct"] = pd.NA
    output = METRICS / "bitcoin_btcusd_chronos_kronos_log_return_h30_calendar4_comparison.csv"
    combined.to_csv(output, index=False)
    return combined


def main() -> None:
    all18 = load_comparison("monash_bitcoin_all18_h30_tail2_tsfm_comparison.csv")
    price = load_comparison("monash_bitcoin_price_h30_tail4_tsfm_comparison.csv")
    btcusd = btcusd_chronos_kronos()

    lines = [
        "# Bitcoin Benchmark Rerun",
        "",
        "更新时间：2026-05-29",
        "",
        "## 1. Monash Bitcoin 全 18 序列",
        "",
        "设置：without_missing，context=512，horizon=30，tail windows=2，每条序列 2 个窗口，共 36 个窗口。指标越低越好。",
        "",
        markdown_table(
            all18.head(5),
            [
                "run_label",
                "model",
                "mean_scaled_mae_vs_random_walk",
                "improvement_vs_random_walk_pct",
                "mean_mase",
                "window_count",
            ],
        ),
        "",
        "结论：全 18 序列上 random walk 的 mean scaled MAE 最好；Chronos-tiny 非常接近 random walk；FinLite adaptive 的 median scaled MAE 略好，但 mean 被少数巨大尺度序列拖差。",
        "",
        "## 2. Monash Bitcoin price-only",
        "",
        "设置：只取 price 序列，context=512，horizon=30，tail windows=4。这个口径更接近直觉里的 BTC 价格预测。",
        "",
        markdown_table(
            price.head(5),
            [
                "run_label",
                "model",
                "mean_scaled_mae_vs_random_walk",
                "improvement_vs_random_walk_pct",
                "mean_mae",
                "mean_mase",
                "window_count",
            ],
        ),
        "",
        "结论：price-only 上 FinLite adaptive 的 mean scaled MAE=0.9549，比 random walk 好约 4.51%，比 Chronos-tiny 好约 12.77%。",
        "",
        "## 3. BTC-USD OHLCV：Chronos vs Kronos",
        "",
        "设置：Yahoo Finance BTC-USD，log_return，context=512，horizon=30，target_start 为 2024-01-01、2024-03-31、2024-06-29、2024-09-27。Kronos 使用 OHLCV，Chronos 使用单变量 close/log_return。",
        "",
        markdown_table(
            btcusd,
            [
                "source",
                "model",
                "mae",
                "rmse",
                "mase",
                "directional_accuracy",
                "sample_count",
                "relative_mae_vs_zero_return",
                "improvement_vs_zero_return_pct",
            ],
        ),
        "",
        "结论：在这 4 个 BTC-USD h=30 窗口里，zero/historical-mean return 很强；Chronos-tiny 与 zero_return 几乎持平，方向准确率 75%；Kronos-mini 的 MAE 明显更差，方向准确率 50%。这说明金融专用 K-line 预训练不保证在单资产 BTC h=30 点预测上胜出。",
        "",
        "## 4. TimesFM / TSFM 说明",
        "",
        "本轮远端缓存里有 Chronos 和 Kronos，没有 TimesFM 权重缓存，因此 TimesFM 没有被离线重跑。报告里应把 Chronos 作为本轮已重跑的通用 TSFM baseline；TimesFM 仍作为论文相关工作和后续可补实验。若要严格加入 TimesFM，需要联网下载官方权重并新增同一 rolling/calendar 协议的 runner。",
        "",
        "## 5. 汇报建议",
        "",
        "不要把结论讲成某个模型全面胜出。更稳的表述是：在 Bitcoin 这类强随机游走资产上，通用 TSFM 和金融专用 TSFM 都不稳定超越 naive baseline；我们的轻量自适应方法只在 price-only tail window 上取得小幅优势。这个结果反而支持项目主线：金融预测不能只靠通用 TSFM zero-shot，必须做金融目标、K线结构和评估指标的领域适配。",
        "",
    ]

    output = METRICS / "bitcoin_benchmark_2026-05-29_report.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved report: {output}")


if __name__ == "__main__":
    main()
