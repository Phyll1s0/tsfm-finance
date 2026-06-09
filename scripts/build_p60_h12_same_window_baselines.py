from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build simple same-window h12 baselines for P60 all-A Kronos comparison."
    )
    parser.add_argument(
        "--directions",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p60_all_a_300_kronos_small_h12_n4_directions.csv"),
    )
    parser.add_argument(
        "--ohlcv",
        default=str(PROJECT_ROOT / "data" / "processed" / "baostock_all_a_daily_ohlcv.csv"),
    )
    parser.add_argument("--output-prefix", default="p60_all_a_300_h12_same_window_baselines")
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    return parser.parse_args()


def rank_ic(frame: pd.DataFrame) -> float:
    if frame["true_return"].nunique(dropna=True) < 2 or frame["pred_return"].nunique(dropna=True) < 2:
        return float("nan")
    return float(frame["true_return"].rank().corr(frame["pred_return"].rank()))


def long_short(frame: pd.DataFrame, fraction: float) -> dict[str, float]:
    if frame["pred_return"].nunique(dropna=True) < 2:
        return {
            "side_count": 0,
            "top_mean_true_return": float("nan"),
            "bottom_mean_true_return": float("nan"),
            "long_short_spread": float("nan"),
            "top_positive_rate": float("nan"),
        }
    ordered = frame.sort_values("pred_return", ascending=False)
    side_count = max(1, int(np.floor(len(ordered) * fraction)))
    top = ordered.head(side_count)
    bottom = ordered.tail(side_count)
    return {
        "side_count": side_count,
        "top_mean_true_return": float(top["true_return"].mean()),
        "bottom_mean_true_return": float(bottom["true_return"].mean()),
        "long_short_spread": float(top["true_return"].mean() - bottom["true_return"].mean()),
        "top_positive_rate": float((top["true_return"] > 0).mean()),
    }


def summarize(directions: pd.DataFrame, fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    for (model, target_end), group in directions.groupby(["model", "target_end"], sort=True):
        group = group.dropna(subset=["true_return", "pred_return"]).drop_duplicates("symbol")
        if len(group) < 3:
            continue
        rows.append(
            {
                "model": model,
                "target_end": target_end,
                "asset_count": int(len(group)),
                "rank_ic": rank_ic(group),
                "directional_accuracy": float(
                    (np.sign(group["true_return"]) == np.sign(group["pred_return"])).mean()
                ),
                **long_short(group, fraction),
            }
        )
    by_window = pd.DataFrame(rows)
    if by_window.empty:
        return by_window, pd.DataFrame()

    def ir(values: pd.Series) -> float:
        clean = values.dropna()
        std = clean.std(ddof=1)
        if clean.empty or not np.isfinite(std) or std == 0:
            return float("nan")
        return float(clean.mean() / std)

    summary = (
        by_window.groupby("model", as_index=False)
        .agg(
            window_count=("rank_ic", "size"),
            valid_rank_ic_count=("rank_ic", "count"),
            mean_rank_ic=("rank_ic", "mean"),
            median_rank_ic=("rank_ic", "median"),
            positive_rank_ic_rate=("rank_ic", lambda x: float((x.dropna() > 0).mean()) if len(x.dropna()) else np.nan),
            rank_ic_ir=("rank_ic", ir),
            mean_long_short_spread=("long_short_spread", "mean"),
            mean_directional_accuracy=("directional_accuracy", "mean"),
            mean_asset_count=("asset_count", "mean"),
        )
        .sort_values("mean_rank_ic", ascending=False, na_position="last")
    )
    return by_window, summary


def baseline_scores(close: np.ndarray, idx: int) -> dict[str, float]:
    scores: dict[str, float] = {}
    for lookback in [5, 12, 20, 40]:
        if idx - lookback < 0 or close[idx - lookback] <= 0 or close[idx] <= 0:
            value = float("nan")
        else:
            value = float(np.log(close[idx] / close[idx - lookback]))
        scores[f"past_return_{lookback}"] = value
        scores[f"reversal_{lookback}"] = -value if np.isfinite(value) else float("nan")
    if idx - 20 >= 0:
        returns = np.diff(np.log(np.maximum(close[idx - 20 : idx + 1], 1e-12)))
        vol20 = float(np.sqrt(np.sum(returns**2)))
    else:
        vol20 = float("nan")
    scores["high_vol_20"] = vol20
    scores["low_vol_20"] = -vol20 if np.isfinite(vol20) else float("nan")
    return scores


def write_report(path: Path, summary: pd.DataFrame, by_window: pd.DataFrame, source_directions: Path) -> None:
    lines = [
        "# P60.1 all-A 300 h12 Same-window Baselines",
        "",
        f"Source directions: `{source_directions}`",
        "",
        "This report compares official Kronos h12 predictions with simple same-window K-line rules on the exact same symbols and target_end dates.",
        "",
        "| model | windows | mean RankIC | positive rate | RankIC IR | long-short spread | direction acc. | mean assets |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.to_dict("records"):
        lines.append(
            "| {model} | {windows} | {rankic:.6f} | {pos:.2%} | {ir:.6f} | {spread:.6f} | {acc:.2%} | {assets:.1f} |".format(
                model=row["model"],
                windows=int(row["window_count"]),
                rankic=float(row["mean_rank_ic"]) if pd.notna(row["mean_rank_ic"]) else float("nan"),
                pos=float(row["positive_rank_ic_rate"]) if pd.notna(row["positive_rank_ic_rate"]) else float("nan"),
                ir=float(row["rank_ic_ir"]) if pd.notna(row["rank_ic_ir"]) else float("nan"),
                spread=float(row["mean_long_short_spread"]) if pd.notna(row["mean_long_short_spread"]) else float("nan"),
                acc=float(row["mean_directional_accuracy"]) if pd.notna(row["mean_directional_accuracy"]) else float("nan"),
                assets=float(row["mean_asset_count"]) if pd.notna(row["mean_asset_count"]) else float("nan"),
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- A constant zero-return predictor can be useful for MAE but has undefined RankIC.",
            "- Momentum/reversal baselines are intentionally simple and use only pre-target K-line history.",
            "- If a simple rule beats Kronos, the report should state that official zero-shot Kronos is not automatically optimal for our A-share h12 setting.",
            "",
            "## By-window rows",
            "",
            "| target_end | model | assets | RankIC | long-short spread |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in by_window.sort_values(["target_end", "model"]).to_dict("records"):
        lines.append(
            "| {date} | {model} | {assets} | {rankic:.6f} | {spread:.6f} |".format(
                date=row["target_end"],
                model=row["model"],
                assets=int(row["asset_count"]),
                rankic=float(row["rank_ic"]) if pd.notna(row["rank_ic"]) else float("nan"),
                spread=float(row["long_short_spread"]) if pd.notna(row["long_short_spread"]) else float("nan"),
            )
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = PROJECT_ROOT / "results" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    source = pd.read_csv(args.directions)
    source["context_end"] = pd.to_datetime(source["context_end"])
    source["target_end"] = pd.to_datetime(source["target_end"]).dt.strftime("%Y-%m-%d")
    source["true_return"] = pd.to_numeric(source["true_return"], errors="coerce")
    source["pred_return"] = pd.to_numeric(source["pred_return"], errors="coerce")
    source = source.dropna(subset=["symbol", "context_end", "target_end", "true_return"])

    kronos_rows = source[source["model"].str.contains("Kronos", na=False)].copy()
    base_rows = kronos_rows[["symbol", "window_id", "context_end", "target_end", "true_return"]].drop_duplicates()

    symbols = sorted(base_rows["symbol"].unique())
    raw = pd.read_csv(args.ohlcv, usecols=["symbol", "date", "close"])
    raw = raw[raw["symbol"].isin(symbols)].copy()
    raw["date"] = pd.to_datetime(raw["date"])
    raw["close"] = pd.to_numeric(raw["close"], errors="coerce")

    frames = {
        symbol: frame.sort_values("date").reset_index(drop=True)
        for symbol, frame in raw.dropna(subset=["close"]).groupby("symbol", sort=False)
    }
    generated_rows: list[dict[str, object]] = []
    for row in base_rows.to_dict("records"):
        frame = frames.get(row["symbol"])
        if frame is None:
            continue
        positions = np.flatnonzero(frame["date"].to_numpy() == np.datetime64(row["context_end"]))
        if len(positions) == 0:
            continue
        scores = baseline_scores(frame["close"].to_numpy(dtype=float), int(positions[0]))
        for model, score in scores.items():
            generated_rows.append(
                {
                    "symbol": row["symbol"],
                    "window_id": row["window_id"],
                    "context_end": row["context_end"],
                    "target_end": row["target_end"],
                    "model": model,
                    "true_return": row["true_return"],
                    "pred_return": score,
                }
            )

    comparison = pd.concat(
        [
            kronos_rows[["symbol", "window_id", "context_end", "target_end", "model", "true_return", "pred_return"]],
            pd.DataFrame(generated_rows),
        ],
        ignore_index=True,
    )
    comparison = comparison.dropna(subset=["pred_return"])
    by_window, summary = summarize(comparison, args.long_short_fraction)

    prefix = args.output_prefix
    comparison.to_csv(out_dir / f"{prefix}_directions.csv", index=False)
    by_window.to_csv(out_dir / f"{prefix}_rankic.csv", index=False)
    summary.to_csv(out_dir / f"{prefix}_summary.csv", index=False)
    write_report(out_dir / f"{prefix}_report.md", summary, by_window, Path(args.directions))
    print(summary.to_string(index=False))
    print(f"wrote {out_dir / (prefix + '_report.md')}")


if __name__ == "__main__":
    main()
