from __future__ import annotations

import argparse
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))


DEFAULT_FORECASTS = [
    "ChronosTiny=results/forecasts/monash_bitcoin_chronos_tiny_h30_tail2_forecasts.csv",
    "FinLiteAdaptive=results/forecasts/monash_bitcoin_finlite_adaptive_h30_tail2_forecasts.csv",
]


def parse_forecast_spec(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError("Forecast spec must look like label=path/to/forecasts.csv")
    label, path = raw.split("=", 1)
    label = label.strip()
    if not label:
        raise argparse.ArgumentTypeError("Forecast label must not be empty")
    return label, Path(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P56.5 Chronos-style probabilistic benchmark using non-leaky residual quantile wrappers."
    )
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "monash" / "bitcoin_without_missing_long.csv"),
    )
    parser.add_argument(
        "--forecast",
        action="append",
        type=parse_forecast_spec,
        default=None,
        help="Input point forecasts as label=csv. Repeat to combine runs.",
    )
    parser.add_argument("--benchmark-name", default="monash_bitcoin_all18_h30_tail2_probabilistic")
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--min-previous-residuals", type=int, default=10)
    parser.add_argument("--quantiles", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    parser.add_argument(
        "--output-prefix",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p56_5_chronos_style_probabilistic_benchmark"),
    )
    return parser.parse_args()


def resolve_path(path: Path | str) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def safe_float(value: object) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if np.isfinite(out) else float("nan")


def mae_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    return float(np.mean(np.abs(y_true[valid] - y_pred[valid]))) if valid.any() else float("nan")


def pinball_loss(y_true: np.ndarray, q_pred: np.ndarray, quantile: float) -> np.ndarray:
    diff = y_true - q_pred
    return np.maximum(quantile * diff, (quantile - 1.0) * diff)


def weighted_quantile_loss(y_true: np.ndarray, q_pred: np.ndarray, quantile: float) -> float:
    valid = np.isfinite(y_true) & np.isfinite(q_pred)
    if not valid.any():
        return float("nan")
    y = y_true[valid]
    q = q_pred[valid]
    denom = float(np.sum(np.abs(y)))
    if denom <= 0.0 or not np.isfinite(denom):
        return float("nan")
    return float(2.0 * np.sum(pinball_loss(y, q, quantile)) / denom)


def context_for_target(series: pd.Series, target_start: pd.Timestamp, context_length: int) -> np.ndarray:
    before = series[series.index < target_start]
    if before.empty:
        return np.asarray([], dtype=float)
    return before.iloc[-context_length:].to_numpy(dtype=float)


def context_horizon_residuals(context: np.ndarray, horizon: int) -> np.ndarray:
    values = np.asarray(context, dtype=float).reshape(-1)
    horizon = int(max(horizon, 1))
    if len(values) > horizon + 5:
        return values[horizon:] - values[:-horizon]
    if len(values) > 2:
        return np.diff(values)
    return np.asarray([0.0], dtype=float)


def mase_denominator(context: np.ndarray) -> float:
    values = np.asarray(context, dtype=float).reshape(-1)
    if len(values) <= 1:
        return float("nan")
    denom = float(np.mean(np.abs(np.diff(values))))
    return denom if denom > 0.0 and np.isfinite(denom) else float("nan")


def load_forecasts(specs: list[tuple[str, Path]]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for run_label, raw_path in specs:
        path = resolve_path(raw_path)
        if not path.exists():
            raise SystemExit(f"Missing forecast file: {path}")
        frame = pd.read_csv(path)
        required = {"series_id", "window_id", "model", "timestamp", "horizon", "actual", "forecast"}
        missing = required - set(frame.columns)
        if missing:
            raise SystemExit(f"{path} missing columns: {sorted(missing)}")
        frame = frame[list(required)].copy()
        frame["run_label"] = run_label
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    out["series_id"] = out["series_id"].astype(str)
    out["window_id"] = pd.to_numeric(out["window_id"], errors="coerce").astype(int)
    out["model"] = out["model"].astype(str)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    out["horizon"] = pd.to_numeric(out["horizon"], errors="coerce").astype(int)
    out["actual"] = pd.to_numeric(out["actual"], errors="coerce")
    out["forecast"] = pd.to_numeric(out["forecast"], errors="coerce")
    out = out.dropna(subset=["timestamp", "actual", "forecast"])
    dedupe_cols = ["series_id", "window_id", "model", "timestamp", "horizon", "actual", "forecast"]
    duplicate_mask = out.duplicated(subset=dedupe_cols, keep=False)
    out.loc[duplicate_mask, "run_label"] = "SharedBaseline"
    out = out.drop_duplicates(subset=dedupe_cols, keep="first")
    return out.sort_values(["series_id", "model", "window_id", "horizon", "timestamp"]).reset_index(drop=True)


def load_series(data_path: Path | str) -> dict[str, pd.Series]:
    data = pd.read_csv(resolve_path(data_path))
    required = {"series_id", "timestamp", "value"}
    missing = required - set(data.columns)
    if missing:
        raise SystemExit(f"Monash data missing columns: {sorted(missing)}")
    data["series_id"] = data["series_id"].astype(str)
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True, errors="coerce")
    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    data = data.dropna(subset=["timestamp", "value"]).sort_values(["series_id", "timestamp"])
    return {
        series_id: pd.Series(frame["value"].to_numpy(dtype=float), index=frame["timestamp"], name=series_id)
        for series_id, frame in data.groupby("series_id", sort=False)
    }


def build_quantile_rows(
    forecasts: pd.DataFrame,
    series_map: dict[str, pd.Series],
    quantiles: list[float],
    context_length: int,
    min_previous_residuals: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    residual_memory: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    quantile_rows: list[dict[str, object]] = []
    window_rows: list[dict[str, object]] = []
    group_cols = ["series_id", "model", "window_id"]
    for (series_id, model, window_id), group in forecasts.groupby(group_cols, sort=True):
        group = group.sort_values(["horizon", "timestamp"]).copy()
        series = series_map.get(str(series_id))
        if series is None or group.empty:
            continue
        target_start = pd.to_datetime(group["timestamp"].min(), utc=True)
        context = context_for_target(series, target_start, context_length)
        denom = mase_denominator(context)
        nonnegative = bool(len(context) == 0 or np.nanmin(context) >= 0.0)

        current_residuals_by_horizon: dict[int, list[float]] = defaultdict(list)
        source_counts: dict[str, int] = defaultdict(int)
        for row in group.to_dict("records"):
            horizon = int(row["horizon"])
            actual = float(row["actual"])
            forecast = float(row["forecast"])
            memory_key = (str(series_id), str(model), horizon)
            previous = np.asarray(residual_memory[memory_key], dtype=float)
            if len(previous) >= int(min_previous_residuals):
                residuals = previous
                quantile_source = "previous_window_residuals"
            else:
                residuals = context_horizon_residuals(context, horizon)
                quantile_source = "context_h_step_residuals"
            residuals = residuals[np.isfinite(residuals)]
            if len(residuals) == 0:
                residuals = np.asarray([0.0], dtype=float)
                quantile_source = "zero_fallback"
            source_counts[quantile_source] += 1
            q_values: dict[float, float] = {}
            for quantile in quantiles:
                q_pred = forecast + float(np.quantile(residuals, quantile))
                if nonnegative:
                    q_pred = max(q_pred, 0.0)
                q_values[float(quantile)] = q_pred
                quantile_rows.append(
                    {
                        "series_id": series_id,
                        "window_id": int(window_id),
                        "model": model,
                        "run_label": row["run_label"],
                        "timestamp": row["timestamp"],
                        "horizon": horizon,
                        "actual": actual,
                        "median_forecast": forecast,
                        "quantile": float(quantile),
                        "quantile_forecast": q_pred,
                        "quantile_source": quantile_source,
                    }
                )
            current_residuals_by_horizon[horizon].append(actual - forecast)

        y_true = group["actual"].to_numpy(dtype=float)
        y_pred = group["forecast"].to_numpy(dtype=float)
        window_rows.append(
            {
                "series_id": series_id,
                "window_id": int(window_id),
                "model": model,
                "run_label": group["run_label"].iloc[0],
                "mae": mae_np(y_true, y_pred),
                "mase": mae_np(y_true, y_pred) / denom if denom > 0.0 and np.isfinite(denom) else float("nan"),
                "mase_denominator": denom,
                "point_count": int(len(group)),
                "quantile_source_counts": ";".join(f"{key}:{value}" for key, value in sorted(source_counts.items())),
            }
        )
        for horizon, residuals in current_residuals_by_horizon.items():
            residual_memory[(str(series_id), str(model), int(horizon))].extend(residuals)
    return pd.DataFrame(quantile_rows), pd.DataFrame(window_rows)


def summarize_probabilistic(quantiles: pd.DataFrame, windows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    quantile_levels = sorted(float(q) for q in quantiles["quantile"].dropna().unique())
    wql_rows: list[dict[str, object]] = []
    for (model, quantile), group in quantiles.groupby(["model", "quantile"], sort=True):
        wql_rows.append(
            {
                "model": model,
                "quantile": float(quantile),
                "wql": weighted_quantile_loss(
                    group["actual"].to_numpy(dtype=float),
                    group["quantile_forecast"].to_numpy(dtype=float),
                    float(quantile),
                ),
                "point_count": int(len(group)),
            }
        )
    wql_by_quantile = pd.DataFrame(wql_rows)

    summary_rows: list[dict[str, object]] = []
    random_walk = windows[windows["model"] == "random_walk"][["series_id", "window_id", "mae"]].rename(
        columns={"mae": "random_walk_mae"}
    )
    windows_scaled = windows.merge(random_walk, on=["series_id", "window_id"], how="left")
    windows_scaled["scaled_mae_vs_random_walk"] = windows_scaled["mae"] / windows_scaled["random_walk_mae"]

    for model, q_group in quantiles.groupby("model", sort=True):
        window_group = windows_scaled[windows_scaled["model"] == model]
        q_wql = wql_by_quantile[wql_by_quantile["model"] == model]
        pivot = q_group.pivot_table(
            index=["series_id", "window_id", "model", "timestamp", "horizon"],
            columns="quantile",
            values="quantile_forecast",
            aggfunc="first",
        ).reset_index()
        actual = (
            q_group.groupby(["series_id", "window_id", "model", "timestamp", "horizon"], as_index=False)["actual"]
            .first()
            .rename(columns={"actual": "actual_value"})
        )
        pivot = pivot.merge(actual, on=["series_id", "window_id", "model", "timestamp", "horizon"], how="left")
        y = pivot["actual_value"].to_numpy(dtype=float)
        coverage_80 = float(((y >= pivot[0.1].to_numpy(dtype=float)) & (y <= pivot[0.9].to_numpy(dtype=float))).mean()) if 0.1 in pivot and 0.9 in pivot else float("nan")
        coverage_60 = float(((y >= pivot[0.2].to_numpy(dtype=float)) & (y <= pivot[0.8].to_numpy(dtype=float))).mean()) if 0.2 in pivot and 0.8 in pivot else float("nan")
        median_level = 0.5 if 0.5 in pivot else min(quantile_levels, key=lambda q: abs(q - 0.5))
        median_mae = mae_np(y, pivot[median_level].to_numpy(dtype=float))
        denom = float(np.nanmean(np.abs(y)))
        width_80 = float(np.nanmean(pivot[0.9].to_numpy(dtype=float) - pivot[0.1].to_numpy(dtype=float)) / denom) if 0.1 in pivot and 0.9 in pivot and denom > 0 else float("nan")
        width_60 = float(np.nanmean(pivot[0.8].to_numpy(dtype=float) - pivot[0.2].to_numpy(dtype=float)) / denom) if 0.2 in pivot and 0.8 in pivot and denom > 0 else float("nan")
        summary_rows.append(
            {
                "model": model,
                "mean_wql": float(q_wql["wql"].mean()) if not q_wql.empty else float("nan"),
                "median_quantile_mae": median_mae,
                "mean_window_mase": float(window_group["mase"].mean()),
                "mean_scaled_mae_vs_random_walk": float(window_group["scaled_mae_vs_random_walk"].mean()),
                "coverage_80": coverage_80,
                "coverage_60": coverage_60,
                "mean_interval_width_80_scaled": width_80,
                "mean_interval_width_60_scaled": width_60,
                "series_count": int(q_group["series_id"].nunique()),
                "window_count": int(window_group[["series_id", "window_id"]].drop_duplicates().shape[0]),
                "point_count": int(len(pivot)),
                "quantile_count": int(len(quantile_levels)),
                "quantile_sources": ";".join(
                    f"{key}:{value}" for key, value in sorted(q_group["quantile_source"].value_counts().to_dict().items())
                ),
            }
        )
    summary = pd.DataFrame(summary_rows)
    reference_wql = {
        row["model"]: safe_float(row["mean_wql"])
        for row in summary.to_dict("records")
    }
    random_walk_wql = reference_wql.get("random_walk", float("nan"))
    seasonal_wql = reference_wql.get("seasonal_naive_7", float("nan"))
    if random_walk_wql > 0.0 and np.isfinite(random_walk_wql):
        summary["relative_wql_vs_random_walk"] = summary["mean_wql"] / random_walk_wql
        summary["wql_improvement_vs_random_walk_pct"] = (1.0 - summary["relative_wql_vs_random_walk"]) * 100.0
    else:
        summary["relative_wql_vs_random_walk"] = np.nan
        summary["wql_improvement_vs_random_walk_pct"] = np.nan
    if seasonal_wql > 0.0 and np.isfinite(seasonal_wql):
        summary["relative_wql_vs_seasonal_naive_7"] = summary["mean_wql"] / seasonal_wql
        summary["wql_improvement_vs_seasonal_naive_7_pct"] = (
            1.0 - summary["relative_wql_vs_seasonal_naive_7"]
        ) * 100.0
    else:
        summary["relative_wql_vs_seasonal_naive_7"] = np.nan
        summary["wql_improvement_vs_seasonal_naive_7_pct"] = np.nan
    summary = summary.sort_values(["relative_wql_vs_random_walk", "mean_window_mase", "model"]).reset_index(drop=True)
    return summary, wql_by_quantile


def format_number(value: object) -> str:
    value = safe_float(value)
    if not np.isfinite(value):
        return ""
    if value != 0.0 and (abs(value) >= 1_000_000 or abs(value) < 0.001):
        return f"{value:.4e}"
    return f"{value:.4f}"


def write_report(path: Path, benchmark_name: str, summary: pd.DataFrame, wql_by_quantile: pd.DataFrame) -> None:
    lines = [
        f"# P56.5 Chronos-Style Probabilistic Benchmark: {benchmark_name}",
        "",
        "This report adds Chronos-style probabilistic metrics to the Monash Bitcoin benchmark. Because most saved runs only contain point forecasts, every model receives the same non-leaky residual quantile wrapper: previous-window residuals when available, otherwise context h-step residuals.",
        "",
        "Important caveat: this is not a native Chronos sample-path WQL comparison for Chronos-small/TimesFM. It is a calibrated probabilistic audit over the existing point forecast runs.",
        "",
        "## Summary",
        "",
        "| model | mean WQL | rel WQL vs RW | WQL imp. vs RW | mean window MASE | scaled MAE vs RW | median-q MAE | coverage 80 | width 80 scaled | windows | sources |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary.to_dict("records"):
        lines.append(
            "| {model} | {wql} | {rel_wql} | {imp_wql} | {mase} | {scaled} | {mae} | {cov80} | {width80} | {windows} | {sources} |".format(
                model=row["model"],
                wql=format_number(row["mean_wql"]),
                rel_wql=format_number(row["relative_wql_vs_random_walk"]),
                imp_wql=format_number(row["wql_improvement_vs_random_walk_pct"]),
                mase=format_number(row["mean_window_mase"]),
                scaled=format_number(row["mean_scaled_mae_vs_random_walk"]),
                mae=format_number(row["median_quantile_mae"]),
                cov80=format_number(row["coverage_80"]),
                width80=format_number(row["mean_interval_width_80_scaled"]),
                windows=int(row["window_count"]),
                sources=row["quantile_sources"],
            )
        )
    lines.extend(
        [
            "",
            "## WQL By Quantile",
            "",
            "| model | q | WQL | points |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in wql_by_quantile.sort_values(["model", "quantile"]).to_dict("records"):
        lines.append(
            "| {model} | {q:.1f} | {wql} | {points} |".format(
                model=row["model"],
                q=float(row["quantile"]),
                wql=format_number(row["wql"]),
                points=int(row["point_count"]),
            )
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "- Lower WQL is better for probabilistic forecasting.",
            "- MASE uses the median forecast, matching Chronos-style point evaluation.",
            "- Coverage near the nominal interval is useful, but overly wide intervals can obtain high coverage without being sharp.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    forecast_specs = args.forecast or [parse_forecast_spec(raw) for raw in DEFAULT_FORECASTS]
    forecasts = load_forecasts(forecast_specs)
    series_map = load_series(args.data)
    quantiles, windows = build_quantile_rows(
        forecasts,
        series_map,
        [float(q) for q in args.quantiles],
        int(args.context_length),
        int(args.min_previous_residuals),
    )
    summary, wql_by_quantile = summarize_probabilistic(quantiles, windows)

    output_prefix = resolve_path(args.output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    summary_path = output_prefix.with_name(output_prefix.name + "_summary.csv")
    by_quantile_path = output_prefix.with_name(output_prefix.name + "_wql_by_quantile.csv")
    window_path = output_prefix.with_name(output_prefix.name + "_window_metrics.csv")
    quantile_path = output_prefix.with_name(output_prefix.name + "_quantile_forecasts.csv")
    report_path = output_prefix.with_name(output_prefix.name + "_report.md")
    summary.to_csv(summary_path, index=False)
    wql_by_quantile.to_csv(by_quantile_path, index=False)
    windows.to_csv(window_path, index=False)
    quantiles.to_csv(quantile_path, index=False)
    write_report(report_path, args.benchmark_name, summary, wql_by_quantile)
    print(f"wrote {summary_path}")
    print(f"wrote {by_quantile_path}")
    print(f"wrote {window_path}")
    print(f"wrote {report_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
