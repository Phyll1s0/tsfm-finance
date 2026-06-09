from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_CACHE", str(PROJECT_ROOT / ".cache" / "huggingface" / "transformers"))

import numpy as np
import pandas as pd

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tsfm_finance.evaluation.metrics import mae, mase, rmse
from tsfm_finance.models.baselines import zero_forecast
from tsfm_finance.data.universe import merge_symbol_lists, select_symbols_from_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run calendar-aligned Kronos evaluation for cross-sectional RankIC."
    )
    parser.add_argument("--data", default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_daily_ohlcv.csv"))
    parser.add_argument("--symbols", nargs="+", default=None)
    parser.add_argument("--symbols-file", default=None, help="CSV manifest with symbol/name/region/theme/baskets.")
    parser.add_argument("--universe", nargs="+", default=None, help="Basket names from the symbols manifest.")
    parser.add_argument("--region", nargs="+", default=None, help="Optional regions from the symbols manifest.")
    parser.add_argument("--theme", nargs="+", default=None, help="Optional themes from the symbols manifest.")
    parser.add_argument("--kronos-repo", default=str(PROJECT_ROOT / "external" / "Kronos"))
    parser.add_argument("--model", default="NeoQuasar/Kronos-mini")
    parser.add_argument("--tokenizer", default="NeoQuasar/Kronos-Tokenizer-2k")
    parser.add_argument("--target", choices=["close", "log_close", "log_return"], default="log_return")
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--prediction-length", type=int, default=5)
    parser.add_argument("--target-start-min", default="2024-01-01")
    parser.add_argument("--target-start-max", default=None)
    parser.add_argument("--calendar-step", type=int, default=40)
    parser.add_argument("--max-dates", type=int, default=4)
    parser.add_argument("--min-assets", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-context", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--sample-count", type=int, default=1)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-prefix", default="yfinance_kronos_calendar_h5")
    return parser.parse_args()


def resolve_symbols(args: argparse.Namespace) -> list[str]:
    manifest_symbols: list[str] | None = None
    if args.symbols_file or args.universe or args.region or args.theme:
        manifest_symbols = select_symbols_from_manifest(
            path=args.symbols_file,
            baskets=args.universe,
            regions=args.region,
            themes=args.theme,
        )
    symbols = merge_symbol_lists(manifest_symbols, args.symbols)
    if not symbols:
        raise SystemExit("No symbols selected. Pass --symbols or --universe.")
    return symbols


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_kronos(
    kronos_repo: Path,
    model_name: str,
    tokenizer_name: str,
    device: str,
    max_context: int,
    local_files_only: bool,
):
    if not kronos_repo.exists():
        raise FileNotFoundError(f"Kronos repo not found: {kronos_repo}")
    if str(kronos_repo) not in sys.path:
        sys.path.insert(0, str(kronos_repo))

    from model import Kronos, KronosPredictor, KronosTokenizer

    load_kwargs = {"local_files_only": True} if local_files_only else {}
    try:
        tokenizer = KronosTokenizer.from_pretrained(tokenizer_name, **load_kwargs)
        model = Kronos.from_pretrained(model_name, **load_kwargs)
    except TypeError:
        if local_files_only:
            raise
        tokenizer = KronosTokenizer.from_pretrained(tokenizer_name)
        model = Kronos.from_pretrained(model_name)

    return KronosPredictor(model, tokenizer, device=device, max_context=max_context)


def prepare_kline_frame(frame: pd.DataFrame) -> pd.DataFrame:
    clean = frame.copy()
    clean["date"] = pd.to_datetime(clean["date"])
    clean = clean.sort_values("date").reset_index(drop=True)
    for column in ["open", "high", "low", "close", "volume"]:
        clean[column] = pd.to_numeric(clean[column], errors="coerce")
    if "amount" not in clean.columns:
        clean["amount"] = 0.0
    else:
        clean["amount"] = pd.to_numeric(clean["amount"], errors="coerce").fillna(0.0)
    clean["volume"] = clean["volume"].fillna(0.0)
    return clean.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)


def target_path_from_close(close_values: pd.Series | np.ndarray, target: str, context_last_close: float) -> np.ndarray:
    close = np.asarray(close_values, dtype=float)
    if target == "close":
        return close
    if target == "log_close":
        return np.log(close)
    previous = np.concatenate([[context_last_close], close[:-1]])
    return np.log(close / previous)


def final_log_return(context_close: pd.Series, forecast_close: pd.Series | np.ndarray) -> float:
    close = np.asarray(forecast_close, dtype=float)
    return float(np.log(close[-1] / float(context_close.iloc[-1])))


def select_calendar_dates(
    frames: dict[str, pd.DataFrame],
    start_min: str,
    start_max: str | None,
    context_length: int,
    prediction_length: int,
    calendar_step: int,
    max_dates: int,
    min_assets: int,
) -> list[pd.Timestamp]:
    all_dates = sorted(set().union(*(set(frame["date"]) for frame in frames.values())))
    start_min_ts = pd.Timestamp(start_min)
    start_max_ts = pd.Timestamp(start_max) if start_max else None
    candidate_dates = [
        date for date in all_dates if date >= start_min_ts and (start_max_ts is None or date <= start_max_ts)
    ]
    selected: list[pd.Timestamp] = []
    for date in candidate_dates[::calendar_step]:
        asset_count = 0
        for frame in frames.values():
            positions = np.flatnonzero(frame["date"].to_numpy() == date)
            if len(positions) == 0:
                continue
            idx = int(positions[0])
            if idx >= context_length and idx + prediction_length <= len(frame):
                asset_count += 1
        if asset_count >= min_assets:
            selected.append(date)
            if len(selected) >= max_dates:
                break
    return selected


def main() -> None:
    args = parse_args()
    set_random_seed(args.seed)

    forecast_dir = PROJECT_ROOT / "results" / "forecasts"
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figure_dir = PROJECT_ROOT / "results" / "figures"
    forecast_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    predictor = load_kronos(
        kronos_repo=Path(args.kronos_repo),
        model_name=args.model,
        tokenizer_name=args.tokenizer,
        device=args.device,
        max_context=args.max_context,
        local_files_only=args.local_files_only,
    )

    raw = pd.read_csv(args.data)
    symbols = resolve_symbols(args)
    raw = raw[raw["symbol"].isin(symbols)].copy()
    frames = {
        symbol: prepare_kline_frame(frame)
        for symbol, frame in raw.groupby("symbol", sort=False)
        if not frame.empty
    }
    calendar_dates = select_calendar_dates(
        frames,
        start_min=args.target_start_min,
        start_max=args.target_start_max,
        context_length=args.context_length,
        prediction_length=args.prediction_length,
        calendar_step=args.calendar_step,
        max_dates=args.max_dates,
        min_assets=args.min_assets,
    )
    if not calendar_dates:
        raise SystemExit("No calendar-aligned windows found for the requested settings.")

    forecast_rows: list[dict] = []
    metric_rows: list[dict] = []
    direction_rows: list[dict] = []
    first_plot_payload = None

    for window_id, target_start in enumerate(calendar_dates):
        for symbol, frame in frames.items():
            positions = np.flatnonzero(frame["date"].to_numpy() == target_start)
            if len(positions) == 0:
                continue
            idx = int(positions[0])
            if idx < args.context_length or idx + args.prediction_length > len(frame):
                continue

            context = frame.iloc[idx - args.context_length : idx].copy()
            truth = frame.iloc[idx : idx + args.prediction_length].copy()
            x_df = context[["open", "high", "low", "close", "volume", "amount"]].copy()
            pred_df = predictor.predict(
                df=x_df,
                x_timestamp=context["date"].reset_index(drop=True),
                y_timestamp=truth["date"].reset_index(drop=True),
                pred_len=args.prediction_length,
                T=args.temperature,
                top_p=args.top_p,
                sample_count=args.sample_count,
                verbose=False,
            ).reset_index(drop=True)

            context_close = context["close"].astype(float)
            truth_close = truth["close"].astype(float).reset_index(drop=True)
            kronos_close = pred_df["close"].astype(float).reset_index(drop=True)
            zero_target = zero_forecast(args.prediction_length)
            truth_target = target_path_from_close(truth_close, args.target, float(context_close.iloc[-1]))
            kronos_target = target_path_from_close(kronos_close, args.target, float(context_close.iloc[-1]))

            if first_plot_payload is None:
                first_plot_payload = (
                    symbol,
                    context[["date", "close"]].copy(),
                    truth[["date", "close"]].copy(),
                    kronos_close.copy(),
                )

            true_ret = final_log_return(context_close, truth_close)
            pred_ret = final_log_return(context_close, kronos_close)
            for model_name, pred_target, model_pred_ret in [
                (args.model, kronos_target, pred_ret),
                ("zero_return", zero_target, 0.0),
            ]:
                metric_rows.append(
                    {
                        "symbol": symbol,
                        "window_id": window_id,
                        "context_start": context["date"].iloc[0],
                        "context_end": context["date"].iloc[-1],
                        "target_start": truth["date"].iloc[0],
                        "target_end": truth["date"].iloc[-1],
                        "model": model_name,
                        "mae": mae(truth_target, pred_target),
                        "rmse": rmse(truth_target, pred_target),
                        "mase": mase(
                            truth_target,
                            pred_target,
                            target_path_from_close(context_close, args.target, float(context_close.iloc[0])),
                        ),
                    }
                )
                direction_rows.append(
                    {
                        "symbol": symbol,
                        "window_id": window_id,
                        "context_start": context["date"].iloc[0],
                        "context_end": context["date"].iloc[-1],
                        "target_start": truth["date"].iloc[0],
                        "target_end": truth["date"].iloc[-1],
                        "model": model_name,
                        "true_return": true_ret,
                        "pred_return": model_pred_ret,
                        "direction_correct": np.sign(true_ret) == np.sign(model_pred_ret)
                        if model_pred_ret != 0
                        else np.nan,
                    }
                )

                for horizon_idx, (timestamp, actual, forecast_value) in enumerate(
                    zip(truth["date"], truth_target, pred_target, strict=True),
                    start=1,
                ):
                    forecast_rows.append(
                        {
                            "symbol": symbol,
                            "window_id": window_id,
                            "model": model_name,
                            "timestamp": timestamp,
                            "horizon": horizon_idx,
                            "actual": actual,
                            "forecast": forecast_value,
                        }
                    )

    forecasts = pd.DataFrame(forecast_rows)
    window_metrics = pd.DataFrame(metric_rows)
    directions = pd.DataFrame(direction_rows)
    directions["direction_correct_numeric"] = directions["direction_correct"].map({True: 1.0, False: 0.0})
    metric_summary = (
        window_metrics.groupby("model", as_index=False)[["mae", "rmse", "mase"]]
        .mean()
        .sort_values("mae")
    )
    direction_summary = (
        directions.groupby("model", as_index=False)
        .agg(
            directional_accuracy=("direction_correct_numeric", "mean"),
            sample_count=("direction_correct_numeric", "count"),
            avg_true_return=("true_return", "mean"),
            avg_pred_return=("pred_return", "mean"),
        )
    )
    summary = metric_summary.merge(direction_summary, on="model", how="left")

    prefix = args.output_prefix
    forecasts_path = forecast_dir / f"{prefix}_forecasts.csv"
    window_metrics_path = metrics_dir / f"{prefix}_window_metrics.csv"
    directions_path = metrics_dir / f"{prefix}_directions.csv"
    summary_path = metrics_dir / f"{prefix}_summary.csv"
    forecasts.to_csv(forecasts_path, index=False)
    window_metrics.to_csv(window_metrics_path, index=False)
    directions.to_csv(directions_path, index=False)
    summary.to_csv(summary_path, index=False)

    calendar_path = metrics_dir / f"{prefix}_calendar_dates.csv"
    pd.DataFrame({"window_id": range(len(calendar_dates)), "target_start": calendar_dates}).to_csv(
        calendar_path, index=False
    )

    if first_plot_payload is not None:
        symbol, context, truth, kronos_close = first_plot_payload
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib is not installed; skipping first-window forecast plot.")
        else:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(context["date"].iloc[-80:], context["close"].iloc[-80:], label="context", color="#3b4252")
            ax.plot(truth["date"], truth["close"], label="truth", color="#2e7d32")
            ax.plot(truth["date"], kronos_close, label=args.model, color="#1565c0")
            ax.set_title(f"{symbol} Calendar-aligned Kronos Forecast")
            ax.set_xlabel("date")
            ax.set_ylabel("close")
            ax.legend()
            fig.tight_layout()
            fig.savefig(figure_dir / f"{prefix}_first_window.png", dpi=160)

    print(f"Calendar dates: {[str(date.date()) for date in calendar_dates]}")
    print(summary.to_string(index=False))
    print(f"Saved summary: {summary_path}")
    print(f"Saved directions: {directions_path}")


if __name__ == "__main__":
    main()
