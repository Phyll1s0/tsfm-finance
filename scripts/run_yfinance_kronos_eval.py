from __future__ import annotations

import argparse
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_CACHE", str(PROJECT_ROOT / ".cache" / "huggingface" / "transformers"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tsfm_finance.evaluation.metrics import mae, mase, rmse
from tsfm_finance.data.universe import merge_symbol_lists, select_symbols_from_manifest


@dataclass(frozen=True)
class KlineWindow:
    window_id: int
    context: pd.DataFrame
    truth: pd.DataFrame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run official Kronos rolling evaluation on Yahoo Finance OHLCV data."
    )
    parser.add_argument("--data", default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_daily_ohlcv.csv"))
    parser.add_argument("--symbols", nargs="+", default=None)
    parser.add_argument("--symbols-file", default=None, help="CSV manifest with symbol/name/region/theme/baskets.")
    parser.add_argument("--universe", nargs="+", default=None, help="Basket names from the symbols manifest.")
    parser.add_argument("--region", nargs="+", default=None, help="Optional regions from the symbols manifest.")
    parser.add_argument("--theme", nargs="+", default=None, help="Optional themes from the symbols manifest.")
    parser.add_argument(
        "--kronos-repo",
        default=str(PROJECT_ROOT / "external" / "Kronos"),
        help="Path to the official Kronos repository cloned from https://github.com/shiyu-coder/Kronos.",
    )
    parser.add_argument("--model", default="NeoQuasar/Kronos-small")
    parser.add_argument("--tokenizer", default="NeoQuasar/Kronos-Tokenizer-base")
    parser.add_argument("--target", choices=["close", "log_close", "log_return"], default="log_return")
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--prediction-length", type=int, default=5)
    parser.add_argument("--step", type=int, default=20)
    parser.add_argument("--max-windows", type=int, default=4)
    parser.add_argument(
        "--target-start-min",
        default=None,
        help="Optional inclusive lower bound for target_start, e.g. 2024-01-01.",
    )
    parser.add_argument(
        "--target-start-max",
        default=None,
        help="Optional inclusive upper bound for target_start, e.g. 2026-01-01.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-context", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--sample-count", type=int, default=1)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="Optional output filename prefix. Defaults to yfinance_kronos_<target>_h<prediction_length>.",
    )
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
    fallback_symbols = None
    if manifest_symbols is None and args.symbols is None:
        fallback_symbols = ["AAPL", "NVDA", "BTC-USD"]
    symbols = merge_symbol_lists(manifest_symbols, args.symbols, fallback_symbols)
    if not symbols:
        raise SystemExit("No symbols selected.")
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


def iter_kline_windows(
    frame: pd.DataFrame,
    context_length: int,
    prediction_length: int,
    step: int,
    max_windows: int | None = None,
) -> list[KlineWindow]:
    if context_length <= 0:
        raise ValueError("context_length must be positive")
    if prediction_length <= 0:
        raise ValueError("prediction_length must be positive")
    if step <= 0:
        raise ValueError("step must be positive")

    clean = frame.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    last_start = len(clean) - context_length - prediction_length
    if last_start < 0:
        raise ValueError("series is too short for the requested rolling setup")

    windows: list[KlineWindow] = []
    count = 0
    for start in range(0, last_start + 1, step):
        if max_windows is not None and count >= max_windows:
            break
        context = clean.iloc[start : start + context_length].copy()
        truth = clean.iloc[start + context_length : start + context_length + prediction_length].copy()
        windows.append(KlineWindow(window_id=count, context=context, truth=truth))
        count += 1
    return windows


def load_kronos(kronos_repo: Path, model_name: str, tokenizer_name: str, device: str, max_context: int, local_files_only: bool):
    if not kronos_repo.exists():
        raise FileNotFoundError(
            f"Kronos repo not found: {kronos_repo}. Clone it first, for example: "
            f"git clone https://github.com/shiyu-coder/Kronos {kronos_repo}"
        )
    if str(kronos_repo) not in sys.path:
        sys.path.insert(0, str(kronos_repo))

    try:
        from model import Kronos, KronosPredictor, KronosTokenizer
    except ImportError as exc:
        raise ImportError(
            "Could not import Kronos classes from the official repository. "
            "Check --kronos-repo and install the Kronos requirements."
        ) from exc

    load_kwargs = {"local_files_only": True} if local_files_only else {}
    try:
        tokenizer = KronosTokenizer.from_pretrained(tokenizer_name, **load_kwargs)
        model = Kronos.from_pretrained(model_name, **load_kwargs)
    except TypeError:
        if local_files_only:
            raise TypeError(
                "This Kronos version does not accept local_files_only in from_pretrained. "
                "Use local checkpoint paths for --model and --tokenizer, or remove --local-files-only."
            )
        tokenizer = KronosTokenizer.from_pretrained(tokenizer_name)
        model = Kronos.from_pretrained(model_name)

    return KronosPredictor(model, tokenizer, device=device, max_context=max_context)


def prepare_kline_frame(frame: pd.DataFrame) -> pd.DataFrame:
    clean = frame.copy()
    clean["date"] = pd.to_datetime(clean["date"])
    clean = clean.sort_values("date")
    for column in ["open", "high", "low", "close", "volume"]:
        clean[column] = pd.to_numeric(clean[column], errors="coerce")
    if "amount" not in clean.columns:
        clean["amount"] = 0.0
    else:
        clean["amount"] = pd.to_numeric(clean["amount"], errors="coerce").fillna(0.0)
    clean["volume"] = clean["volume"].fillna(0.0)
    return clean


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


def baseline_random_walk_close(context_close: pd.Series, prediction_length: int) -> np.ndarray:
    return np.repeat(float(context_close.iloc[-1]), prediction_length)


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

    data = pd.read_csv(args.data)
    symbols = resolve_symbols(args)
    data = data[data["symbol"].isin(symbols)].copy()
    data = data.sort_values(["symbol", "date"])
    target_start_min = pd.Timestamp(args.target_start_min) if args.target_start_min else None
    target_start_max = pd.Timestamp(args.target_start_max) if args.target_start_max else None

    forecast_rows: list[dict] = []
    metric_rows: list[dict] = []
    direction_rows: list[dict] = []
    first_plot_payload = None

    for symbol, raw_frame in data.groupby("symbol", sort=False):
        frame = prepare_kline_frame(raw_frame)
        selected_windows = 0
        for window in iter_kline_windows(
            frame,
            context_length=args.context_length,
            prediction_length=args.prediction_length,
            step=args.step,
            max_windows=None,
        ):
            target_start = pd.Timestamp(window.truth["date"].iloc[0])
            if target_start_min is not None and target_start < target_start_min:
                continue
            if target_start_max is not None and target_start > target_start_max:
                continue
            if args.max_windows is not None and selected_windows >= args.max_windows:
                break
            selected_windows += 1

            x_df = window.context[["open", "high", "low", "close", "volume", "amount"]].copy()
            x_timestamp = window.context["date"].reset_index(drop=True)
            y_timestamp = window.truth["date"].reset_index(drop=True)
            pred_df = predictor.predict(
                df=x_df,
                x_timestamp=x_timestamp,
                y_timestamp=y_timestamp,
                pred_len=args.prediction_length,
                T=args.temperature,
                top_p=args.top_p,
                sample_count=args.sample_count,
                verbose=False,
            )
            pred_df = pred_df.reset_index(drop=True)

            context_close = window.context["close"].astype(float)
            truth_close = window.truth["close"].astype(float).reset_index(drop=True)
            kronos_close = pred_df["close"].astype(float).reset_index(drop=True)
            baseline_close = baseline_random_walk_close(context_close, args.prediction_length)

            truth_target = target_path_from_close(truth_close, args.target, float(context_close.iloc[-1]))
            kronos_target = target_path_from_close(kronos_close, args.target, float(context_close.iloc[-1]))
            baseline_target = target_path_from_close(baseline_close, args.target, float(context_close.iloc[-1]))

            if first_plot_payload is None:
                first_plot_payload = (
                    symbol,
                    window.context[["date", "close"]].copy(),
                    window.truth[["date", "close"]].copy(),
                    kronos_close.copy(),
                    baseline_close.copy(),
                )

            true_ret = final_log_return(context_close, truth_close)
            for model_name, pred_close, pred_target in [
                (args.model, kronos_close, kronos_target),
                ("random_walk", baseline_close, baseline_target),
            ]:
                pred_ret = final_log_return(context_close, pred_close)
                metric_rows.append(
                    {
                        "symbol": symbol,
                        "window_id": window.window_id,
                        "context_start": window.context["date"].iloc[0],
                        "context_end": window.context["date"].iloc[-1],
                        "target_start": window.truth["date"].iloc[0],
                        "target_end": window.truth["date"].iloc[-1],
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
                        "window_id": window.window_id,
                        "context_start": window.context["date"].iloc[0],
                        "context_end": window.context["date"].iloc[-1],
                        "target_start": window.truth["date"].iloc[0],
                        "target_end": window.truth["date"].iloc[-1],
                        "model": model_name,
                        "true_return": true_ret,
                        "pred_return": pred_ret,
                        "direction_correct": np.sign(true_ret) == np.sign(pred_ret) if pred_ret != 0 else np.nan,
                    }
                )
                for horizon_idx, (timestamp, actual, forecast_value) in enumerate(
                    zip(window.truth["date"], truth_target, pred_target, strict=True),
                    start=1,
                ):
                    forecast_rows.append(
                        {
                            "symbol": symbol,
                            "window_id": window.window_id,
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

    name = args.output_prefix or f"yfinance_kronos_{args.target}_h{args.prediction_length}"
    forecasts_path = forecast_dir / f"{name}_forecasts.csv"
    window_metrics_path = metrics_dir / f"{name}_window_metrics.csv"
    directions_path = metrics_dir / f"{name}_directions.csv"
    summary_path = metrics_dir / f"{name}_summary.csv"
    forecasts.to_csv(forecasts_path, index=False)
    window_metrics.to_csv(window_metrics_path, index=False)
    directions.to_csv(directions_path, index=False)
    summary.to_csv(summary_path, index=False)

    if first_plot_payload is not None:
        symbol, context, truth, kronos_close, baseline_close = first_plot_payload
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(context["date"].iloc[-80:], context["close"].iloc[-80:], label="context", color="#3b4252")
        ax.plot(truth["date"], truth["close"], label="truth", color="#2e7d32")
        ax.plot(truth["date"], kronos_close, label=args.model, color="#1565c0")
        ax.plot(truth["date"], baseline_close, label="random_walk", color="#8d6e63", linestyle="--")
        ax.set_title(f"{symbol} Kronos OHLCV Forecast: First Rolling Window")
        ax.set_xlabel("date")
        ax.set_ylabel("close")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figure_dir / f"{name}_first_window.png", dpi=160)

    print(summary.to_string(index=False))
    print(f"Saved forecasts: {forecasts_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
