from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd
import torch

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tsfm_finance.data.features import build_financial_features
from tsfm_finance.data.universe import merge_symbol_lists, select_symbols_from_manifest
from tsfm_finance.models.finlite import FinLiteTSMixer


DEFAULT_MODELS = [
    PROJECT_ROOT / "results" / "models" / "finlite_tsmixer_china_ai_extended_stage1_ctx40_seed1_h5.pt",
    PROJECT_ROOT / "results" / "models" / "finlite_tsmixer_china_ai_extended_stage1_ctx20_seed42_h5.pt",
    PROJECT_ROOT / "results" / "models" / "finlite_tsmixer_china_ai_extended_stage1_ctx40_seed3407_h5.pt",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Score the latest cross section with trained FinLite TSMixer models. "
            "The output is a research ranking, not investment advice."
        )
    )
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_china_ai_extended_daily_ohlcv.csv"),
        help="Input OHLCV CSV with symbol/date/open/high/low/close/volume.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=[str(path) for path in DEFAULT_MODELS],
        help="One or more trained FinLite TSMixer checkpoints. Defaults to the current top-3 Stage-1 models.",
    )
    parser.add_argument("--symbols", nargs="+", default=None, help="Optional explicit symbols to score.")
    parser.add_argument("--symbols-file", default=None, help="CSV manifest with symbol/name/region/theme/baskets.")
    parser.add_argument(
        "--universe",
        nargs="+",
        default=["china_ai_tech_core", "china_ai_tech_extended"],
        help="Basket names from the symbols manifest.",
    )
    parser.add_argument("--region", nargs="+", default=None, help="Optional regions from the symbols manifest.")
    parser.add_argument("--theme", nargs="+", default=None, help="Optional themes from the symbols manifest.")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument(
        "--as-of-date",
        default=None,
        help="Score rows on this date. Defaults to the latest date shared by the selected data.",
    )
    parser.add_argument(
        "--allow-stale-days",
        type=int,
        default=0,
        help="Allow scoring symbols whose latest row is up to this many calendar days before as-of date.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "results" / "scores" / "finlite_tsmixer_latest_scores.csv"),
    )
    parser.add_argument("--top-k", type=int, default=8)
    return parser.parse_args()


def resolve_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_symbols(args: argparse.Namespace) -> list[str] | None:
    manifest_symbols: list[str] | None = None
    if args.symbols_file or args.universe or args.region or args.theme:
        manifest_symbols = select_symbols_from_manifest(
            path=args.symbols_file,
            baskets=args.universe,
            regions=args.region,
            themes=args.theme,
        )
    return merge_symbol_lists(manifest_symbols, args.symbols) or None


def load_manifest_info(path: str | None) -> pd.DataFrame:
    manifest_path = Path(path) if path else PROJECT_ROOT / "configs" / "stock_universes.csv"
    if not manifest_path.exists():
        return pd.DataFrame(columns=["symbol", "name", "region", "theme"])
    manifest = pd.read_csv(manifest_path)
    keep = [col for col in ["symbol", "name", "region", "theme"] if col in manifest.columns]
    return manifest[keep].drop_duplicates("symbol")


def normalize_features(frame: pd.DataFrame, feature_columns: list[str], clip: float) -> pd.DataFrame:
    train = frame[frame["split"] == "train"]
    if train.empty:
        raise ValueError("No train rows available for feature normalization.")
    mean = train[feature_columns].mean()
    std = train[feature_columns].std(ddof=0).replace(0, np.nan).fillna(1.0)
    out = frame.copy()
    out[feature_columns] = (out[feature_columns] - mean) / std
    out[feature_columns] = out[feature_columns].clip(lower=-clip, upper=clip)
    return out


def instantiate_model(checkpoint: dict, input_dim: int, device: torch.device) -> FinLiteTSMixer:
    ckpt_args = checkpoint.get("args", {})
    model = FinLiteTSMixer(
        input_dim=input_dim,
        context_length=int(ckpt_args["context_length"]),
        d_model=int(ckpt_args.get("d_model", 64)),
        num_blocks=int(ckpt_args.get("num_blocks", 3)),
        dropout=float(ckpt_args.get("dropout", 0.1)),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model


def latest_contexts(
    features: pd.DataFrame,
    feature_columns: list[str],
    context_length: int,
    as_of: pd.Timestamp,
    allow_stale_days: int,
) -> tuple[np.ndarray, list[dict]]:
    samples: list[np.ndarray] = []
    metadata: list[dict] = []
    min_date = as_of - pd.Timedelta(days=allow_stale_days)

    for symbol, symbol_frame in features.groupby("symbol", sort=False):
        symbol_frame = symbol_frame.sort_values("date")
        usable = symbol_frame[symbol_frame["date"] <= as_of]
        if usable.empty:
            continue
        latest = pd.Timestamp(usable["date"].iloc[-1])
        if latest < min_date:
            continue
        if len(usable) < context_length:
            continue
        context = usable.tail(context_length)
        values = context[feature_columns].to_numpy(dtype=np.float32)
        if not np.isfinite(values).all():
            continue
        samples.append(values)
        metadata.append(
            {
                "symbol": symbol,
                "as_of_date": latest.date().isoformat(),
                "close": float(context["close"].iloc[-1]),
                "volume": float(context["volume"].iloc[-1]),
            }
        )

    if not samples:
        raise ValueError("No valid latest contexts found. Try lowering context length or allowing stale rows.")
    return np.stack(samples), metadata


@torch.no_grad()
def score_model(
    model_path: Path,
    features: pd.DataFrame,
    device: torch.device,
    as_of: pd.Timestamp,
    allow_stale_days: int,
) -> pd.DataFrame:
    checkpoint = torch.load(model_path, map_location=device)
    feature_columns = list(checkpoint["feature_columns"])
    missing = set(feature_columns) - set(features.columns)
    if missing:
        raise ValueError(f"{model_path} feature columns missing from data: {sorted(missing)}")

    ckpt_args = checkpoint.get("args", {})
    context_length = int(ckpt_args["context_length"])
    clip = float(ckpt_args.get("clip_features", 8.0))
    normalized = normalize_features(features, feature_columns, clip=clip)
    x, metadata = latest_contexts(
        normalized,
        feature_columns=feature_columns,
        context_length=context_length,
        as_of=as_of,
        allow_stale_days=allow_stale_days,
    )
    model = instantiate_model(checkpoint, input_dim=len(feature_columns), device=device)
    tensor = torch.from_numpy(x).to(device)
    output = model(tensor)
    pred = output["return"].detach().cpu().numpy()
    direction_prob = torch.sigmoid(output["direction_logit"]).detach().cpu().numpy()

    rows = pd.DataFrame(metadata)
    rows["model"] = ckpt_args.get("model_name", model_path.stem)
    rows["model_path"] = str(model_path)
    rows["context_length"] = context_length
    rows["pred_relative_return_score"] = pred
    rows["direction_prob_head"] = direction_prob
    return rows


def add_cross_sectional_scores(scored: pd.DataFrame) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for _, frame in scored.groupby("model", sort=False):
        frame = frame.copy()
        frame["model_rank"] = frame["pred_relative_return_score"].rank(ascending=False, method="min")
        denom = max(len(frame) - 1, 1)
        frame["model_rank_score"] = 1.0 - (frame["model_rank"] - 1.0) / denom
        frames.append(frame)
    scored = pd.concat(frames, ignore_index=True)

    aggregated = (
        scored.groupby(["symbol", "as_of_date"], as_index=False)
        .agg(
            close=("close", "last"),
            model_count=("model", "nunique"),
            ensemble_rank_score=("model_rank_score", "mean"),
            ensemble_rank_score_std=("model_rank_score", "std"),
            mean_pred_relative_return_score=("pred_relative_return_score", "mean"),
            score_dispersion=("pred_relative_return_score", "std"),
            mean_direction_prob_head=("direction_prob_head", "mean"),
            min_model_rank=("model_rank", "min"),
            max_model_rank=("model_rank", "max"),
        )
    )
    aggregated["rank"] = aggregated["ensemble_rank_score"].rank(ascending=False, method="min").astype(int)
    aggregated["percentile"] = aggregated["ensemble_rank_score"]
    n = len(aggregated)
    top_cut = max(1, int(np.ceil(n * 0.2)))
    bottom_cut = max(1, int(np.ceil(n * 0.2)))
    aggregated["signal_bucket"] = "neutral_watchlist"
    aggregated.loc[aggregated["rank"] <= top_cut, "signal_bucket"] = "top_relative_strength_watchlist"
    aggregated.loc[aggregated["rank"] > n - bottom_cut, "signal_bucket"] = "bottom_relative_strength_watchlist"
    return aggregated.sort_values(["rank", "symbol"]).reset_index(drop=True)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    symbols = resolve_symbols(args)
    ohlcv = pd.read_csv(args.data)
    ohlcv["date"] = pd.to_datetime(ohlcv["date"])
    if symbols is not None:
        ohlcv = ohlcv[ohlcv["symbol"].isin(symbols)].copy()
    if ohlcv.empty:
        raise SystemExit("No OHLCV rows left after applying symbol filters.")

    as_of = pd.Timestamp(args.as_of_date) if args.as_of_date else pd.Timestamp(ohlcv["date"].max())
    features = build_financial_features(
        ohlcv,
        horizons=[1, 5, 20],
        market_symbols=symbols,
        train_end=args.train_end,
        val_end=args.val_end,
    )
    model_frames = [
        score_model(
            model_path=Path(model_path),
            features=features,
            device=device,
            as_of=as_of,
            allow_stale_days=args.allow_stale_days,
        )
        for model_path in args.models
    ]
    scored = pd.concat(model_frames, ignore_index=True)
    aggregated = add_cross_sectional_scores(scored)
    manifest_info = load_manifest_info(args.symbols_file)
    if not manifest_info.empty:
        aggregated = aggregated.merge(manifest_info, on="symbol", how="left")
        front = [col for col in ["rank", "symbol", "name", "theme", "as_of_date", "close"] if col in aggregated.columns]
        aggregated = aggregated[front + [col for col in aggregated.columns if col not in front]]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    aggregated.to_csv(output_path, index=False)

    print(f"Device: {device}")
    print(f"As-of date requested: {as_of.date().isoformat()}")
    print(f"Models: {len(args.models)}")
    print(f"Saved scores: {output_path}")
    show_cols = [
        col
        for col in [
            "rank",
            "symbol",
            "name",
            "theme",
            "as_of_date",
            "close",
            "ensemble_rank_score",
            "mean_pred_relative_return_score",
            "signal_bucket",
            "model_count",
            "min_model_rank",
            "max_model_rank",
        ]
        if col in aggregated.columns
    ]
    print("\nTop watchlist:")
    print(aggregated.head(args.top_k)[show_cols].to_string(index=False))
    print("\nBottom watchlist:")
    print(aggregated.tail(args.top_k)[show_cols].to_string(index=False))
    print(
        "\nInterpretation: scores are cross-sectional relative-strength estimates for the next "
        "5 trading days after the as-of close. They are research signals, not investment advice."
    )


if __name__ == "__main__":
    main()
