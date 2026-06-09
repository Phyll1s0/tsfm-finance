from __future__ import annotations

import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from train_p52_kronos_style_token_lm import TIME_COLUMNS, load_ohlcv
from train_p53_cached_horizon_adapter import CachedHorizonAdapter
from train_p53_learned_kline_tokenizer import FEATURE_COLUMNS
from train_p53_learned_token_lm import load_learned_tokenizer, resolve_device, tokenize_batch


DEFAULT_CHECKPOINTS = [
    "p53_all_a_1000_adapted_cached_horizon_adapter_cuda",
    "p53_all_a_1000_adapted_cached_horizon_adapter_seed42_cuda",
    "p53_all_a_1000_adapted_cached_horizon_adapter_seed2026_cuda",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Latest all-A scoring with P53.13.7 rank ensemble.")
    parser.add_argument("--data", default=str(PROJECT_ROOT / "data" / "processed" / "baostock_all_a_daily_ohlcv.csv"))
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "configs" / "baostock_all_a_universe.csv"))
    parser.add_argument("--tokenizer-checkpoint", default=str(PROJECT_ROOT / "results" / "models" / "p53_all_a_1000_horizon_aware_return_tokenizer_adapt_cuda.pt"))
    parser.add_argument("--checkpoint-prefixes", nargs="+", default=DEFAULT_CHECKPOINTS)
    parser.add_argument("--sample-size", default="1000")
    parser.add_argument("--min-history-days", type=int, default=720)
    parser.add_argument("--start-date", default="2016-01-01")
    parser.add_argument("--context-length", type=int, default=60)
    parser.add_argument("--prediction-length", type=int, default=30)
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--clip", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--as-of-date", default=None)
    parser.add_argument("--allow-stale-days", type=int, default=3)
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 5, 20, 30])
    parser.add_argument("--score-horizons", type=int, nargs="+", default=[5, 20, 30])
    parser.add_argument("--score-weights", type=float, nargs="+", default=[0.15, 0.45, 0.40])
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--board-cap", type=int, default=6)
    parser.add_argument("--min-close", type=float, default=3.0)
    parser.add_argument("--min-amount", type=float, default=30_000_000.0)
    parser.add_argument("--output-prefix", default="p53_latest_rank_ensemble")
    return parser.parse_args()


def st_like(name: object) -> bool:
    text = "" if pd.isna(name) else str(name).upper()
    return "ST" in text or "退" in text


def infer_board(symbol: str) -> str:
    code = str(symbol).split(".")[0]
    suffix = str(symbol).split(".")[-1]
    if code.startswith("688"):
        return "sse_star"
    if code.startswith("300") or code.startswith("301"):
        return "sz_chinext"
    if code.startswith("002"):
        return "sz_sme"
    if suffix in {"SH", "SS"}:
        return "sse_main"
    if suffix == "SZ":
        return "sz_main"
    return "unknown"


def add_time_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["minute"] = out["date"].dt.minute
    out["hour"] = out["date"].dt.hour
    out["weekday"] = out["date"].dt.weekday
    out["day"] = out["date"].dt.day
    out["month"] = out["date"].dt.month
    return out


def build_latest_windows(data: pd.DataFrame, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    as_of = pd.Timestamp(args.as_of_date) if args.as_of_date else pd.Timestamp(data["date"].max())
    min_date = as_of - pd.Timedelta(days=int(args.allow_stale_days))
    x_rows: list[np.ndarray] = []
    stamp_rows: list[np.ndarray] = []
    meta_rows: list[dict[str, object]] = []
    context_length = int(args.context_length)

    for symbol, symbol_frame in data.groupby("symbol", sort=False):
        frame = add_time_columns(symbol_frame.sort_values("date").reset_index(drop=True))
        usable = frame[frame["date"] <= as_of].copy()
        if len(usable) < context_length:
            continue
        latest = usable.iloc[-1]
        latest_date = pd.Timestamp(latest["date"])
        if latest_date < min_date:
            continue
        window = usable.iloc[-context_length:].copy()
        raw = window[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        mean = np.nanmean(raw, axis=0)
        std = np.nanstd(raw, axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        x = np.clip((raw - mean) / (std + 1e-5), -float(args.clip), float(args.clip)).astype(np.float32)
        stamp = window[TIME_COLUMNS].to_numpy(dtype=np.float32)
        x_rows.append(x)
        stamp_rows.append(stamp)
        meta_rows.append(
            {
                "symbol": str(symbol),
                "date": str(latest_date.date()),
                "close": float(latest["close"]),
                "volume": float(latest["volume"]),
                "amount_proxy": float(latest["amount"]),
                "board_group": infer_board(str(symbol)),
            }
        )
    if not x_rows:
        raise ValueError("No latest windows available.")
    return np.stack(x_rows), np.stack(stamp_rows), pd.DataFrame(meta_rows)


@torch.no_grad()
def tokenize_latest(x: np.ndarray, tokenizer: torch.nn.Module, args: argparse.Namespace, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    dataset = TensorDataset(torch.from_numpy(x))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, pin_memory=device.type == "cuda")
    s1_chunks: list[np.ndarray] = []
    s2_chunks: list[np.ndarray] = []
    for (batch_x,) in loader:
        s1, s2 = tokenize_batch(tokenizer, batch_x.to(device))
        s1_chunks.append(s1.cpu().numpy().astype(np.int64))
        s2_chunks.append(s2.cpu().numpy().astype(np.int64))
    return np.concatenate(s1_chunks, axis=0), np.concatenate(s2_chunks, axis=0)


def checkpoint_label(prefix: str) -> str:
    if prefix.endswith("_seed42_cuda"):
        return "seed42"
    if prefix.endswith("_seed2026_cuda"):
        return "seed2026"
    return "seed7"


def build_adapter(checkpoint_prefix: str, horizons: list[int], device: torch.device) -> tuple[CachedHorizonAdapter, float]:
    checkpoint_path = PROJECT_ROOT / "results" / "models" / f"{checkpoint_prefix}.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state = checkpoint["model_state"]
    ckpt_args = checkpoint["args"]
    model = CachedHorizonAdapter(
        s1_vocab_size=int(state["s1_embedding.weight"].shape[0]),
        s2_vocab_size=int(state["s2_embedding.weight"].shape[0]),
        horizon_count=len(horizons),
        d_model=int(ckpt_args.get("d_model", state["s1_embedding.weight"].shape[1])),
        num_layers=int(ckpt_args.get("num_layers", 2)),
        num_heads=int(ckpt_args.get("num_heads", 4)),
        dropout=float(ckpt_args.get("dropout", 0.1)),
        max_context=int(ckpt_args.get("context_length", 60)),
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, float(ckpt_args.get("return_scale", 100.0))


@torch.no_grad()
def predict_adapter(
    checkpoint_prefix: str,
    s1: np.ndarray,
    s2: np.ndarray,
    stamp: np.ndarray,
    horizons: list[int],
    args: argparse.Namespace,
    device: torch.device,
) -> np.ndarray:
    model, return_scale = build_adapter(checkpoint_prefix, horizons, device)
    dataset = TensorDataset(
        torch.from_numpy(s1.astype(np.int64)),
        torch.from_numpy(s2.astype(np.int64)),
        torch.from_numpy(stamp.astype(np.float32)),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, pin_memory=device.type == "cuda")
    chunks: list[np.ndarray] = []
    for batch_s1, batch_s2, batch_stamp in loader:
        pred_scaled, _ = model(batch_s1.to(device), batch_s2.to(device), batch_stamp.to(device))
        chunks.append((pred_scaled / return_scale).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def rank_percentile(values: pd.Series, ascending: bool = False) -> pd.Series:
    return values.rank(method="average", pct=True, ascending=ascending)


def add_scores(meta: pd.DataFrame, predictions: dict[str, np.ndarray], horizons: list[int], args: argparse.Namespace) -> pd.DataFrame:
    out = meta.copy()
    for label, pred in predictions.items():
        for idx, horizon in enumerate(horizons):
            out[f"pred_{label}_h{horizon}"] = pred[:, idx]

    for idx, horizon in enumerate(horizons):
        seed_cols = [f"pred_{label}_h{horizon}" for label in predictions]
        out[f"p53_raw_mean_h{horizon}"] = out[seed_cols].mean(axis=1)
        centered_rank_cols = []
        for col in seed_cols:
            rank_col = f"{col}_centered_rank"
            out[rank_col] = out.groupby("date", sort=False)[col].transform(lambda s: s.rank(method="average", pct=True) - 0.5)
            centered_rank_cols.append(rank_col)
        out[f"p53_rank_mean_h{horizon}"] = out[centered_rank_cols].mean(axis=1)
        out[f"p53_percentile_h{horizon}"] = out.groupby("date", sort=False)[f"p53_rank_mean_h{horizon}"].transform(
            lambda s: s.rank(method="average", pct=True)
        )
        out[f"rank_h{horizon}"] = out[f"p53_rank_mean_h{horizon}"].rank(ascending=False, method="min").astype(int)

    if len(args.score_horizons) != len(args.score_weights):
        raise ValueError("--score-horizons and --score-weights length mismatch.")
    weights = np.asarray(args.score_weights, dtype=float)
    weights = weights / weights.sum()
    out["p53_research_score"] = 0.0
    for horizon, weight in zip(args.score_horizons, weights, strict=True):
        out["p53_research_score"] += weight * out[f"p53_percentile_h{int(horizon)}"]
    out["p53_rank"] = out["p53_research_score"].rank(ascending=False, method="min").astype(int)
    return out.sort_values(["p53_rank", "symbol"]).reset_index(drop=True)


def add_tradability(scored: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out = scored.copy()
    latest_date = pd.Timestamp(out["date"].max())
    out["is_st_like"] = out["name"].map(st_like)
    reasons: list[str] = []
    for _, row in out.iterrows():
        row_reasons: list[str] = []
        if bool(row["is_st_like"]):
            row_reasons.append("st_or_delisting_risk")
        if pd.Timestamp(row["date"]) < latest_date:
            row_reasons.append("stale_latest_date")
        if float(row["close"]) < float(args.min_close):
            row_reasons.append("low_price")
        if float(row["amount_proxy"]) < float(args.min_amount):
            row_reasons.append("low_liquidity")
        reasons.append(";".join(row_reasons))
    out["p53_exclusion_reason"] = reasons
    out["p53_tradable"] = out["p53_exclusion_reason"].eq("")
    filtered = out[out["p53_tradable"]].sort_values(["p53_rank", "symbol"]).copy()
    filtered["p53_filtered_rank"] = np.arange(1, len(filtered) + 1)
    out = out.merge(filtered[["symbol", "p53_filtered_rank"]], on="symbol", how="left")
    return out


def board_balanced(scored: pd.DataFrame, top_k: int, board_cap: int) -> pd.DataFrame:
    filtered = scored[scored["p53_tradable"]].sort_values(["p53_rank", "symbol"])
    chosen: list[pd.Series] = []
    counts: dict[str, int] = {}
    for _, row in filtered.iterrows():
        board = str(row["board_group"])
        if counts.get(board, 0) >= board_cap:
            continue
        chosen.append(row)
        counts[board] = counts.get(board, 0) + 1
        if len(chosen) >= top_k:
            break
    if not chosen:
        return filtered.head(0).copy()
    out = pd.DataFrame(chosen).reset_index(drop=True)
    out["p53_board_balanced_rank"] = np.arange(1, len(out) + 1)
    return out


def write_report(scored: pd.DataFrame, args: argparse.Namespace, output_prefix: str) -> None:
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    scores_dir = PROJECT_ROOT / "results" / "scores"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    scores_dir.mkdir(parents=True, exist_ok=True)
    filtered = scored[scored["p53_tradable"]].sort_values(["p53_rank", "symbol"]).head(args.top_k).copy()
    balanced = board_balanced(scored, args.top_k, args.board_cap)
    latest_date = str(scored["date"].max())
    top_cols = [
        "p53_filtered_rank",
        "p53_board_balanced_rank",
        "p53_rank",
        "symbol",
        "name",
        "board_group",
        "date",
        "close",
        "amount_proxy",
        "p53_research_score",
        "p53_percentile_h5",
        "p53_percentile_h20",
        "p53_percentile_h30",
        "rank_h5",
        "rank_h20",
        "rank_h30",
        "p53_exclusion_reason",
    ]
    def md(df: pd.DataFrame) -> str:
        cols = [col for col in top_cols if col in df.columns]
        return df[cols].to_markdown(index=False, floatfmt=".6f") if not df.empty else "_No rows._"

    report_lines = [
        "# P53 Latest Rank Ensemble Research Candidates",
        "",
        "This is a machine-learning research ranking, not investment advice.",
        "",
        f"- as_of_date: `{latest_date}`",
        f"- sample_size: `{args.sample_size}`",
        f"- score_horizons: `{args.score_horizons}`",
        f"- score_weights: `{args.score_weights}`",
        f"- model: P53.13.7 adapted 1000 multi-seed rank ensemble",
        f"- h1 is not used in final research_score because P53.15 trading audit found h1 cost-after performance negative.",
        "",
        "## Coverage",
        "",
        f"- scored rows: `{len(scored)}`",
        f"- tradable rows: `{int(scored['p53_tradable'].sum())}`",
        f"- rejected rows: `{int((~scored['p53_tradable']).sum())}`",
        "",
        "## Top Filtered Candidates",
        "",
        md(filtered),
        "",
        "## Board-balanced Candidates",
        "",
        md(balanced),
        "",
    ]
    (metrics_dir / f"{output_prefix}_report.md").write_text("\n".join(report_lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    data = load_ohlcv(Path(args.data), args)
    tokenizer, _ = load_learned_tokenizer(Path(args.tokenizer_checkpoint), device)
    x, stamp, meta = build_latest_windows(data, args)
    manifest = pd.read_csv(args.manifest)
    meta = meta.merge(manifest[["symbol", "name", "market", "status"]], on="symbol", how="left")
    meta["name"] = meta["name"].fillna("")
    meta["market"] = meta["market"].fillna("")
    meta["status"] = meta["status"].fillna("")
    s1, s2 = tokenize_latest(x, tokenizer, args, device)
    predictions = {
        checkpoint_label(prefix): predict_adapter(prefix, s1, s2, stamp, [int(h) for h in args.horizons], args, device)
        for prefix in args.checkpoint_prefixes
    }
    scored = add_scores(meta, predictions, [int(h) for h in args.horizons], args)
    scored = add_tradability(scored, args)
    scores_dir = PROJECT_ROOT / "results" / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    output_path = scores_dir / f"{args.output_prefix}_scores.csv"
    scored.to_csv(output_path, index=False)
    write_report(scored, args, args.output_prefix)
    print(f"device={device}")
    print(f"scored={len(scored)} tradable={int(scored['p53_tradable'].sum())}")
    print(f"latest_date={scored['date'].max()} output={output_path}")
    cols = [
        "p53_filtered_rank",
        "p53_rank",
        "symbol",
        "name",
        "board_group",
        "date",
        "close",
        "p53_research_score",
        "p53_percentile_h20",
        "p53_percentile_h30",
    ]
    print(scored[scored["p53_tradable"]].sort_values(["p53_rank", "symbol"])[cols].head(args.top_k).to_string(index=False))


if __name__ == "__main__":
    main()
