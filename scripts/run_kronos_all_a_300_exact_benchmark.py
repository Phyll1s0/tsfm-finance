from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_CACHE", str(PROJECT_ROOT / ".cache" / "huggingface" / "transformers"))

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate public Kronos checkpoints on the exact all-A 300 reference directions. "
            "The script reads symbol/date/horizon keys from a directions CSV and writes the same "
            "directions/rankic_summary format used by the local TSFM benchmark."
        )
    )
    parser.add_argument("--data", default=str(PROJECT_ROOT / "data" / "processed" / "baostock_all_a_daily_ohlcv.csv"))
    parser.add_argument(
        "--reference-directions",
        default=str(
            PROJECT_ROOT
            / "results"
            / "metrics"
            / "p60_dlinear_all_a_300_h5_h20_h30_ctx60_rankloss_seed7_directions.csv"
        ),
    )
    parser.add_argument("--kronos-repo", default=str(PROJECT_ROOT / "external" / "Kronos"))
    parser.add_argument("--model", default="NeoQuasar/Kronos-small")
    parser.add_argument("--model-label", default="")
    parser.add_argument("--tokenizer", default="NeoQuasar/Kronos-Tokenizer-2k")
    parser.add_argument("--split", default="test")
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 20, 30])
    parser.add_argument("--context-length", type=int, default=60)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sample-count", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-context", type=int, default=512)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--max-origin-dates",
        type=int,
        default=0,
        help="Optional smoke limit after filtering the reference split. 0 means all dates.",
    )
    parser.add_argument(
        "--max-symbols-per-date",
        type=int,
        default=0,
        help="Optional smoke limit per origin_date. 0 means all symbols.",
    )
    parser.add_argument("--output-prefix", default="p103_kronos_small_all_a_300_exact_h5_h20_h30")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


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


def normalize_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    for column in ["open", "high", "low", "close", "volume"]:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    if "amount" not in out.columns:
        out["amount"] = out["volume"] * out[["open", "high", "low", "close"]].mean(axis=1)
    else:
        out["amount"] = pd.to_numeric(out["amount"], errors="coerce")
    out["volume"] = out["volume"].fillna(0.0)
    out["amount"] = out["amount"].fillna(0.0)
    return out.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)


def load_reference(args: argparse.Namespace) -> pd.DataFrame:
    columns = ["split", "symbol", "origin_date", "horizon", "true_return"]
    ref = pd.read_csv(args.reference_directions, usecols=columns)
    ref["split"] = ref["split"].astype(str)
    ref = ref[ref["split"] == str(args.split)].copy()
    ref["horizon"] = pd.to_numeric(ref["horizon"], errors="coerce").astype("Int64")
    ref = ref[ref["horizon"].isin([int(h) for h in args.horizons])].copy()
    ref["symbol"] = ref["symbol"].astype(str)
    ref["origin_date"] = pd.to_datetime(ref["origin_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    ref["true_return"] = pd.to_numeric(ref["true_return"], errors="coerce")
    ref = ref.dropna(subset=["symbol", "origin_date", "horizon", "true_return"])
    ref["horizon"] = ref["horizon"].astype(int)
    ref = ref.drop_duplicates(["symbol", "origin_date", "horizon"], keep="last")

    if args.max_origin_dates > 0:
        keep_dates = sorted(ref["origin_date"].unique())[: int(args.max_origin_dates)]
        ref = ref[ref["origin_date"].isin(keep_dates)].copy()
    if args.max_symbols_per_date > 0:
        ref = (
            ref.sort_values(["origin_date", "symbol", "horizon"])
            .groupby(["origin_date", "horizon"], group_keys=False)
            .head(int(args.max_symbols_per_date))
            .copy()
        )
    return ref


def load_selected_ohlcv(path: Path, symbols: set[str]) -> dict[str, pd.DataFrame]:
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, chunksize=500_000):
        chunk["symbol"] = chunk["symbol"].astype(str)
        chunk = chunk[chunk["symbol"].isin(symbols)].copy()
        if not chunk.empty:
            chunks.append(chunk)
    if not chunks:
        raise RuntimeError("No OHLCV rows found for reference symbols.")
    raw = pd.concat(chunks, ignore_index=True)
    return {symbol: normalize_ohlcv(frame) for symbol, frame in raw.groupby("symbol", sort=False)}


def completed_pairs(path: Path, horizons: set[int]) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    done = pd.read_csv(path, usecols=["symbol", "origin_date", "horizon"])
    done["origin_date"] = pd.to_datetime(done["origin_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    done["horizon"] = pd.to_numeric(done["horizon"], errors="coerce").astype("Int64")
    counts = (
        done[done["horizon"].isin(horizons)]
        .dropna(subset=["symbol", "origin_date", "horizon"])
        .groupby(["symbol", "origin_date"])["horizon"]
        .nunique()
    )
    return {tuple(index) for index, count in counts.items() if int(count) >= len(horizons)}


def build_work_items(
    ref: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
    context_length: int,
    max_horizon: int,
    skip_pairs: set[tuple[str, str]],
) -> list[dict[str, object]]:
    truth_map = {
        (str(row.symbol), str(row.origin_date), int(row.horizon)): float(row.true_return)
        for row in ref.itertuples(index=False)
    }
    items: list[dict[str, object]] = []
    for (symbol, origin_date), group in ref.groupby(["symbol", "origin_date"], sort=True):
        if (symbol, origin_date) in skip_pairs:
            continue
        frame = frames.get(symbol)
        if frame is None or frame.empty:
            continue
        positions = np.flatnonzero(frame["date"].dt.strftime("%Y-%m-%d").to_numpy() == origin_date)
        if len(positions) == 0:
            continue
        idx = int(positions[0])
        if idx < context_length or idx + max_horizon >= len(frame):
            continue
        present_horizons = sorted(int(h) for h in group["horizon"].unique())
        if max_horizon not in present_horizons:
            continue
        items.append(
            {
                "symbol": symbol,
                "origin_date": origin_date,
                "frame": frame,
                "idx": idx,
                "horizons": present_horizons,
                "truth": {h: truth_map[(symbol, origin_date, h)] for h in present_horizons},
            }
        )
    return items


def append_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def rankic_by_date(directions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    directions = directions.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["symbol", "origin_date", "horizon", "true_return", "pred_score"]
    )
    for (model, horizon, origin_date), group in directions.groupby(["model", "horizon", "origin_date"], sort=True):
        group = group.drop_duplicates("symbol", keep="last")
        if len(group) < 2 or group["true_return"].nunique() < 2 or group["pred_score"].nunique() < 2:
            continue
        rankic = group["true_return"].rank(method="average").corr(group["pred_score"].rank(method="average"))
        if pd.notna(rankic):
            rows.append(
                {
                    "split": str(group["split"].iloc[0]),
                    "model": model,
                    "horizon": int(horizon),
                    "origin_date": origin_date,
                    "rankic": float(rankic),
                    "asset_count": int(len(group)),
                }
            )
    return pd.DataFrame(rows)


def write_summaries(directions_path: Path, rankic_path: Path, summary_path: Path) -> None:
    directions = pd.read_csv(directions_path)
    rankic = rankic_by_date(directions)
    rankic.to_csv(rankic_path, index=False)
    if rankic.empty:
        summary = pd.DataFrame(columns=["split", "model", "horizon", "mean_rankic", "std_rankic", "date_count"])
    else:
        summary = (
            rankic.groupby(["split", "model", "horizon"], as_index=False)
            .agg(mean_rankic=("rankic", "mean"), std_rankic=("rankic", "std"), date_count=("rankic", "count"))
            .sort_values(["split", "model", "horizon"])
        )
    summary.to_csv(summary_path, index=False)


def main() -> None:
    args = parse_args()
    set_random_seed(args.seed)
    horizons = sorted({int(h) for h in args.horizons})
    max_horizon = max(horizons)
    pred_len = max_horizon + 1
    model_label = args.model_label or args.model

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    directions_path = metrics_dir / f"{args.output_prefix}_directions.csv"
    rankic_path = metrics_dir / f"{args.output_prefix}_rankic_by_date.csv"
    summary_path = metrics_dir / f"{args.output_prefix}_rankic_summary.csv"
    status_path = metrics_dir / f"{args.output_prefix}_status.json"

    ref = load_reference(args)
    if ref.empty:
        raise RuntimeError("Reference directions are empty after filtering.")
    frames = load_selected_ohlcv(Path(args.data), set(ref["symbol"].unique()))
    skip_pairs = completed_pairs(directions_path, set(horizons)) if args.resume else set()
    items = build_work_items(ref, frames, args.context_length, max_horizon, skip_pairs)

    predictor = load_kronos(
        kronos_repo=Path(args.kronos_repo),
        model_name=args.model,
        tokenizer_name=args.tokenizer,
        device=args.device,
        max_context=args.max_context,
        local_files_only=args.local_files_only,
    )

    started = time.time()
    total = len(items)
    processed = 0
    failed = 0
    print(
        f"[p103] model={args.model} label={model_label} split={args.split} "
        f"horizons={horizons} pairs={total} batch_size={args.batch_size} pred_len={pred_len}",
        flush=True,
    )

    for start in range(0, total, int(args.batch_size)):
        batch_items = items[start : start + int(args.batch_size)]
        df_list = []
        x_timestamps = []
        y_timestamps = []
        valid_items = []
        for item in batch_items:
            frame = item["frame"]
            idx = int(item["idx"])
            context = frame.iloc[idx - args.context_length : idx].copy()
            future = frame.iloc[idx : idx + pred_len].copy()
            if len(context) != args.context_length or len(future) != pred_len:
                failed += 1
                continue
            df_list.append(context[["open", "high", "low", "close", "volume", "amount"]].copy())
            x_timestamps.append(context["date"].reset_index(drop=True))
            y_timestamps.append(future["date"].reset_index(drop=True))
            valid_items.append(item)
        if not valid_items:
            continue

        try:
            predictions = predictor.predict_batch(
                df_list=df_list,
                x_timestamp_list=x_timestamps,
                y_timestamp_list=y_timestamps,
                pred_len=pred_len,
                T=args.temperature,
                top_p=args.top_p,
                sample_count=args.sample_count,
                verbose=False,
            )
        except Exception as exc:
            failed += len(valid_items)
            print(f"[p103] batch_failed start={start} n={len(valid_items)} error={exc}", flush=True)
            continue

        rows: list[dict[str, object]] = []
        for item, pred_df in zip(valid_items, predictions, strict=True):
            close = pd.to_numeric(pred_df["close"], errors="coerce").to_numpy(dtype=float)
            if len(close) < pred_len or not np.isfinite(close).all() or np.any(close <= 0):
                failed += 1
                continue
            base_close = close[0]
            for horizon in item["horizons"]:
                if horizon not in horizons:
                    continue
                pred_score = float(np.log(close[int(horizon)] / base_close))
                rows.append(
                    {
                        "split": args.split,
                        "symbol": item["symbol"],
                        "origin_date": item["origin_date"],
                        "model": model_label,
                        "horizon": int(horizon),
                        "true_return": float(item["truth"][int(horizon)]),
                        "train_target_return": float("nan"),
                        "pred_score": pred_score,
                    }
                )
            processed += 1
        append_rows(directions_path, rows)

        elapsed = time.time() - started
        rate = processed / elapsed if elapsed > 0 else 0.0
        remaining = (total - processed) / rate if rate > 0 else None
        status = {
            "model": args.model,
            "model_label": model_label,
            "output_prefix": args.output_prefix,
            "total_pairs": total,
            "processed_pairs": processed,
            "failed_pairs": failed,
            "elapsed_seconds": elapsed,
            "pairs_per_second": rate,
            "eta_seconds": remaining,
            "directions_path": str(directions_path),
        }
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(
            f"[p103] processed={processed}/{total} failed={failed} "
            f"rate={rate:.3f}/s eta={remaining/3600:.2f}h" if remaining is not None else "",
            flush=True,
        )

    if directions_path.exists():
        write_summaries(directions_path, rankic_path, summary_path)
        print(pd.read_csv(summary_path).to_string(index=False), flush=True)
        print(f"[p103] wrote {summary_path}", flush=True)
    else:
        raise RuntimeError("No directions were written.")


if __name__ == "__main__":
    main()
