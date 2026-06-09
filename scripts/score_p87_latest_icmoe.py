from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
for root in [SRC_ROOT, SCRIPTS_ROOT]:
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from tsfm_finance.models.finlite import FinancialPatchTSTMoE
from train_p51_financial_patch_transformer import (
    attach_industry_labels,
    normalize_features,
    prepare_condition_columns,
)


DEFAULT_PREFIX = (
    "p87_industry_prior_moe_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_e6_"
    "p96_condition_adapter_h32_s0p10_no_prior_temp0p7_bal0p02_prior0_seed"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score latest rows with P87 IC-MoE PatchTST checkpoints.")
    parser.add_argument("--features", default=str(PROJECT_ROOT / "data/processed/p51_all_a_300_features_h5_h20_h30.csv"))
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "configs/baostock_all_a_universe.csv"))
    parser.add_argument("--industry-labels", default=str(PROJECT_ROOT / "configs/p87_industry_expert_labels.csv"))
    parser.add_argument("--checkpoint-prefix", default=DEFAULT_PREFIX)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 2026])
    parser.add_argument("--as-of-date", default="")
    parser.add_argument("--allow-stale-days", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--min-close", type=float, default=3.0)
    parser.add_argument("--min-amount", type=float, default=30_000_000.0)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "results/scores/p87_ic_moe_patchtst_latest_scores.csv"),
    )
    parser.add_argument(
        "--top-output",
        default=str(PROJECT_ROOT / "results/scores/p87_ic_moe_patchtst_latest_top_candidates.csv"),
    )
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def st_like(value: object) -> bool:
    text = "" if pd.isna(value) else str(value).upper()
    return "ST" in text or "退" in text


def load_checkpoint(seed: int, args: argparse.Namespace, device: torch.device) -> tuple[dict, FinancialPatchTSTMoE]:
    path = PROJECT_ROOT / "results" / "models" / f"{args.checkpoint_prefix}{seed}.pt"
    if not path.exists():
        raise FileNotFoundError(path)
    checkpoint = torch.load(path, map_location=device)
    ckpt_args = checkpoint["args"]
    condition_columns = checkpoint.get("condition_columns", [])
    condition_maps = checkpoint.get("condition_maps", {})
    model = FinancialPatchTSTMoE(
        input_dim=len(checkpoint["feature_columns"]),
        context_length=int(ckpt_args.get("context_length", 60)),
        horizon_count=len(checkpoint["horizons"]),
        patch_length=int(ckpt_args.get("patch_length", 15)),
        patch_stride=int(ckpt_args.get("patch_stride", 15)),
        d_model=int(ckpt_args.get("d_model", 16)),
        num_layers=int(ckpt_args.get("num_layers", 1)),
        num_heads=int(ckpt_args.get("num_heads", 4)),
        dropout=float(ckpt_args.get("dropout", 0.1)),
        head_hidden=int(ckpt_args.get("head_hidden", 64)),
        expert_count=int(ckpt_args.get("moe_experts", 6)),
        gate_temperature=float(ckpt_args.get("moe_gate_temperature", 0.7)),
        pooling=str(ckpt_args.get("patch_pooling", "mean")),
        condition_cardinalities=[len(condition_maps[column]) for column in condition_columns],
        condition_embedding_dim=int(ckpt_args.get("moe_condition_embedding_dim", 8)),
        condition_adapter_hidden=int(ckpt_args.get("moe_condition_adapter_hidden", 32)),
        condition_adapter_scale=float(ckpt_args.get("moe_condition_adapter_scale", 0.1)),
        return_bins=int(ckpt_args.get("return_bins", 0)),
        quantile_count=len(ckpt_args.get("quantiles", [])),
        horizon_specific_gate=bool(ckpt_args.get("moe_horizon_specific_gate", False)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return checkpoint, model


def build_latest_windows(
    data: pd.DataFrame,
    feature_cols: list[str],
    condition_columns: list[str],
    condition_maps: dict[str, dict[str, int]],
    context_length: int,
    as_of: pd.Timestamp,
    allow_stale_days: int,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    x_rows: list[np.ndarray] = []
    condition_rows: list[list[int]] = []
    meta_rows: list[dict[str, object]] = []
    min_date = as_of - pd.Timedelta(days=allow_stale_days)
    for symbol, group in data.sort_values(["symbol", "date"]).groupby("symbol", sort=False):
        usable = group[group["date"] <= as_of].copy()
        if len(usable) < context_length:
            continue
        latest = usable.iloc[-1]
        latest_date = pd.Timestamp(latest["date"])
        if latest_date < min_date:
            continue
        window = usable.iloc[-context_length:]
        x = window[feature_cols].to_numpy(dtype=np.float32)
        if not np.isfinite(x).all():
            continue
        condition_ids: list[int] = []
        for column in condition_columns:
            mapping = condition_maps[column]
            value = str(latest[column]) if column in latest.index else "__missing__"
            if value not in mapping:
                value = "__missing__" if "__missing__" in mapping else sorted(mapping)[0]
            condition_ids.append(int(mapping[value]))
        x_rows.append(x)
        condition_rows.append(condition_ids)
        meta_rows.append(
            {
                "symbol": str(symbol),
                "date": str(latest_date.date()),
                "close": float(latest.get("close", np.nan)),
                "volume": float(latest.get("volume", np.nan)),
                "amount": float(latest.get("amount", np.nan)),
                **{column: str(latest[column]) for column in condition_columns if column in latest.index},
            }
        )
    if not x_rows:
        raise ValueError("No latest windows were available.")
    conditions = np.asarray(condition_rows, dtype=np.int64) if condition_columns else np.zeros((len(x_rows), 0), dtype=np.int64)
    return np.stack(x_rows), conditions, pd.DataFrame(meta_rows)


@torch.no_grad()
def predict_seed(
    model: FinancialPatchTSTMoE,
    x: np.ndarray,
    condition_ids: np.ndarray,
    has_conditions: bool,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(condition_ids)),
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    pred_chunks: list[np.ndarray] = []
    direction_chunks: list[np.ndarray] = []
    for batch_x, batch_condition_ids in loader:
        output = model(
            batch_x.to(device),
            condition_ids=batch_condition_ids.to(device) if has_conditions else None,
        )
        pred_chunks.append(output["return_path"].detach().cpu().numpy())
        direction_chunks.append(torch.sigmoid(output["direction_logit_path"]).detach().cpu().numpy())
    return np.concatenate(pred_chunks, axis=0), np.concatenate(direction_chunks, axis=0)


def add_scores(
    meta: pd.DataFrame,
    predictions: dict[int, np.ndarray],
    direction_probs: dict[int, np.ndarray],
    horizons: list[int],
) -> pd.DataFrame:
    out = meta.copy()
    for seed, pred in predictions.items():
        direction = direction_probs[seed]
        for idx, horizon in enumerate(horizons):
            out[f"pred_seed{seed}_h{horizon}"] = pred[:, idx]
            out[f"direction_prob_seed{seed}_h{horizon}"] = direction[:, idx]
            out[f"centered_rank_seed{seed}_h{horizon}"] = (
                pd.Series(pred[:, idx]).rank(method="average", pct=True).to_numpy() - 0.5
            )
    for horizon in horizons:
        rank_cols = [f"centered_rank_seed{seed}_h{horizon}" for seed in predictions]
        out[f"icmoe_rank_score_h{horizon}"] = out[rank_cols].mean(axis=1)
        out[f"percentile_h{horizon}"] = out[f"icmoe_rank_score_h{horizon}"].rank(method="average", pct=True)
        out[f"rank_h{horizon}"] = out[f"icmoe_rank_score_h{horizon}"].rank(ascending=False, method="min").astype(int)
        prob_cols = [f"direction_prob_seed{seed}_h{horizon}" for seed in predictions]
        out[f"direction_prob_h{horizon}"] = out[prob_cols].mean(axis=1)
    out["icmoe_consensus_score"] = (
        0.15 * out["percentile_h5"] + 0.45 * out["percentile_h20"] + 0.40 * out["percentile_h30"]
    )
    out["icmoe_rank"] = out["icmoe_consensus_score"].rank(ascending=False, method="min").astype(int)
    return out.sort_values(["icmoe_rank", "symbol"]).reset_index(drop=True)


def add_tradability(scored: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    manifest = pd.read_csv(args.manifest)
    for column in ["symbol", "name", "market", "status"]:
        if column not in manifest.columns:
            manifest[column] = ""
    out = scored.merge(manifest[["symbol", "name", "market", "status"]], on="symbol", how="left")
    out["is_st_like"] = out["name"].map(st_like)
    reasons: list[str] = []
    for _, row in out.iterrows():
        row_reasons: list[str] = []
        if bool(row["is_st_like"]):
            row_reasons.append("st_or_delisting_risk")
        close = float(row["close"]) if pd.notna(row["close"]) else 0.0
        amount = float(row["amount"]) if pd.notna(row["amount"]) else 0.0
        if close < args.min_close:
            row_reasons.append("low_price")
        if amount < args.min_amount:
            row_reasons.append("low_liquidity")
        reasons.append(";".join(row_reasons))
    out["exclusion_reason"] = reasons
    out["tradable"] = out["exclusion_reason"].eq("")
    filtered = out[out["tradable"]].sort_values(["icmoe_rank", "symbol"]).copy()
    filtered["filtered_rank"] = np.arange(1, len(filtered) + 1)
    return out.merge(filtered[["symbol", "filtered_rank"]], on="symbol", how="left")


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    checkpoints: list[dict] = []
    models: list[FinancialPatchTSTMoE] = []
    for seed in args.seeds:
        checkpoint, model = load_checkpoint(seed, args, device)
        checkpoints.append(checkpoint)
        models.append(model)

    feature_cols = list(checkpoints[0]["feature_columns"])
    horizons = [int(horizon) for horizon in checkpoints[0]["horizons"]]
    context_length = int(checkpoints[0]["args"].get("context_length", 60))
    condition_columns = list(checkpoints[0].get("condition_columns", []))
    condition_maps = dict(checkpoints[0].get("condition_maps", {}))

    data = pd.read_csv(args.features)
    data["date"] = pd.to_datetime(data["date"])
    as_of = pd.Timestamp(args.as_of_date) if args.as_of_date else pd.Timestamp(data["date"].max())
    data = attach_industry_labels(data, args.industry_labels)
    data, _ = prepare_condition_columns(data, condition_columns)
    data = normalize_features(data, feature_cols, float(checkpoints[0]["args"].get("clip_features", 8.0)))
    x, condition_ids, meta = build_latest_windows(
        data,
        feature_cols,
        condition_columns,
        condition_maps,
        context_length,
        as_of,
        args.allow_stale_days,
    )

    predictions: dict[int, np.ndarray] = {}
    direction_probs: dict[int, np.ndarray] = {}
    for seed, model in zip(args.seeds, models, strict=True):
        pred, direction = predict_seed(model, x, condition_ids, bool(condition_columns), args, device)
        predictions[int(seed)] = pred
        direction_probs[int(seed)] = direction

    scored = add_scores(meta, predictions, direction_probs, horizons)
    scored = add_tradability(scored, args).sort_values(["icmoe_rank", "symbol"]).reset_index(drop=True)
    output = Path(args.output)
    top_output = Path(args.top_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output, index=False)
    top = scored[scored["tradable"]].sort_values(["icmoe_rank", "symbol"]).head(args.top_k).copy()
    top.to_csv(top_output, index=False)

    print(f"device={device}")
    print(f"as_of={as_of.date()} scored={len(scored)} tradable={int(scored['tradable'].sum())}")
    print(f"output={output}")
    print(f"top_output={top_output}")
    cols = [
        "filtered_rank",
        "icmoe_rank",
        "symbol",
        "name",
        "market",
        "date",
        "close",
        "amount",
        "icmoe_consensus_score",
        "percentile_h5",
        "percentile_h20",
        "percentile_h30",
        "rank_h5",
        "rank_h20",
        "rank_h30",
        "direction_prob_h5",
        "direction_prob_h20",
        "direction_prob_h30",
        "industry_supergroup",
    ]
    cols = [column for column in cols if column in top.columns]
    print(top[cols].to_string(index=False))


if __name__ == "__main__":
    main()
