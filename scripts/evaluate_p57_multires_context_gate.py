from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from train_p53_cached_horizon_adapter import CachedHorizonAdapter, TokenCacheDataset
from train_p53_learned_token_lm import resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P57.7 validation-only multi-resolution gate between short and long P53 context adapters."
    )
    parser.add_argument("--cache-dir", default=str(PROJECT_ROOT / "data" / "processed" / "p53_token_cache"))
    parser.add_argument("--short-cache-prefix", default="p53_all_a_300_horizon_aware_token_cache")
    parser.add_argument("--long-cache-prefix", default="p57_p53_all_a_300_longtoken_ctx120_token_cache_pilot")
    parser.add_argument("--short-val-cache-prefix", default=None)
    parser.add_argument("--short-test-cache-prefix", default=None)
    parser.add_argument("--long-val-cache-prefix", default=None)
    parser.add_argument("--long-test-cache-prefix", default=None)
    parser.add_argument("--short-model", default=str(PROJECT_ROOT / "results" / "models" / "p53_all_a_300_cached_horizon_adapter_cuda.pt"))
    parser.add_argument("--long-model", default=str(PROJECT_ROOT / "results" / "models" / "p57_p53_all_a_300_longtoken_ctx120_cached_adapter_pilot.pt"))
    parser.add_argument("--short-context", type=int, default=60)
    parser.add_argument("--long-context", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--blend-weights", type=float, nargs="+", default=[-0.25, -0.10, 0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0])
    parser.add_argument("--gate-quantiles", type=float, nargs="+", default=[0.2, 0.4, 0.6, 0.8])
    parser.add_argument("--gate-alphas", type=float, nargs="+", default=[0.10, 0.25, 0.50, 1.0])
    parser.add_argument("--horizon-score-weights", type=float, nargs="+", default=[0.25, 0.50, 2.00, 2.50])
    parser.add_argument("--output-prefix", default="p57_multires_context_gate")
    return parser.parse_args()


def safe_float(value: object) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if np.isfinite(out) else float("nan")


def load_model(path: Path, context_length: int, device: torch.device) -> tuple[CachedHorizonAdapter, dict[str, object]]:
    checkpoint = torch.load(path, map_location=device)
    state = checkpoint["model_state"]
    model_args = checkpoint["args"]
    s1_vocab_size = int(state["s1_embedding.weight"].shape[0])
    s2_vocab_size = int(state["s2_embedding.weight"].shape[0])
    horizons = checkpoint["horizons"]
    model = CachedHorizonAdapter(
        s1_vocab_size=s1_vocab_size,
        s2_vocab_size=s2_vocab_size,
        horizon_count=len(horizons),
        d_model=int(model_args["d_model"]),
        num_layers=int(model_args["num_layers"]),
        num_heads=int(model_args["num_heads"]),
        dropout=float(model_args.get("dropout", 0.1)),
        max_context=context_length,
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, checkpoint


def make_loader(dataset: TokenCacheDataset, args: argparse.Namespace, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=device.type == "cuda",
    )


@torch.no_grad()
def score_model(
    model: CachedHorizonAdapter,
    checkpoint: dict[str, object],
    cache_dir: Path,
    cache_prefix: str,
    context_length: int,
    split: str,
    device: torch.device,
    args: argparse.Namespace,
    score_name: str,
) -> pd.DataFrame:
    dataset = TokenCacheDataset(cache_dir / f"{cache_prefix}_{split}.npz", context_length)
    loader = make_loader(dataset, args, device)
    horizons = dataset.horizons.astype(int)
    return_scale = float(checkpoint["args"].get("return_scale", 100.0))
    chunks: list[pd.DataFrame] = []
    for batch in loader:
        s1 = batch["s1"].to(device)
        s2 = batch["s2"].to(device)
        stamp = batch["stamp"].to(device)
        returns = batch["returns"].to(device)
        pred_scaled, _ = model(s1, s2, stamp)
        pred_returns = (pred_scaled / return_scale).detach().cpu().numpy().astype(np.float32)
        true_returns = returns.detach().cpu().numpy().astype(np.float32)
        symbols = np.asarray([str(value) for value in batch["symbol"]], dtype=object)
        origin_dates = np.asarray([str(value) for value in batch["origin_date"]], dtype=object)
        row_count, horizon_count = pred_returns.shape
        chunks.append(
            pd.DataFrame(
                {
                    "split": split,
                    "symbol": np.repeat(symbols, horizon_count),
                    "origin_date": np.repeat(origin_dates, horizon_count),
                    "horizon": np.tile(horizons, row_count).astype(np.int16),
                    f"pred_{score_name}": pred_returns.reshape(-1),
                    "true_return": true_returns.reshape(-1),
                }
            )
        )
    if not chunks:
        return pd.DataFrame(columns=["split", "symbol", "origin_date", "horizon", f"pred_{score_name}", "true_return"])
    return pd.concat(chunks, ignore_index=True)


def merge_scores(short: pd.DataFrame, long: pd.DataFrame) -> pd.DataFrame:
    keys = ["split", "symbol", "origin_date", "horizon"]
    merged = short.merge(
        long[keys + ["pred_long", "true_return"]],
        on=keys,
        how="inner",
        suffixes=("_short_true", "_long_true"),
    )
    merged["true_return"] = merged["true_return_short_true"]
    merged = merged.drop(columns=["true_return_short_true", "true_return_long_true"])
    merged["delta_long_short"] = merged["pred_long"] - merged["pred_short"]
    merged["abs_delta_long_short"] = merged["delta_long_short"].abs()
    return merged


def rankic_by_date(frame: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for horizon, horizon_frame in frame.groupby("horizon", sort=True):
        for origin_date, group in horizon_frame.groupby("origin_date", sort=False):
            group = group.replace([np.inf, -np.inf], np.nan).dropna(subset=[pred_col, "true_return"])
            if len(group) < 2 or group[pred_col].nunique() < 2 or group["true_return"].nunique() < 2:
                continue
            rankic = group[pred_col].rank(method="average").corr(
                group["true_return"].rank(method="average"),
                method="pearson",
            )
            if pd.notna(rankic):
                rows.append(
                    {
                        "horizon": int(horizon),
                        "origin_date": origin_date,
                        "rankic": float(rankic),
                        "asset_count": int(len(group)),
                    }
                )
    return pd.DataFrame(rows)


def weighted_mean(values: list[float], weights: list[float]) -> float:
    pairs = [(value, weights[idx]) for idx, value in enumerate(values) if np.isfinite(value)]
    if not pairs:
        return float("nan")
    denom = sum(weight for _, weight in pairs)
    return float(sum(value * weight for value, weight in pairs) / max(denom, 1e-8))


def metric_row(frame: pd.DataFrame, model: str, pred_col: str, weights_by_horizon: dict[int, float]) -> dict[str, object]:
    rankic = rankic_by_date(frame, pred_col)
    horizons = sorted(int(horizon) for horizon in frame["horizon"].dropna().unique())
    values: list[float] = []
    weights: list[float] = []
    row: dict[str, object] = {
        "split": str(frame["split"].iloc[0]) if not frame.empty else "",
        "model": model,
        "sample_count": int(len(frame)),
        "date_count": int(frame["origin_date"].nunique()) if not frame.empty else 0,
        "mean_asset_count": float(frame.groupby("origin_date")["symbol"].nunique().mean()) if not frame.empty else float("nan"),
    }
    for horizon in horizons:
        horizon_rankic = rankic[rankic["horizon"] == horizon] if not rankic.empty else pd.DataFrame()
        value = float(horizon_rankic["rankic"].mean()) if not horizon_rankic.empty else float("nan")
        row[f"h{horizon}_rankic_mean"] = value
        row[f"h{horizon}_rankic_dates"] = int(len(horizon_rankic))
        values.append(value)
        weights.append(float(weights_by_horizon.get(horizon, 1.0)))
    row["rankic_macro"] = float(np.nanmean(values)) if values else float("nan")
    row["rankic_weighted"] = weighted_mean(values, weights)
    return row


def add_candidate_predictions(
    frame: pd.DataFrame,
    candidate: dict[str, object],
    thresholds: dict[int, float] | None = None,
) -> np.ndarray:
    kind = str(candidate["kind"])
    short = frame["pred_short"].to_numpy(dtype=float)
    long = frame["pred_long"].to_numpy(dtype=float)
    if kind == "short_only":
        return short
    if kind == "long_only":
        return long
    if kind == "blend":
        weight = float(candidate["weight"])
        return (1.0 - weight) * short + weight * long
    if kind == "gate":
        if thresholds is None:
            raise ValueError("gate candidate requires thresholds")
        alpha = float(candidate["alpha"])
        direction = str(candidate["direction"])
        use_long_residual = np.zeros(len(frame), dtype=bool)
        for horizon, threshold in thresholds.items():
            mask = frame["horizon"].astype(int).to_numpy() == int(horizon)
            values = frame.loc[mask, "abs_delta_long_short"].to_numpy(dtype=float)
            if direction == "low_disagreement":
                use_long_residual[mask] = values <= float(threshold)
            elif direction == "high_disagreement":
                use_long_residual[mask] = values >= float(threshold)
            else:
                raise ValueError(f"unknown gate direction: {direction}")
        return short + np.where(use_long_residual, alpha * (long - short), 0.0)
    raise ValueError(f"unknown candidate kind: {kind}")


def candidate_label(candidate: dict[str, object]) -> str:
    kind = str(candidate["kind"])
    if kind in {"short_only", "long_only"}:
        return kind
    if kind == "blend":
        return f"blend_w{float(candidate['weight']):.2f}"
    if kind == "gate":
        return (
            f"gate_{candidate['direction']}"
            f"_q{float(candidate['quantile']):.2f}"
            f"_a{float(candidate['alpha']):.2f}"
        )
    return kind


def make_candidates(args: argparse.Namespace) -> list[dict[str, object]]:
    candidates: list[dict[str, object]] = [
        {"kind": "short_only"},
        {"kind": "long_only"},
    ]
    for weight in args.blend_weights:
        candidates.append({"kind": "blend", "weight": float(weight)})
    for direction in ["low_disagreement", "high_disagreement"]:
        for quantile in args.gate_quantiles:
            for alpha in args.gate_alphas:
                candidates.append(
                    {
                        "kind": "gate",
                        "direction": direction,
                        "quantile": float(quantile),
                        "alpha": float(alpha),
                    }
                )
    return candidates


def threshold_by_horizon(frame: pd.DataFrame, quantile: float) -> dict[int, float]:
    out: dict[int, float] = {}
    for horizon, group in frame.groupby("horizon", sort=True):
        out[int(horizon)] = safe_float(group["abs_delta_long_short"].quantile(float(quantile)))
    return out


def evaluate_candidates(
    val: pd.DataFrame,
    test: pd.DataFrame,
    candidates: list[dict[str, object]],
    weights_by_horizon: dict[int, float],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    val_rows: list[dict[str, object]] = []
    test_rows: list[dict[str, object]] = []
    threshold_rows: list[dict[str, object]] = []
    for candidate in candidates:
        label = candidate_label(candidate)
        thresholds = None
        if candidate["kind"] == "gate":
            thresholds = threshold_by_horizon(val, float(candidate["quantile"]))
            for horizon, threshold in thresholds.items():
                threshold_rows.append(
                    {
                        "candidate": label,
                        "horizon": horizon,
                        "threshold": threshold,
                        "direction": candidate["direction"],
                        "alpha": candidate["alpha"],
                        "quantile": candidate["quantile"],
                    }
                )
        val_eval = val.copy()
        test_eval = test.copy()
        val_eval["pred_candidate"] = add_candidate_predictions(val_eval, candidate, thresholds)
        test_eval["pred_candidate"] = add_candidate_predictions(test_eval, candidate, thresholds)
        val_row = metric_row(val_eval, label, "pred_candidate", weights_by_horizon)
        test_row = metric_row(test_eval, label, "pred_candidate", weights_by_horizon)
        val_rows.append(val_row)
        test_rows.append(test_row)
    val_summary = pd.DataFrame(val_rows).sort_values(["rankic_weighted", "rankic_macro"], ascending=False)
    test_summary = pd.DataFrame(test_rows)
    selected = val_summary.iloc[0]["model"] if not val_summary.empty else ""
    test_selected = test_summary[test_summary["model"] == selected].copy()
    return val_summary, test_summary, pd.concat([pd.DataFrame(threshold_rows), test_selected], ignore_index=True, sort=False)


def write_report(
    path: Path,
    val_summary: pd.DataFrame,
    test_summary: pd.DataFrame,
    overlap: pd.DataFrame,
    selected_label: str,
) -> None:
    selected_test = test_summary[test_summary["model"] == selected_label]
    selected_row = selected_test.iloc[0].to_dict() if not selected_test.empty else {}
    lines = [
        "# P57 Multi-resolution Context Gate",
        "",
        "This audit scores the short P53 context=60 adapter and the long-token context=120 adapter on the same validation/test samples. Candidate blends and gates are selected on validation only, then reported on test.",
        "",
        "## Overlap",
        "",
        "| split | short rows | long rows | merged rows | dates | mean assets/date |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in overlap.to_dict("records"):
        lines.append(
            "| {split} | {short_rows} | {long_rows} | {merged_rows} | {dates} | {assets:.2f} |".format(
                split=row["split"],
                short_rows=int(row["short_rows"]),
                long_rows=int(row["long_rows"]),
                merged_rows=int(row["merged_rows"]),
                dates=int(row["date_count"]),
                assets=safe_float(row["mean_asset_count"]),
            )
        )
    lines.extend(
        [
            "",
            "## Validation Top 10",
            "",
            "| rank | model | weighted | macro | h1 | h5 | h20 | h30 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for idx, row in enumerate(val_summary.head(10).to_dict("records"), start=1):
        lines.append(
            "| {idx} | {model} | {weighted:.6f} | {macro:.6f} | {h1:.6f} | {h5:.6f} | {h20:.6f} | {h30:.6f} |".format(
                idx=idx,
                model=row["model"],
                weighted=safe_float(row["rankic_weighted"]),
                macro=safe_float(row["rankic_macro"]),
                h1=safe_float(row.get("h1_rankic_mean", np.nan)),
                h5=safe_float(row.get("h5_rankic_mean", np.nan)),
                h20=safe_float(row.get("h20_rankic_mean", np.nan)),
                h30=safe_float(row.get("h30_rankic_mean", np.nan)),
            )
        )
    lines.extend(
        [
            "",
            "## Test Result For Validation-selected Candidate",
            "",
            "| selected model | weighted | macro | h1 | h5 | h20 | h30 |",
            "|---|---:|---:|---:|---:|---:|---:|",
            "| {model} | {weighted:.6f} | {macro:.6f} | {h1:.6f} | {h5:.6f} | {h20:.6f} | {h30:.6f} |".format(
                model=selected_label,
                weighted=safe_float(selected_row.get("rankic_weighted", np.nan)),
                macro=safe_float(selected_row.get("rankic_macro", np.nan)),
                h1=safe_float(selected_row.get("h1_rankic_mean", np.nan)),
                h5=safe_float(selected_row.get("h5_rankic_mean", np.nan)),
                h20=safe_float(selected_row.get("h20_rankic_mean", np.nan)),
                h30=safe_float(selected_row.get("h30_rankic_mean", np.nan)),
            ),
            "",
            "## Test Baselines",
            "",
            "| model | weighted | macro | h1 | h5 | h20 | h30 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in test_summary[test_summary["model"].isin(["short_only", "long_only", selected_label])].drop_duplicates("model").to_dict("records"):
        lines.append(
            "| {model} | {weighted:.6f} | {macro:.6f} | {h1:.6f} | {h5:.6f} | {h20:.6f} | {h30:.6f} |".format(
                model=row["model"],
                weighted=safe_float(row["rankic_weighted"]),
                macro=safe_float(row["rankic_macro"]),
                h1=safe_float(row.get("h1_rankic_mean", np.nan)),
                h5=safe_float(row.get("h5_rankic_mean", np.nan)),
                h20=safe_float(row.get("h20_rankic_mean", np.nan)),
                h30=safe_float(row.get("h30_rankic_mean", np.nan)),
            )
        )
    lines.extend(
        [
            "",
            "## Test Top 10",
            "",
            "| rank | model | weighted | macro | h1 | h5 | h20 | h30 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    test_top = test_summary.sort_values(["rankic_weighted", "rankic_macro"], ascending=False).head(10)
    for idx, row in enumerate(test_top.to_dict("records"), start=1):
        lines.append(
            "| {idx} | {model} | {weighted:.6f} | {macro:.6f} | {h1:.6f} | {h5:.6f} | {h20:.6f} | {h30:.6f} |".format(
                idx=idx,
                model=row["model"],
                weighted=safe_float(row["rankic_weighted"]),
                macro=safe_float(row["rankic_macro"]),
                h1=safe_float(row.get("h1_rankic_mean", np.nan)),
                h5=safe_float(row.get("h5_rankic_mean", np.nan)),
                h20=safe_float(row.get("h20_rankic_mean", np.nan)),
                h30=safe_float(row.get("h30_rankic_mean", np.nan)),
            )
        )
    lines.extend(
        [
            "",
            "The test top table is diagnostic only; model selection must still come from validation.",
            "",
        ]
    )
    lines.extend(
        [
            "",
            "Interpretation:",
            "- If validation selects `short_only`, long context should be treated as harmful noise under this protocol.",
            "- If a low-weight blend wins validation and test, it supports the multi-resolution idea without retraining.",
            "- If a gate wins validation but loses test, the regime rule is overfitting and should not be used as a main result.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def cache_prefix_for_split(args: argparse.Namespace, branch: str, split: str) -> str:
    override = getattr(args, f"{branch}_{split}_cache_prefix")
    if override:
        return str(override)
    return str(getattr(args, f"{branch}_cache_prefix"))


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    cache_dir = Path(args.cache_dir)
    short_model, short_checkpoint = load_model(Path(args.short_model), int(args.short_context), device)
    long_model, long_checkpoint = load_model(Path(args.long_model), int(args.long_context), device)
    weights_by_horizon = {
        horizon: float(args.horizon_score_weights[idx])
        for idx, horizon in enumerate(short_checkpoint["horizons"])
        if idx < len(args.horizon_score_weights)
    }

    merged_by_split: dict[str, pd.DataFrame] = {}
    overlap_rows: list[dict[str, object]] = []
    for split in ["val", "test"]:
        short_prefix = cache_prefix_for_split(args, "short", split)
        long_prefix = cache_prefix_for_split(args, "long", split)
        short = score_model(
            short_model,
            short_checkpoint,
            cache_dir,
            short_prefix,
            int(args.short_context),
            split,
            device,
            args,
            "short",
        )
        long = score_model(
            long_model,
            long_checkpoint,
            cache_dir,
            long_prefix,
            int(args.long_context),
            split,
            device,
            args,
            "long",
        )
        merged = merge_scores(short, long)
        merged_by_split[split] = merged
        overlap_rows.append(
            {
                "split": split,
                "short_rows": int(len(short)),
                "long_rows": int(len(long)),
                "merged_rows": int(len(merged)),
                "date_count": int(merged["origin_date"].nunique()) if not merged.empty else 0,
                "mean_asset_count": float(merged.groupby("origin_date")["symbol"].nunique().mean()) if not merged.empty else float("nan"),
            }
        )

    candidates = make_candidates(args)
    val_summary, test_summary, selected_payload = evaluate_candidates(
        merged_by_split["val"],
        merged_by_split["test"],
        candidates,
        weights_by_horizon,
    )
    selected_label = str(val_summary.iloc[0]["model"]) if not val_summary.empty else ""
    overlap = pd.DataFrame(overlap_rows)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    val_path = metrics_dir / f"{prefix}_val_candidates.csv"
    test_path = metrics_dir / f"{prefix}_test_candidates.csv"
    overlap_path = metrics_dir / f"{prefix}_overlap.csv"
    thresholds_path = metrics_dir / f"{prefix}_thresholds_and_selected.csv"
    report_path = metrics_dir / f"{prefix}_report.md"
    val_summary.to_csv(val_path, index=False)
    test_summary.to_csv(test_path, index=False)
    overlap.to_csv(overlap_path, index=False)
    selected_payload.to_csv(thresholds_path, index=False)
    write_report(report_path, val_summary, test_summary, overlap, selected_label)
    print(f"wrote {val_path}")
    print(f"wrote {test_path}")
    print(f"wrote {overlap_path}")
    print(f"wrote {thresholds_path}")
    print(f"wrote {report_path}")
    print("selected", selected_label)
    print(test_summary[test_summary["model"].isin(["short_only", "long_only", selected_label])].to_string(index=False))


if __name__ == "__main__":
    main()
