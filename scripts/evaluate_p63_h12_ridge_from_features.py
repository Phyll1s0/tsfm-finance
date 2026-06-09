from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tsfm_finance.data.features import finlite_feature_columns  # noqa: E402
from tsfm_finance.evaluation.metrics import mae, rmse  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P63 h12 Ridge baseline from fixed all-A 300 features.")
    parser.add_argument(
        "--features",
        default=str(PROJECT_ROOT / "data" / "processed" / "p63_all_a_300_features_h12.csv"),
    )
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0, 300.0])
    parser.add_argument(
        "--target-transform",
        choices=["raw", "cross_sectional_demean", "cross_sectional_zscore"],
        default="cross_sectional_zscore",
    )
    parser.add_argument("--min-assets-per-date", type=int, default=20)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--model-name", default="p63_kline_ridge_h12")
    parser.add_argument("--output-prefix", default="p63_all_a_300_h12_kline_ridge")
    return parser.parse_args()


def load_features(path: Path, horizon: int) -> tuple[pd.DataFrame, list[str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    feature_cols = finlite_feature_columns()
    target_cols = [
        f"target_return_{horizon}",
        f"target_direction_{horizon}",
        f"target_realized_vol_{horizon}",
    ]
    needed = {"symbol", "date", "split", *feature_cols, *target_cols}
    frame = pd.read_csv(path, usecols=lambda col: col in needed)
    frame["symbol"] = frame["symbol"].astype(str)
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    for col in feature_cols + target_cols:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    feature_cols = [col for col in feature_cols if col in frame.columns]
    return frame.sort_values(["symbol", "date"]).reset_index(drop=True), feature_cols


def add_training_target(frame: pd.DataFrame, horizon: int, transform: str) -> pd.DataFrame:
    out = frame.copy()
    target_col = f"target_return_{horizon}"
    out["true_return"] = out[target_col]
    if transform == "raw":
        out["train_target_return"] = out["true_return"]
        return out
    grouped = out.groupby("date")["true_return"]
    center = grouped.transform("mean")
    if transform == "cross_sectional_demean":
        out["train_target_return"] = out["true_return"] - center
        return out
    scale = grouped.transform(lambda values: values.std(ddof=0)).replace(0, np.nan)
    out["train_target_return"] = ((out["true_return"] - center) / scale).fillna(0.0)
    return out


def rankic_by_date(frame: pd.DataFrame, min_assets: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for origin_date, group in frame.groupby("origin_date", sort=True):
        group = group[["true_return", "pred_score"]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(group) < min_assets or group["true_return"].nunique() < 2 or group["pred_score"].nunique() < 2:
            continue
        rows.append(
            {
                "origin_date": origin_date,
                "rankic": float(group["true_return"].rank(method="average").corr(group["pred_score"].rank(method="average"))),
                "asset_count": int(len(group)),
            }
        )
    return pd.DataFrame(rows)


def long_short_by_date(frame: pd.DataFrame, fraction: float, min_assets: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for origin_date, group in frame.groupby("origin_date", sort=True):
        group = group[["symbol", "true_return", "pred_score"]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(group) < min_assets or group["pred_score"].nunique() < 2:
            continue
        side_count = max(1, int(np.floor(len(group) * fraction)))
        ordered = group.sort_values(["pred_score", "symbol"], ascending=[False, True])
        top = ordered.head(side_count)
        bottom = ordered.tail(side_count)
        rows.append(
            {
                "origin_date": origin_date,
                "side_count": int(side_count),
                "top_mean_true_return": float(top["true_return"].mean()),
                "bottom_mean_true_return": float(bottom["true_return"].mean()),
                "long_short_spread": float(top["true_return"].mean() - bottom["true_return"].mean()),
            }
        )
    return pd.DataFrame(rows)


def mean_rankic(frame: pd.DataFrame, min_assets: int) -> float:
    rankic = rankic_by_date(frame, min_assets)
    if rankic.empty:
        return float("-inf")
    return float(rankic["rankic"].mean())


def predict_frame(model: object, frame: pd.DataFrame, feature_cols: list[str], args: argparse.Namespace) -> pd.DataFrame:
    out = frame[["symbol", "date", "split", "true_return", "train_target_return"]].copy()
    out["origin_date"] = out["date"].dt.strftime("%Y-%m-%d")
    out["model"] = args.model_name
    out["horizon"] = int(args.horizon)
    out["pred_score"] = model.predict(frame[feature_cols])
    out["pred_direction_prob"] = 1.0 / (1.0 + np.exp(-np.clip(out["pred_score"].to_numpy(dtype=float), -30.0, 30.0)))
    return out[
        [
            "split",
            "symbol",
            "origin_date",
            "model",
            "horizon",
            "true_return",
            "train_target_return",
            "pred_score",
            "pred_direction_prob",
        ]
    ]


def summarize_split(directions: pd.DataFrame, split: str, args: argparse.Namespace) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    current = directions[directions["split"] == split].copy()
    rankic = rankic_by_date(current, args.min_assets_per_date)
    spreads = long_short_by_date(current, args.long_short_fraction, args.min_assets_per_date)
    valid = current[["true_return", "train_target_return", "pred_score"]].replace([np.inf, -np.inf], np.nan).dropna()
    direction_valid = valid[valid["pred_score"] != 0]
    summary = {
        "split": split,
        "model": args.model_name,
        "horizon": int(args.horizon),
        "mean_rankic": float(rankic["rankic"].mean()) if not rankic.empty else np.nan,
        "rankic_date_count": int(len(rankic)),
        "directional_accuracy_raw": float((np.sign(direction_valid["true_return"]) == np.sign(direction_valid["pred_score"])).mean())
        if not direction_valid.empty
        else np.nan,
        "mae_train_target": mae(valid["train_target_return"].to_numpy(), valid["pred_score"].to_numpy())
        if not valid.empty
        else np.nan,
        "rmse_train_target": rmse(valid["train_target_return"].to_numpy(), valid["pred_score"].to_numpy())
        if not valid.empty
        else np.nan,
        "mean_long_short_spread": float(spreads["long_short_spread"].mean()) if not spreads.empty else np.nan,
        "sample_count": int(len(valid)),
        "asset_count": int(current["symbol"].nunique()),
    }
    rankic = rankic.assign(split=split, model=args.model_name, horizon=int(args.horizon))
    spreads = spreads.assign(split=split, model=args.model_name, horizon=int(args.horizon))
    return summary, rankic, spreads


def write_report(path: Path, summary: pd.DataFrame, best_alpha: float, val_rankic: float, args: argparse.Namespace) -> None:
    lines = [
        "# P63 h12 K-line Ridge Baseline",
        "",
        "Purpose: provide a same-universe h12 linear baseline for the Kronos/PatchTST apples-to-apples comparison.",
        "",
        f"- features: `{args.features}`",
        f"- horizon: {args.horizon}",
        f"- target_transform: `{args.target_transform}`",
        f"- best_alpha selected by validation RankIC: {best_alpha:g}",
        f"- validation RankIC used for alpha selection: {val_rankic:.6f}",
        "",
        "| split | mean RankIC | dates | direction acc. | long-short spread | MAE(train target) | samples |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.to_dict("records"):
        lines.append(
            "| {split} | {rankic:.6f} | {dates} | {acc:.2%} | {spread:.6f} | {mae_value:.6f} | {samples} |".format(
                split=row["split"],
                rankic=float(row["mean_rankic"]) if pd.notna(row["mean_rankic"]) else float("nan"),
                dates=int(row["rankic_date_count"]),
                acc=float(row["directional_accuracy_raw"]) if pd.notna(row["directional_accuracy_raw"]) else float("nan"),
                spread=float(row["mean_long_short_spread"]) if pd.notna(row["mean_long_short_spread"]) else float("nan"),
                mae_value=float(row["mae_train_target"]) if pd.notna(row["mae_train_target"]) else float("nan"),
                samples=int(row["sample_count"]),
            )
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    data, feature_cols = load_features(Path(args.features), int(args.horizon))
    required = [*feature_cols, f"target_return_{args.horizon}"]
    data = data.dropna(subset=required).reset_index(drop=True)
    data = add_training_target(data, int(args.horizon), args.target_transform)
    train = data[data["split"] == "train"].copy()
    val = data[data["split"] == "val"].copy()
    test = data[data["split"] == "test"].copy()
    if train.empty or val.empty or test.empty:
        raise RuntimeError("empty train/val/test split for P63 Ridge")

    best_alpha = float(args.alphas[0])
    best_rankic = float("-inf")
    for alpha in args.alphas:
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=float(alpha)))
        model.fit(train[feature_cols], train["train_target_return"])
        val_eval = predict_frame(model, val, feature_cols, args)
        score = mean_rankic(val_eval, args.min_assets_per_date)
        if score > best_rankic:
            best_alpha = float(alpha)
            best_rankic = float(score)

    final_model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=best_alpha))
    final_model.fit(pd.concat([train, val], ignore_index=True)[feature_cols], pd.concat([train, val], ignore_index=True)["train_target_return"])

    directions = pd.concat(
        [
            predict_frame(final_model, val, feature_cols, args),
            predict_frame(final_model, test, feature_cols, args),
        ],
        ignore_index=True,
    )
    summary_rows: list[dict[str, object]] = []
    rankic_frames: list[pd.DataFrame] = []
    spread_frames: list[pd.DataFrame] = []
    for split in ["val", "test"]:
        summary, rankic, spreads = summarize_split(directions, split, args)
        summary_rows.append(summary)
        rankic_frames.append(rankic)
        spread_frames.append(spreads)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    summary_frame = pd.DataFrame(summary_rows)
    rankic_frame = pd.concat(rankic_frames, ignore_index=True)
    spread_frame = pd.concat(spread_frames, ignore_index=True)

    summary_frame.to_csv(metrics_dir / f"{prefix}_summary.csv", index=False)
    rankic_frame.to_csv(metrics_dir / f"{prefix}_rankic_by_date.csv", index=False)
    spread_frame.to_csv(metrics_dir / f"{prefix}_long_short_by_date.csv", index=False)
    directions.to_csv(metrics_dir / f"{prefix}_directions.csv", index=False)
    write_report(metrics_dir / f"{prefix}_report.md", summary_frame, best_alpha, best_rankic, args)
    print(summary_frame.to_string(index=False))
    print(f"wrote {metrics_dir / (prefix + '_summary.csv')}")


if __name__ == "__main__":
    main()
