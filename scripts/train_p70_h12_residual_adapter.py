#!/usr/bin/env python3
"""P70 h12 residual adapter on the expanded benchmark.

This is a low-cost training-level test before launching another GPU fine-tune:
use pre-lock labels to learn whether model-score disagreements can correct
strong h12 baselines such as DLinear, Ridge, and reversal_40.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_LABELS = {
    "p63_dlinear_h12": "DLinear h12",
    "p63_kline_ridge_h12": "Ridge K-line h12",
    "p63_patchtst_tiny_seed2026": "PatchTST tiny seed2026",
    "p69_expanded_reversal_regime_selector": "P69 regime selector",
    "reversal_40": "Reversal 40",
    "reversal_5": "Reversal 5",
}

BASE_MODELS = ["p63_dlinear_h12", "p63_kline_ridge_h12", "reversal_40"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P70 expanded h12 residual adapter.")
    parser.add_argument(
        "--features",
        default=str(PROJECT_ROOT / "data" / "processed" / "p63_all_a_300_features_h12.csv"),
    )
    parser.add_argument(
        "--dlinear-directions",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p63_dlinear_all_a_300_h12_ctx40_seed7_directions.csv"),
    )
    parser.add_argument(
        "--ridge-directions",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p63_all_a_300_h12_kline_ridge_directions.csv"),
    )
    parser.add_argument(
        "--patchtst-directions",
        default=str(
            PROJECT_ROOT
            / "results"
            / "metrics"
            / "p63_patchtst_tiny_all_a_300_h12_ctx40_p10s5_dm16_l1_seed2026_directions.csv"
        ),
    )
    parser.add_argument(
        "--p69-selector-directions",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p69_expanded_h12_regime_selector_directions.csv"),
    )
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--lock-origin-date", default="2025-06-26")
    parser.add_argument("--calib-start-date", default="2025-01-01")
    parser.add_argument("--min-assets", type=int, default=250)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0])
    parser.add_argument("--shrinks", type=float, nargs="+", default=[0.0, 0.1, 0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--output-prefix", default="p70_h12_residual_adapter")
    return parser.parse_args()


def fmt(value: object, digits: int = 6) -> str:
    if pd.isna(value):
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def safe_name(value: str) -> str:
    name = re.sub(r"[^0-9A-Za-z]+", "_", value).strip("_").lower()
    return name or "model"


def label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def rank_ic(frame: pd.DataFrame, pred_col: str = "pred_return") -> float:
    clean = frame.dropna(subset=["true_return", pred_col])
    if clean["true_return"].nunique(dropna=True) < 2 or clean[pred_col].nunique(dropna=True) < 2:
        return float("nan")
    return float(clean["true_return"].rank(method="average").corr(clean[pred_col].rank(method="average")))


def rank_score_by_date(frame: pd.DataFrame, value_col: str) -> pd.Series:
    return frame.groupby("target_end")[value_col].rank(method="average", pct=True) - 0.5


def corr_rank(left: pd.Series, right: pd.Series) -> float:
    clean = pd.concat([left, right], axis=1).dropna()
    if len(clean) < 3 or clean.iloc[:, 0].nunique() < 2 or clean.iloc[:, 1].nunique() < 2:
        return float("nan")
    return float(clean.iloc[:, 0].rank(method="average").corr(clean.iloc[:, 1].rank(method="average")))


def load_reversal_directions(path: Path) -> pd.DataFrame:
    cols = ["symbol", "date", "log_close", "target_return_12", "split"]
    frame = pd.read_csv(path, usecols=cols)
    frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
    frame = frame.sort_values(["symbol", "date"]).copy()
    for lookback in [5, 40]:
        frame[f"past_return_{lookback}"] = frame.groupby("symbol")["log_close"].diff(lookback)
    rows: list[pd.DataFrame] = []
    for lookback in [5, 40]:
        part = frame[["split", "symbol", "date", "target_return_12", f"past_return_{lookback}"]].dropna().copy()
        part = part.rename(
            columns={
                "date": "target_end",
                "target_return_12": "true_return",
                f"past_return_{lookback}": "past_return",
            }
        )
        part["model"] = f"reversal_{lookback}"
        part["pred_return"] = -pd.to_numeric(part["past_return"], errors="coerce")
        rows.append(part[["split", "symbol", "target_end", "model", "true_return", "pred_return"]])
    return pd.concat(rows, ignore_index=True)


def load_model_directions(path: Path, model_name: str, horizon: int) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame[frame["horizon"] == horizon].copy()
    frame["target_end"] = pd.to_datetime(frame["origin_date"]).dt.strftime("%Y-%m-%d")
    frame["model"] = model_name
    frame = frame.rename(columns={"pred_score": "pred_return"})
    return frame[["split", "symbol", "target_end", "model", "true_return", "pred_return"]].dropna(
        subset=["symbol", "target_end", "true_return", "pred_return"]
    )


def load_selector(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    date_col = "context_end" if "context_end" in frame.columns else "target_end"
    date_values = frame.loc[:, date_col]
    if isinstance(date_values, pd.DataFrame):
        date_values = date_values.iloc[:, 0]
    frame = frame.copy()
    frame["target_end"] = pd.to_datetime(date_values).dt.strftime("%Y-%m-%d")
    frame["model"] = "p69_expanded_reversal_regime_selector"
    return frame[["split", "symbol", "target_end", "model", "true_return", "pred_return"]].dropna(
        subset=["symbol", "target_end", "true_return", "pred_return"]
    )


def build_direction_panel(args: argparse.Namespace) -> pd.DataFrame:
    frames = [
        load_reversal_directions(Path(args.features)),
        load_model_directions(Path(args.dlinear_directions), "p63_dlinear_h12", args.horizon),
        load_model_directions(Path(args.ridge_directions), "p63_kline_ridge_h12", args.horizon),
        load_model_directions(Path(args.patchtst_directions), "p63_patchtst_tiny_seed2026", args.horizon),
        load_selector(Path(args.p69_selector_directions)),
    ]
    directions = pd.concat(frames, ignore_index=True)
    directions["true_return"] = pd.to_numeric(directions["true_return"], errors="coerce")
    directions["pred_return"] = pd.to_numeric(directions["pred_return"], errors="coerce")
    directions = directions.dropna(subset=["true_return", "pred_return"]).copy()
    asset_counts = (
        directions[directions["model"] == "p63_dlinear_h12"]
        .groupby("target_end")["symbol"]
        .nunique()
        .sort_index()
    )
    valid_dates = set(asset_counts[asset_counts >= args.min_assets].index)
    return directions[directions["target_end"].isin(valid_dates)].copy()


def date_scope(date: str, lock_origin_date: str, calib_start_date: str) -> str:
    if date < calib_start_date:
        return "residual_train"
    if date <= lock_origin_date:
        return "residual_calib"
    return "post_lock_test"


def add_eval_scopes(frame: pd.DataFrame, lock_origin_date: str) -> pd.DataFrame:
    test_dates = sorted(frame.loc[frame["target_end"] > lock_origin_date, "target_end"].unique())
    scope_dates = {
        "post_lock_test": set(test_dates),
        "post_lock_last120": set(test_dates[-120:]),
        "post_lock_last60": set(test_dates[-60:]),
        "post_lock_last20": set(test_dates[-20:]),
    }
    frames: list[pd.DataFrame] = []
    for scope, dates in scope_dates.items():
        part = frame[frame["target_end"].isin(dates)].copy()
        part["scope"] = scope
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def build_panel(directions: pd.DataFrame, base_model: str, args: argparse.Namespace) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    pivot_rows = []
    true_base = directions[directions["model"] == base_model][["symbol", "target_end", "split", "true_return"]].copy()
    true_base = true_base.drop_duplicates(["symbol", "target_end"])
    panel = true_base.copy()
    panel["true_rank"] = rank_score_by_date(panel, "true_return")
    model_names = [
        "reversal_5",
        "reversal_40",
        "p63_dlinear_h12",
        "p63_kline_ridge_h12",
        "p63_patchtst_tiny_seed2026",
        "p69_expanded_reversal_regime_selector",
    ]
    feature_cols: list[str] = []
    for model in model_names:
        part = directions[directions["model"] == model].drop_duplicates(["symbol", "target_end"]).copy()
        if part.empty:
            continue
        part[f"{safe_name(model)}_rank"] = rank_score_by_date(part, "pred_return")
        col = f"{safe_name(model)}_rank"
        panel = panel.merge(part[["symbol", "target_end", col]], on=["symbol", "target_end"], how="left")
        panel[col] = panel[col].fillna(0.0)
        feature_cols.append(col)
        pivot_rows.append({"model": model, "rank_col": col, "rows": int(len(part))})
    base_col = f"{safe_name(base_model)}_rank"
    if base_col not in panel:
        raise RuntimeError(f"Base rank column missing: {base_col}")
    panel["base_rank"] = panel[base_col]
    panel["residual_target"] = panel["true_rank"] - panel["base_rank"]
    panel["base_abs"] = panel["base_rank"].abs()
    panel["base_sq"] = panel["base_rank"] ** 2
    feature_cols.extend(["base_rank", "base_abs", "base_sq"])
    for col in list(feature_cols):
        if col.endswith("_rank") and col != base_col:
            delta = f"{col}_minus_base"
            panel[delta] = panel[col] - panel["base_rank"]
            feature_cols.append(delta)
    # Date-level disagreement features, repeated for all symbols on the date.
    date_rows = []
    for date, group in panel.groupby("target_end", sort=True):
        row = {"target_end": date}
        for left, right in [
            ("p63_dlinear_h12_rank", "reversal_40_rank"),
            ("p63_kline_ridge_h12_rank", "reversal_40_rank"),
            ("p63_patchtst_tiny_seed2026_rank", "reversal_40_rank"),
            ("p63_dlinear_h12_rank", "p63_kline_ridge_h12_rank"),
        ]:
            if left in group and right in group:
                row[f"date_corr_{left}_x_{right}"] = corr_rank(group[left], group[right])
        date_rows.append(row)
    date_features = pd.DataFrame(date_rows).fillna(0.0)
    panel = panel.merge(date_features, on="target_end", how="left")
    date_cols = [col for col in date_features.columns if col != "target_end"]
    feature_cols.extend(date_cols)
    for date_col in date_cols:
        interaction = f"base_x_{date_col}"
        panel[interaction] = panel["base_rank"] * panel[date_col]
        feature_cols.append(interaction)
    panel["residual_split"] = panel["target_end"].map(
        lambda date: date_scope(date, args.lock_origin_date, args.calib_start_date)
    )
    metadata = pd.DataFrame(pivot_rows)
    return panel.dropna(subset=["true_return", "base_rank", "residual_target"]), list(dict.fromkeys(feature_cols)), metadata


def design_matrix(frame: pd.DataFrame, feature_cols: list[str], mean: pd.Series, std: pd.Series) -> np.ndarray:
    values = frame[feature_cols].astype(float)
    standardized = (values - mean) / std
    standardized = standardized.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return np.column_stack([np.ones(len(standardized)), standardized.to_numpy(dtype=float)])


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0.0
    lhs = x.T @ x + alpha * penalty
    rhs = x.T @ y
    try:
        return np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(lhs) @ rhs


def summarize_rankic(frame: pd.DataFrame, model_col: str = "model") -> pd.DataFrame:
    rows = []
    for (scope, model, date), group in frame.groupby(["scope", model_col, "target_end"], sort=True):
        if len(group) < 250:
            continue
        rows.append(
            {
                "scope": scope,
                "model": model,
                "target_end": date,
                "asset_count": int(len(group)),
                "rank_ic": rank_ic(group),
            }
        )
    by_window = pd.DataFrame(rows)
    if by_window.empty:
        return pd.DataFrame()

    def ir(values: pd.Series) -> float:
        clean = values.dropna()
        std = clean.std(ddof=1)
        if clean.empty or not np.isfinite(std) or std == 0:
            return float("nan")
        return float(clean.mean() / std)

    return (
        by_window.groupby(["scope", "model"], as_index=False)
        .agg(
            window_count=("rank_ic", "size"),
            mean_rank_ic=("rank_ic", "mean"),
            positive_rank_ic_rate=("rank_ic", lambda x: float((x.dropna() > 0).mean()) if len(x.dropna()) else np.nan),
            rank_ic_ir=("rank_ic", ir),
            mean_asset_count=("asset_count", "mean"),
        )
        .sort_values(["scope", "mean_rank_ic"], ascending=[True, False])
    )


def portfolio_summary(frame: pd.DataFrame, top_k: int, cost_rate: float, model_col: str = "model") -> pd.DataFrame:
    rows = []
    for (scope, model, date), group in frame.groupby(["scope", model_col, "target_end"], sort=True):
        clean = group.dropna(subset=["true_return", "pred_return"])
        if len(clean) < top_k * 2:
            continue
        ordered = clean.sort_values(["pred_return", "symbol"], ascending=[False, True])
        long = ordered.head(top_k)
        short = ordered.tail(top_k)
        rows.append(
            {
                "scope": scope,
                "model": model,
                "target_end": date,
                "long_only_net": float(long["true_return"].mean()) - cost_rate,
                "long_short_net": float(long["true_return"].mean() - short["true_return"].mean()) - 2.0 * cost_rate,
            }
        )
    events = pd.DataFrame(rows)
    if events.empty:
        return pd.DataFrame()
    summary_rows = []
    for (scope, model), group in events.groupby(["scope", "model"], sort=True):
        for metric in ["long_only_net", "long_short_net"]:
            values = group[metric].dropna()
            std = values.std(ddof=1)
            summary_rows.append(
                {
                    "scope": scope,
                    "model": model,
                    "strategy": metric,
                    "window_count": int(len(values)),
                    "mean_net": float(values.mean()) if len(values) else np.nan,
                    "positive_rate": float((values > 0).mean()) if len(values) else np.nan,
                    "net_ir": float(values.mean() / std) if len(values) and np.isfinite(std) and std != 0 else np.nan,
                }
            )
    return pd.DataFrame(summary_rows).sort_values(["scope", "strategy", "mean_net"], ascending=[True, True, False])


def train_and_score(panel: pd.DataFrame, feature_cols: list[str], base_model: str, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = panel[panel["residual_split"] == "residual_train"].copy()
    calib = panel[panel["residual_split"] == "residual_calib"].copy()
    if train.empty or calib.empty:
        raise RuntimeError(f"empty train/calib for {base_model}")
    mean = train[feature_cols].astype(float).mean()
    std = train[feature_cols].astype(float).std(ddof=0).replace(0.0, 1.0).fillna(1.0)
    x_train = design_matrix(train, feature_cols, mean, std)
    y_train = train["residual_target"].to_numpy(dtype=float)
    x_all = design_matrix(panel, feature_cols, mean, std)

    grid_rows = []
    scored_by_key: dict[tuple[float, float], pd.DataFrame] = {}
    for alpha in args.alphas:
        coef = fit_ridge(x_train, y_train, alpha)
        pred_residual = x_all @ coef
        for shrink in args.shrinks:
            scored = panel[["symbol", "target_end", "split", "true_return", "base_rank", "residual_split"]].copy()
            scored["pred_return"] = scored["base_rank"] + float(shrink) * pred_residual
            scored["model"] = f"p70_residual_{safe_name(base_model)}"
            calib_score = scored[scored["residual_split"] == "residual_calib"].copy()
            by_date = []
            for date, group in calib_score.groupby("target_end", sort=True):
                if len(group) >= args.min_assets:
                    by_date.append(rank_ic(group))
            mean_calib = float(np.nanmean(by_date)) if by_date else np.nan
            grid_rows.append(
                {
                    "base_model": base_model,
                    "alpha": float(alpha),
                    "shrink": float(shrink),
                    "calib_mean_rank_ic": mean_calib,
                    "calib_window_count": int(len(by_date)),
                }
            )
            scored_by_key[(float(alpha), float(shrink))] = scored
    grid = pd.DataFrame(grid_rows).sort_values("calib_mean_rank_ic", ascending=False, na_position="last")
    best = grid.iloc[0]
    selected = scored_by_key[(float(best["alpha"]), float(best["shrink"]))].copy()
    selected["base_model"] = base_model
    selected["selected_alpha"] = float(best["alpha"])
    selected["selected_shrink"] = float(best["shrink"])
    coef = fit_ridge(x_train, y_train, float(best["alpha"]))
    coef_frame = pd.DataFrame(
        {
            "base_model": base_model,
            "feature": ["intercept"] + feature_cols,
            "coefficient": coef,
        }
    )
    return selected, grid, coef_frame


def make_baseline_frame(directions: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    keep_models = [
        "p63_dlinear_h12",
        "p63_kline_ridge_h12",
        "p63_patchtst_tiny_seed2026",
        "reversal_40",
        "reversal_5",
        "p69_expanded_reversal_regime_selector",
    ]
    base = directions[directions["model"].isin(keep_models)].copy()
    return add_eval_scopes(base, args.lock_origin_date)


def write_report(
    path: Path,
    rankic_summary: pd.DataFrame,
    portfolio: pd.DataFrame,
    grid: pd.DataFrame,
    coeffs: pd.DataFrame,
) -> None:
    lines = [
        "# P70 h12 Residual Adapter",
        "",
        "The adapter is trained on pre-lock dates only. It learns residual rank corrections on top of DLinear, Ridge, or reversal_40.",
        "",
        "## Selected Hyperparameters",
        "",
        "| base | alpha | shrink | calib RankIC |",
        "|---|---:|---:|---:|",
    ]
    for base_model, group in grid.groupby("base_model", sort=False):
        best = group.sort_values("calib_mean_rank_ic", ascending=False).iloc[0]
        lines.append(
            f"| {label(base_model)} | {fmt(float(best['alpha']))} | {fmt(float(best['shrink']))} | {fmt(float(best['calib_mean_rank_ic']))} |"
        )
    lines.extend(["", "## RankIC Summary", ""])
    lines.append("| scope | model | windows | mean RankIC | positive | IR |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for row in rankic_summary.to_dict("records"):
        lines.append(
            f"| {row['scope']} | {label(row['model'])} | {int(row['window_count'])} | {fmt(float(row['mean_rank_ic']))} | {float(row['positive_rank_ic_rate']):.2%} | {fmt(float(row['rank_ic_ir']))} |"
        )
    lines.extend(["", "## Portfolio Summary", ""])
    lines.append("| scope | strategy | model | windows | mean net | positive | IR |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for row in portfolio.to_dict("records"):
        lines.append(
            f"| {row['scope']} | {row['strategy']} | {label(row['model'])} | {int(row['window_count'])} | {fmt(float(row['mean_net']))} | {float(row['positive_rate']):.2%} | {fmt(float(row['net_ir']))} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- A residual adapter is useful only if it beats the frozen P70.1 anchors on post_lock_test without worsening last20.",
            "- If residual models win on calibration but lose post-lock, the result should be treated as another regime-overfit negative result.",
            "",
            "## Largest Coefficients",
            "",
        ]
    )
    top_coef = coeffs.assign(abs_coef=coeffs["coefficient"].abs()).sort_values(["base_model", "abs_coef"], ascending=[True, False])
    lines.append("| base | feature | coefficient |")
    lines.append("|---|---|---:|")
    for row in top_coef.groupby("base_model").head(12).to_dict("records"):
        lines.append(f"| {label(row['base_model'])} | {row['feature']} | {fmt(float(row['coefficient']))} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = PROJECT_ROOT / "results" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    cost_rate = args.cost_bps / 10000.0

    directions = build_direction_panel(args)
    baseline_scoped = make_baseline_frame(directions, args)

    residual_frames: list[pd.DataFrame] = []
    grid_frames: list[pd.DataFrame] = []
    coef_frames: list[pd.DataFrame] = []
    metadata_frames: list[pd.DataFrame] = []
    for base_model in BASE_MODELS:
        panel, feature_cols, metadata = build_panel(directions, base_model, args)
        selected, grid, coef_frame = train_and_score(panel, feature_cols, base_model, args)
        selected_scoped = add_eval_scopes(selected, args.lock_origin_date)
        residual_frames.append(selected_scoped)
        grid_frames.append(grid)
        coef_frames.append(coef_frame)
        metadata["base_model"] = base_model
        metadata_frames.append(metadata)

    residual_scoped = pd.concat(residual_frames, ignore_index=True)
    compare = pd.concat([baseline_scoped, residual_scoped], ignore_index=True)
    rankic_summary = summarize_rankic(compare)
    portfolio = portfolio_summary(compare, args.top_k, cost_rate)
    grid = pd.concat(grid_frames, ignore_index=True)
    coeffs = pd.concat(coef_frames, ignore_index=True)
    metadata = pd.concat(metadata_frames, ignore_index=True)

    rankic_summary.to_csv(out_dir / f"{prefix}_rankic_summary.csv", index=False)
    portfolio.to_csv(out_dir / f"{prefix}_portfolio_summary.csv", index=False)
    grid.to_csv(out_dir / f"{prefix}_grid.csv", index=False)
    coeffs.to_csv(out_dir / f"{prefix}_coefficients.csv", index=False)
    metadata.to_csv(out_dir / f"{prefix}_feature_metadata.csv", index=False)
    residual_scoped.to_csv(out_dir / f"{prefix}_selected_directions.csv", index=False)
    write_report(out_dir / f"{prefix}_report.md", rankic_summary, portfolio, grid, coeffs)
    print(f"Wrote {out_dir / f'{prefix}_report.md'}")


if __name__ == "__main__":
    main()
