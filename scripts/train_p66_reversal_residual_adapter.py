from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


DEFAULT_FEATURE_MODELS = [
    "reversal_5",
    "reversal_12",
    "reversal_20",
    "p63_kline_ridge_h12",
    "p63_dlinear_h12",
    "p63_patchtst_tiny_seed2026",
    "p63_patchtst_tiny_seed7",
    "p63_patchtst_tiny_seed42",
    "NeoQuasar/Kronos-small",
    "NeoQuasar/Kronos-base",
    "low_vol_20",
    "high_vol_20",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P66 validation-locked reversal residual adapter.")
    parser.add_argument(
        "--directions",
        default=str(
            PROJECT_ROOT
            / "results"
            / "metrics"
            / "p64_all_a_300_h12_n24_same_window_leaderboard_directions.csv"
        ),
    )
    parser.add_argument("--base-model", default="reversal_40")
    parser.add_argument("--feature-model", action="append", default=[])
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
    parser.add_argument("--shrinks", type=float, nargs="+", default=[0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25])
    parser.add_argument("--train-window-count", type=int, default=8)
    parser.add_argument("--val-window-count", type=int, default=5)
    parser.add_argument("--min-assets", type=int, default=250)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--output-prefix", default="p66_reversal_residual_adapter")
    return parser.parse_args()


def safe_name(value: str) -> str:
    name = re.sub(r"[^0-9A-Za-z]+", "_", value).strip("_").lower()
    return name or "model"


def fmt(value: object, digits: int = 6) -> str:
    if pd.isna(value):
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def rank_ic(frame: pd.DataFrame, pred_col: str = "pred_return") -> float:
    clean = frame.dropna(subset=["true_return", pred_col])
    if clean["true_return"].nunique(dropna=True) < 2 or clean[pred_col].nunique(dropna=True) < 2:
        return float("nan")
    return float(clean["true_return"].rank(method="average").corr(clean[pred_col].rank(method="average")))


def long_short(frame: pd.DataFrame, fraction: float, pred_col: str = "pred_return") -> dict[str, float]:
    clean = frame.dropna(subset=["true_return", pred_col])
    if clean[pred_col].nunique(dropna=True) < 2:
        return {"side_count": 0, "long_short_spread": float("nan"), "top_positive_rate": float("nan")}
    ordered = clean.sort_values([pred_col, "symbol"], ascending=[False, True])
    side_count = max(1, int(np.floor(len(ordered) * fraction)))
    top = ordered.head(side_count)
    bottom = ordered.tail(side_count)
    return {
        "side_count": int(side_count),
        "long_short_spread": float(top["true_return"].mean() - bottom["true_return"].mean()),
        "top_positive_rate": float((top["true_return"] > 0).mean()),
    }


def summarize(directions: pd.DataFrame, fraction: float, min_assets: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    for (split, model, target_end), group in directions.groupby(["split", "model", "target_end"], sort=True):
        group = group.dropna(subset=["true_return", "pred_return"]).drop_duplicates("symbol")
        if len(group) < min_assets:
            continue
        rows.append(
            {
                "split": split,
                "model": model,
                "target_end": target_end,
                "asset_count": int(len(group)),
                "rank_ic": rank_ic(group),
                "directional_accuracy": float((np.sign(group["true_return"]) == np.sign(group["pred_return"])).mean()),
                **long_short(group, fraction),
            }
        )
    by_window = pd.DataFrame(rows)
    if by_window.empty:
        return by_window, pd.DataFrame()

    def ir(values: pd.Series) -> float:
        clean = values.dropna()
        std = clean.std(ddof=1)
        if clean.empty or not np.isfinite(std) or std == 0:
            return float("nan")
        return float(clean.mean() / std)

    summary = (
        by_window.groupby(["split", "model"], as_index=False)
        .agg(
            window_count=("rank_ic", "size"),
            mean_rank_ic=("rank_ic", "mean"),
            median_rank_ic=("rank_ic", "median"),
            positive_rank_ic_rate=("rank_ic", lambda x: float((x.dropna() > 0).mean()) if len(x.dropna()) else np.nan),
            rank_ic_ir=("rank_ic", ir),
            mean_long_short_spread=("long_short_spread", "mean"),
            mean_directional_accuracy=("directional_accuracy", "mean"),
            mean_asset_count=("asset_count", "mean"),
        )
        .sort_values(["split", "mean_rank_ic"], ascending=[True, False], na_position="last")
    )
    return by_window, summary


def load_directions(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["target_end"] = pd.to_datetime(frame["target_end"]).dt.strftime("%Y-%m-%d")
    frame["context_end"] = pd.to_datetime(frame["context_end"]).dt.strftime("%Y-%m-%d")
    frame["true_return"] = pd.to_numeric(frame["true_return"], errors="coerce")
    frame["pred_return"] = pd.to_numeric(frame["pred_return"], errors="coerce")
    return frame.dropna(subset=["symbol", "target_end", "model", "true_return", "pred_return"]).copy()


def normalized_by_date(frame: pd.DataFrame, value_col: str) -> pd.Series:
    return frame.groupby("target_end")[value_col].rank(method="average", pct=True) - 0.5


def assign_split_by_dates(dates: list[str], train_count: int, val_count: int) -> dict[str, str]:
    if len(dates) <= train_count + val_count:
        raise RuntimeError(
            f"Need more than train+val windows. got={len(dates)} train={train_count} val={val_count}"
        )
    split_by_date: dict[str, str] = {}
    for idx, date in enumerate(dates):
        if idx < train_count:
            split_by_date[date] = "train"
        elif idx < train_count + val_count:
            split_by_date[date] = "val"
        else:
            split_by_date[date] = "test"
    return split_by_date


def build_panel(
    frame: pd.DataFrame,
    base_model: str,
    feature_models: list[str],
    min_assets: int,
    train_count: int,
    val_count: int,
) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    base = frame[frame["model"] == base_model].copy()
    if base.empty:
        raise RuntimeError(f"Base model not found: {base_model}")
    base = base.drop_duplicates(["symbol", "target_end"])
    asset_counts = base.groupby("target_end")["symbol"].nunique().sort_index()
    valid_dates = [date for date, count in asset_counts.items() if int(count) >= min_assets]
    split_by_date = assign_split_by_dates(valid_dates, train_count, val_count)

    base = base[base["target_end"].isin(valid_dates)].copy()
    base["base_rank_score"] = normalized_by_date(base, "pred_return")
    base["true_rank"] = normalized_by_date(base, "true_return")
    panel = base[
        ["symbol", "window_id", "context_end", "target_end", "true_return", "true_rank", "base_rank_score"]
    ].copy()
    panel["split"] = panel["target_end"].map(split_by_date)
    panel["residual_target"] = panel["true_rank"] - panel["base_rank_score"]
    panel["abs_base_rank_score"] = panel["base_rank_score"].abs()
    panel["base_rank_score_sq"] = panel["base_rank_score"] ** 2

    feature_cols = ["base_rank_score", "abs_base_rank_score", "base_rank_score_sq"]
    metadata_rows: list[dict[str, object]] = []
    present_models = [model for model in feature_models if model in set(frame["model"])]
    for model in present_models:
        model_frame = frame[frame["model"] == model].drop_duplicates(["symbol", "target_end"]).copy()
        model_frame = model_frame[model_frame["target_end"].isin(valid_dates)].copy()
        if model_frame.empty:
            continue
        model_frame["model_rank_score"] = normalized_by_date(model_frame, "pred_return")
        key = safe_name(model)
        score_col = f"{key}_rank_score"
        missing_col = f"{key}_missing"
        delta_col = f"{key}_minus_base"
        merged = panel[["symbol", "target_end"]].merge(
            model_frame[["symbol", "target_end", "model_rank_score"]],
            on=["symbol", "target_end"],
            how="left",
        )
        panel[score_col] = merged["model_rank_score"].to_numpy()
        panel[missing_col] = panel[score_col].isna().astype(float)
        panel[score_col] = panel[score_col].fillna(0.0)
        panel[delta_col] = panel[score_col] - panel["base_rank_score"]
        feature_cols.extend([score_col, missing_col, delta_col])
        metadata_rows.append(
            {
                "model": model,
                "score_col": score_col,
                "missing_col": missing_col,
                "delta_col": delta_col,
                "available_rows": int(model_frame.shape[0]),
            }
        )

    def add_mean_feature(name: str, contains: list[str]) -> None:
        cols = [col for col in feature_cols if col.endswith("_rank_score") and any(token in col for token in contains)]
        if not cols:
            return
        mean_col = f"{name}_mean_rank_score"
        std_col = f"{name}_std_rank_score"
        panel[mean_col] = panel[cols].mean(axis=1)
        panel[std_col] = panel[cols].std(axis=1).fillna(0.0)
        feature_cols.extend([mean_col, std_col])

    add_mean_feature("patchtst", ["patchtst"])
    add_mean_feature("kronos", ["kronos"])
    add_mean_feature("classic_ts", ["ridge", "dlinear"])
    add_mean_feature("short_reversal", ["reversal_5", "reversal_12", "reversal_20"])

    metadata = pd.DataFrame(metadata_rows)
    return panel, list(dict.fromkeys(feature_cols)), metadata


def design_matrix(frame: pd.DataFrame, feature_cols: list[str], mean: pd.Series, std: pd.Series) -> np.ndarray:
    values = frame[feature_cols].astype(float)
    standardized = (values - mean) / std
    standardized = standardized.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return np.column_stack([np.ones(len(standardized)), standardized.to_numpy(dtype=float)])


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0.0
    lhs = x.T @ x + float(alpha) * penalty
    rhs = x.T @ y
    try:
        return np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(lhs) @ rhs


def predict_residual(
    train: pd.DataFrame,
    target: pd.DataFrame,
    feature_cols: list[str],
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, pd.Series, pd.Series]:
    mean = train[feature_cols].astype(float).mean()
    std = train[feature_cols].astype(float).std(ddof=0).replace(0.0, 1.0).fillna(1.0)
    x_train = design_matrix(train, feature_cols, mean, std)
    y_train = train["residual_target"].to_numpy(dtype=float)
    beta = fit_ridge(x_train, y_train, alpha)
    x_target = design_matrix(target, feature_cols, mean, std)
    return x_target @ beta, beta, mean, std


def make_adapter_directions(
    panel: pd.DataFrame,
    residual_pred: np.ndarray,
    shrink: float,
    model_name: str,
) -> pd.DataFrame:
    out = panel[["symbol", "window_id", "context_end", "target_end", "split", "true_return"]].copy()
    out["model"] = model_name
    out["residual_pred"] = residual_pred
    out["residual_shrink"] = float(shrink)
    out["pred_return"] = panel["base_rank_score"].to_numpy(dtype=float) + float(shrink) * residual_pred
    return out[["symbol", "window_id", "context_end", "target_end", "split", "model", "true_return", "pred_return", "residual_pred", "residual_shrink"]]


def score_model_on_dates(
    frame: pd.DataFrame,
    split_by_date: dict[str, str],
    models: list[str],
) -> pd.DataFrame:
    out = frame[frame["model"].isin(models) & frame["target_end"].isin(split_by_date)].copy()
    out["split"] = out["target_end"].map(split_by_date)
    return out


def select_locked_config(grid: pd.DataFrame) -> pd.Series:
    val = grid[grid["split"] == "val"].copy()
    if val.empty:
        raise RuntimeError("No validation grid rows.")
    return val.sort_values(
        ["mean_rank_ic", "mean_long_short_spread", "positive_rank_ic_rate", "alpha", "shrink"],
        ascending=[False, False, False, True, True],
    ).iloc[0]


def build_grid(
    panel: pd.DataFrame,
    feature_cols: list[str],
    alphas: list[float],
    shrinks: list[float],
    fraction: float,
    min_assets: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = panel[panel["split"] == "train"].copy()
    grid_dirs: list[pd.DataFrame] = []
    for alpha in alphas:
        residual_pred, _, _, _ = predict_residual(train, panel, feature_cols, alpha)
        for shrink in shrinks:
            model_name = f"p66_grid_alpha{alpha:g}_shrink{shrink:g}"
            grid_dirs.append(make_adapter_directions(panel, residual_pred, shrink, model_name))
    grid_directions = pd.concat(grid_dirs, ignore_index=True)
    _, summary = summarize(grid_directions, fraction, min_assets)
    parsed = summary.copy()
    parsed["alpha"] = parsed["model"].str.extract(r"alpha([-+0-9.eE]+)_shrink")[0].astype(float)
    parsed["shrink"] = parsed["model"].str.extract(r"shrink([-+0-9.eE]+)$")[0].astype(float)
    return grid_directions, parsed


def coefficient_table(beta: np.ndarray, feature_cols: list[str]) -> pd.DataFrame:
    rows = [{"feature": "intercept", "coefficient": float(beta[0]), "abs_coefficient": abs(float(beta[0]))}]
    for feature, coef in zip(feature_cols, beta[1:]):
        rows.append({"feature": feature, "coefficient": float(coef), "abs_coefficient": abs(float(coef))})
    return pd.DataFrame(rows).sort_values("abs_coefficient", ascending=False)


def write_report(
    path: Path,
    args: argparse.Namespace,
    panel: pd.DataFrame,
    locked: pd.Series,
    compare_summary: pd.DataFrame,
    grid_summary: pd.DataFrame,
    coefficients: pd.DataFrame,
    feature_metadata: pd.DataFrame,
) -> None:
    split_dates = (
        panel[["target_end", "split"]]
        .drop_duplicates()
        .sort_values("target_end")
        .groupby("split")["target_end"]
        .apply(list)
        .to_dict()
    )
    baseline_test = compare_summary[
        (compare_summary["split"] == "test") & (compare_summary["model"] == args.base_model)
    ]
    locked_test = compare_summary[
        (compare_summary["split"] == "test") & (compare_summary["model"] == "p66_validation_locked_residual_adapter_refit")
    ]
    if not baseline_test.empty and not locked_test.empty:
        delta = float(locked_test.iloc[0]["mean_rank_ic"] - baseline_test.iloc[0]["mean_rank_ic"])
    else:
        delta = float("nan")
    verdict = "positive" if np.isfinite(delta) and delta > 0 else "mixed/negative"

    lines = [
        "# P66 Reversal Residual Adapter",
        "",
        "P66 trains a lightweight residual adapter around the strongest P64 baseline, `reversal_40`.",
        "",
        "Protocol:",
        "",
        "```text",
        "base_score      = rank(reversal_40)",
        "residual_label  = rank(true_h12_return) - base_score",
        "residual_pred   = ridge(features from PatchTST / DLinear / Ridge / Kronos / short reversals)",
        "final_score     = base_score + shrink * residual_pred",
        "```",
        "",
        "The adapter chooses `alpha` and `shrink` only on the validation windows. The final reported test result does not choose from test windows.",
        "",
        "## Date Split",
        "",
    ]
    for split in ["train", "val", "test"]:
        dates = split_dates.get(split, [])
        lines.append(f"- {split}: {len(dates)} windows, {', '.join(dates)}")

    lines.extend(
        [
            "",
            "## Locked Hyperparameters",
            "",
            f"- selected alpha: {fmt(float(locked['alpha']))}",
            f"- selected shrink: {fmt(float(locked['shrink']))}",
            f"- validation mean RankIC: {fmt(float(locked['mean_rank_ic']))}",
            f"- test delta versus `{args.base_model}`: {fmt(delta)}",
            f"- verdict: `{verdict}`",
            "",
            "## Same-Split Comparison",
            "",
            "| split | model | windows | mean RankIC | positive rate | RankIC IR | long-short |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in compare_summary.sort_values(["split", "mean_rank_ic"], ascending=[True, False]).to_dict("records"):
        lines.append(
            "| {split} | {model} | {windows} | {rankic} | {pos} | {ir} | {spread} |".format(
                split=row["split"],
                model=row["model"],
                windows=int(row["window_count"]),
                rankic=fmt(row["mean_rank_ic"]),
                pos=f"{float(row['positive_rank_ic_rate']):.2%}" if pd.notna(row["positive_rank_ic_rate"]) else "n/a",
                ir=fmt(row["rank_ic_ir"]),
                spread=fmt(row["mean_long_short_spread"]),
            )
        )

    lines.extend(
        [
            "",
            "## Validation Grid Top Rows",
            "",
            "| alpha | shrink | val RankIC | test RankIC | val long-short |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    test_lookup = (
        grid_summary[grid_summary["split"] == "test"][["alpha", "shrink", "mean_rank_ic"]]
        .rename(columns={"mean_rank_ic": "test_mean_rank_ic"})
        .copy()
    )
    val_grid = (
        grid_summary[grid_summary["split"] == "val"]
        .merge(test_lookup, on=["alpha", "shrink"], how="left")
        .sort_values(["mean_rank_ic", "test_mean_rank_ic"], ascending=[False, False])
        .head(15)
    )
    for row in val_grid.to_dict("records"):
        lines.append(
            f"| {fmt(row['alpha'])} | {fmt(row['shrink'])} | {fmt(row['mean_rank_ic'])} | "
            f"{fmt(row.get('test_mean_rank_ic'))} | {fmt(row['mean_long_short_spread'])} |"
        )

    lines.extend(
        [
            "",
            "## Largest Coefficients",
            "",
            "| feature | coefficient |",
            "|---|---:|",
        ]
    )
    for row in coefficients.head(20).to_dict("records"):
        lines.append(f"| {row['feature']} | {fmt(row['coefficient'])} |")

    if not feature_metadata.empty:
        lines.extend(
            [
                "",
                "## Feature Coverage",
                "",
                "| model | rows | score column |",
                "|---|---:|---|",
            ]
        )
        for row in feature_metadata.to_dict("records"):
            lines.append(f"| {row['model']} | {int(row['available_rows'])} | {row['score_col']} |")

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    raw = load_directions(Path(args.directions))
    feature_models = args.feature_model or DEFAULT_FEATURE_MODELS
    panel, feature_cols, feature_metadata = build_panel(
        raw,
        args.base_model,
        feature_models,
        args.min_assets,
        args.train_window_count,
        args.val_window_count,
    )
    dates = sorted(panel["target_end"].unique())
    split_by_date = panel[["target_end", "split"]].drop_duplicates().set_index("target_end")["split"].to_dict()

    grid_directions, grid_summary = build_grid(
        panel,
        feature_cols,
        args.alphas,
        args.shrinks,
        args.long_short_fraction,
        args.min_assets,
    )
    locked = select_locked_config(grid_summary)
    alpha = float(locked["alpha"])
    shrink = float(locked["shrink"])

    train = panel[panel["split"] == "train"].copy()
    train_val = panel[panel["split"].isin(["train", "val"])].copy()
    train_only_pred, train_only_beta, _, _ = predict_residual(train, panel, feature_cols, alpha)
    refit_pred, refit_beta, _, _ = predict_residual(train_val, panel, feature_cols, alpha)

    train_only_dirs = make_adapter_directions(
        panel,
        train_only_pred,
        shrink,
        "p66_validation_locked_residual_adapter_train_only",
    )
    refit_dirs = make_adapter_directions(
        panel,
        refit_pred,
        shrink,
        "p66_validation_locked_residual_adapter_refit",
    )

    compare_models = [args.base_model] + [model for model in feature_models if model in set(raw["model"])]
    baseline_dirs = score_model_on_dates(raw, split_by_date, compare_models)
    compare_dirs = pd.concat([baseline_dirs, train_only_dirs, refit_dirs], ignore_index=True)
    compare_by_window, compare_summary = summarize(compare_dirs, args.long_short_fraction, args.min_assets)

    coefficients = coefficient_table(refit_beta, feature_cols)
    train_only_coefficients = coefficient_table(train_only_beta, feature_cols)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    paths = {
        "panel": metrics_dir / f"{prefix}_panel.csv",
        "feature_metadata": metrics_dir / f"{prefix}_feature_metadata.csv",
        "grid_summary": metrics_dir / f"{prefix}_grid_summary.csv",
        "grid_directions": metrics_dir / f"{prefix}_grid_directions.csv",
        "locked_train_only_directions": metrics_dir / f"{prefix}_locked_train_only_directions.csv",
        "locked_refit_directions": metrics_dir / f"{prefix}_locked_refit_directions.csv",
        "compare_by_window": metrics_dir / f"{prefix}_compare_by_window.csv",
        "compare_summary": metrics_dir / f"{prefix}_compare_summary.csv",
        "coefficients": metrics_dir / f"{prefix}_coefficients.csv",
        "train_only_coefficients": metrics_dir / f"{prefix}_train_only_coefficients.csv",
        "report": metrics_dir / f"{prefix}_report.md",
    }
    panel.to_csv(paths["panel"], index=False)
    feature_metadata.to_csv(paths["feature_metadata"], index=False)
    grid_summary.to_csv(paths["grid_summary"], index=False)
    grid_directions.to_csv(paths["grid_directions"], index=False)
    train_only_dirs.to_csv(paths["locked_train_only_directions"], index=False)
    refit_dirs.to_csv(paths["locked_refit_directions"], index=False)
    compare_by_window.to_csv(paths["compare_by_window"], index=False)
    compare_summary.to_csv(paths["compare_summary"], index=False)
    coefficients.to_csv(paths["coefficients"], index=False)
    train_only_coefficients.to_csv(paths["train_only_coefficients"], index=False)
    write_report(paths["report"], args, panel, locked, compare_summary, grid_summary, coefficients, feature_metadata)

    for path in paths.values():
        print(f"wrote {path}")
    print("dates:", ", ".join(dates))
    print(compare_summary.sort_values(["split", "mean_rank_ic"], ascending=[True, False]).to_string(index=False))


if __name__ == "__main__":
    main()
