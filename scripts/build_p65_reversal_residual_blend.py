from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


DEFAULT_CANDIDATES = [
    "p63_kline_ridge_h12",
    "p63_dlinear_h12",
    "p63_patchtst_tiny_seed2026",
    "p63_patchtst_tiny_seed7",
    "NeoQuasar/Kronos-small",
    "NeoQuasar/Kronos-base",
    "reversal_5",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P65 validation-locked reversal residual blend audit.")
    parser.add_argument(
        "--directions",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p64_all_a_300_h12_n24_same_window_leaderboard_directions.csv"),
    )
    parser.add_argument("--base-model", default="reversal_40")
    parser.add_argument("--candidate", action="append", default=[])
    parser.add_argument("--weights", type=float, nargs="+", default=[-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
    parser.add_argument("--dev-window-count", type=int, default=11)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--min-assets", type=int, default=250)
    parser.add_argument("--output-prefix", default="p65_reversal_residual_blend")
    return parser.parse_args()


def rank_ic(frame: pd.DataFrame) -> float:
    if frame["true_return"].nunique(dropna=True) < 2 or frame["pred_return"].nunique(dropna=True) < 2:
        return float("nan")
    return float(frame["true_return"].rank(method="average").corr(frame["pred_return"].rank(method="average")))


def long_short(frame: pd.DataFrame, fraction: float) -> dict[str, float]:
    if frame["pred_return"].nunique(dropna=True) < 2:
        return {"side_count": 0, "long_short_spread": float("nan"), "top_positive_rate": float("nan")}
    ordered = frame.sort_values(["pred_return", "symbol"], ascending=[False, True])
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


def assign_split(frame: pd.DataFrame, dev_window_count: int) -> pd.DataFrame:
    dates = sorted(frame["target_end"].unique())
    dev_dates = set(dates[:dev_window_count])
    out = frame.copy()
    out["split"] = np.where(out["target_end"].isin(dev_dates), "dev", "test")
    return out


def normalized_signal(frame: pd.DataFrame, score_col: str) -> pd.Series:
    return frame.groupby("target_end")[score_col].rank(method="average", pct=True) - 0.5


def build_blends(frame: pd.DataFrame, base_model: str, candidates: list[str], weights: list[float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = frame[frame["model"] == base_model].copy()
    if base.empty:
        raise RuntimeError(f"base model not found: {base_model}")
    base = base[["symbol", "window_id", "context_end", "target_end", "true_return", "pred_return"]].rename(
        columns={"pred_return": "base_pred"}
    )
    base["base_rank_score"] = normalized_signal(base, "base_pred")

    blend_frames: list[pd.DataFrame] = []
    config_rows: list[dict[str, object]] = []
    for candidate in candidates:
        cand = frame[frame["model"] == candidate].copy()
        if cand.empty:
            continue
        cand = cand[["symbol", "target_end", "pred_return"]].rename(columns={"pred_return": "candidate_pred"})
        cand["candidate_rank_score"] = normalized_signal(cand, "candidate_pred")
        merged = base.merge(cand[["symbol", "target_end", "candidate_rank_score"]], on=["symbol", "target_end"], how="inner")
        for weight in weights:
            out = merged.copy()
            out["candidate_model"] = candidate
            out["residual_weight"] = float(weight)
            out["model"] = f"blend_{candidate}_w{weight:g}"
            out["pred_return"] = out["base_rank_score"] + float(weight) * out["candidate_rank_score"]
            blend_frames.append(
                out[
                    [
                        "symbol",
                        "window_id",
                        "context_end",
                        "target_end",
                        "model",
                        "true_return",
                        "pred_return",
                        "candidate_model",
                        "residual_weight",
                    ]
                ]
            )
            config_rows.append({"model": f"blend_{candidate}_w{weight:g}", "candidate_model": candidate, "residual_weight": float(weight)})
    blends = pd.concat(blend_frames, ignore_index=True) if blend_frames else pd.DataFrame()
    return blends, pd.DataFrame(config_rows).drop_duplicates()


def best_dev_config(summary: pd.DataFrame, configs: pd.DataFrame) -> pd.Series:
    dev = summary[summary["split"] == "dev"].merge(configs, on="model", how="inner")
    if dev.empty:
        raise RuntimeError("No dev blend rows available.")
    return dev.sort_values(
        ["mean_rank_ic", "mean_long_short_spread", "positive_rank_ic_rate", "model"],
        ascending=[False, False, False, True],
    ).iloc[0]


def fmt(value: object, digits: int = 6) -> str:
    if pd.isna(value):
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_report(
    path: Path,
    args: argparse.Namespace,
    locked_config: pd.Series,
    summary: pd.DataFrame,
    grid_summary: pd.DataFrame,
) -> None:
    lines = [
        "# P65 Reversal Residual Blend",
        "",
        "This audit locks a rank-normalized residual blend on the dev windows, then evaluates it on later test windows.",
        "",
        "Formula:",
        "",
        "```text",
        "score = rank(reversal_40) + w * rank(candidate_model)",
        "```",
        "",
        "Locked config:",
        "",
        f"- candidate_model: `{locked_config['candidate_model']}`",
        f"- residual_weight: `{locked_config['residual_weight']}`",
        f"- dev mean RankIC: {float(locked_config['mean_rank_ic']):.6f}",
        "",
        "## Locked Blend Versus Baselines",
        "",
        "| split | model | windows | mean RankIC | positive rate | RankIC IR | long-short |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    display = summary.sort_values(["split", "mean_rank_ic"], ascending=[True, False])
    for row in display.to_dict("records"):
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
            "## Top Dev Grid Rows",
            "",
            "| model | candidate | weight | dev RankIC | test RankIC |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in grid_summary.head(20).to_dict("records"):
        lines.append(
            "| {model} | {candidate} | {weight} | {dev} | {test} |".format(
                model=row["model"],
                candidate=row["candidate_model"],
                weight=fmt(row["residual_weight"], digits=2),
                dev=fmt(row["dev_mean_rank_ic"]),
                test=fmt(row.get("test_mean_rank_ic")),
            )
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    raw = assign_split(load_directions(Path(args.directions)), args.dev_window_count)
    candidates = args.candidate or DEFAULT_CANDIDATES
    present = [candidate for candidate in candidates if candidate in set(raw["model"])]

    blends, configs = build_blends(raw, args.base_model, present, args.weights)
    blends = assign_split(blends, args.dev_window_count)
    blend_by_window, blend_summary = summarize(blends, args.long_short_fraction, args.min_assets)
    locked = best_dev_config(blend_summary, configs)
    locked_model = str(locked["model"])

    fixed_models = [args.base_model] + present
    fixed = raw[raw["model"].isin(fixed_models)].copy()
    locked_rows = blends[blends["model"] == locked_model].copy()
    locked_rows["model"] = "validation_locked_reversal_residual_blend"
    compare = pd.concat([fixed, locked_rows], ignore_index=True)
    compare_by_window, compare_summary = summarize(compare, args.long_short_fraction, args.min_assets)

    dev_grid = blend_summary[blend_summary["split"] == "dev"][["model", "mean_rank_ic"]].rename(
        columns={"mean_rank_ic": "dev_mean_rank_ic"}
    )
    test_grid = blend_summary[blend_summary["split"] == "test"][["model", "mean_rank_ic"]].rename(
        columns={"mean_rank_ic": "test_mean_rank_ic"}
    )
    grid_summary = (
        configs.merge(dev_grid, on="model", how="left")
        .merge(test_grid, on="model", how="left")
        .sort_values(["dev_mean_rank_ic", "test_mean_rank_ic"], ascending=[False, False], na_position="last")
    )

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    paths = {
        "blend_by_window": metrics_dir / f"{prefix}_blend_by_window.csv",
        "blend_summary": metrics_dir / f"{prefix}_blend_summary.csv",
        "grid_summary": metrics_dir / f"{prefix}_grid_summary.csv",
        "locked_directions": metrics_dir / f"{prefix}_locked_directions.csv",
        "compare_by_window": metrics_dir / f"{prefix}_compare_by_window.csv",
        "compare_summary": metrics_dir / f"{prefix}_compare_summary.csv",
        "report": metrics_dir / f"{prefix}_report.md",
    }
    blend_by_window.to_csv(paths["blend_by_window"], index=False)
    blend_summary.to_csv(paths["blend_summary"], index=False)
    grid_summary.to_csv(paths["grid_summary"], index=False)
    locked_rows.to_csv(paths["locked_directions"], index=False)
    compare_by_window.to_csv(paths["compare_by_window"], index=False)
    compare_summary.to_csv(paths["compare_summary"], index=False)
    write_report(paths["report"], args, locked, compare_summary, grid_summary)
    for path in paths.values():
        print(f"wrote {path}")
    print(compare_summary.sort_values(["split", "mean_rank_ic"], ascending=[True, False]).to_string(index=False))


if __name__ == "__main__":
    main()
