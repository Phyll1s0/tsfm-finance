from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build P63 h12 apples-to-apples same-window leaderboard.")
    parser.add_argument(
        "--reference-directions",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p60_all_a_300_kronos_base_h12_n8_directions.csv"),
        help="Kronos calendar directions defining the benchmark symbol/context_end keys.",
    )
    parser.add_argument(
        "--baseline-directions",
        nargs="*",
        default=[
            str(PROJECT_ROOT / "results" / "metrics" / "p63_all_a_300_kronos_base_h12_n8_same_window_baselines_directions.csv"),
        ],
        help="Already same-window directions, usually simple rules plus Kronos-base.",
    )
    parser.add_argument(
        "--kronos-directions",
        nargs="*",
        default=[
            str(PROJECT_ROOT / "results" / "metrics" / "p60_all_a_300_kronos_small_h12_n8_directions.csv"),
            str(PROJECT_ROOT / "results" / "metrics" / "p60_all_a_300_kronos_base_h12_n8_directions.csv"),
        ],
        help="Raw Kronos calendar directions to align to the reference keys.",
    )
    parser.add_argument(
        "--extra-directions",
        nargs="*",
        default=[],
        help="Extra model directions as path or label=path. Expected P51/P63 format with origin_date/pred_score.",
    )
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--min-assets", type=int, default=250)
    parser.add_argument("--output-prefix", default="p63_all_a_300_h12_same_window_leaderboard")
    return parser.parse_args()


def read_reference(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["context_end"] = pd.to_datetime(frame["context_end"]).dt.strftime("%Y-%m-%d")
    frame["target_end"] = pd.to_datetime(frame["target_end"]).dt.strftime("%Y-%m-%d")
    frame["true_return"] = pd.to_numeric(frame["true_return"], errors="coerce")
    frame = frame.dropna(subset=["symbol", "context_end", "target_end", "true_return"])
    return frame[["symbol", "window_id", "context_end", "target_end", "true_return"]].drop_duplicates(
        ["symbol", "context_end"]
    )


def normalize_same_window(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["context_end"] = pd.to_datetime(frame["context_end"]).dt.strftime("%Y-%m-%d")
    frame["target_end"] = pd.to_datetime(frame["target_end"]).dt.strftime("%Y-%m-%d")
    frame["true_return"] = pd.to_numeric(frame["true_return"], errors="coerce")
    frame["pred_return"] = pd.to_numeric(frame["pred_return"], errors="coerce")
    return frame[["symbol", "window_id", "context_end", "target_end", "model", "true_return", "pred_return"]]


def normalize_kronos(path: Path, reference: pd.DataFrame) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame[frame["model"].astype(str).str.contains("Kronos", na=False)].copy()
    if frame.empty:
        return pd.DataFrame()
    frame["context_end"] = pd.to_datetime(frame["context_end"]).dt.strftime("%Y-%m-%d")
    frame["pred_return"] = pd.to_numeric(frame["pred_return"], errors="coerce")
    frame = frame[["symbol", "context_end", "model", "pred_return"]].drop_duplicates(["symbol", "context_end", "model"])
    return reference.merge(frame, on=["symbol", "context_end"], how="inner")


def parse_labeled_path(spec: str) -> tuple[str | None, Path]:
    if "=" not in spec:
        return None, Path(spec)
    label, path = spec.split("=", 1)
    label = label.strip()
    return label or None, Path(path)


def normalize_extra(spec: str, reference: pd.DataFrame, horizon: int) -> pd.DataFrame:
    label, path = parse_labeled_path(spec)
    frame = pd.read_csv(path)
    if "split" in frame.columns:
        frame = frame[frame["split"].astype(str) == "test"].copy()
    if "horizon" in frame.columns:
        frame = frame[pd.to_numeric(frame["horizon"], errors="coerce") == int(horizon)].copy()
    if frame.empty:
        return pd.DataFrame()
    if "origin_date" not in frame.columns or "pred_score" not in frame.columns:
        raise ValueError(f"extra directions must include origin_date and pred_score: {path}")
    frame["context_end"] = pd.to_datetime(frame["origin_date"]).dt.strftime("%Y-%m-%d")
    frame["pred_return"] = pd.to_numeric(frame["pred_score"], errors="coerce")
    if label is None:
        if "model" in frame.columns and frame["model"].notna().any():
            frame["model"] = frame["model"].astype(str)
        else:
            frame["model"] = path.stem.replace("_directions", "")
    else:
        frame["model"] = label
    frame = frame[["symbol", "context_end", "model", "pred_return"]].drop_duplicates(["symbol", "context_end", "model"])
    return reference.merge(frame, on=["symbol", "context_end"], how="inner")


def rank_ic(frame: pd.DataFrame) -> float:
    if frame["true_return"].nunique(dropna=True) < 2 or frame["pred_return"].nunique(dropna=True) < 2:
        return float("nan")
    return float(frame["true_return"].rank(method="average").corr(frame["pred_return"].rank(method="average")))


def long_short(frame: pd.DataFrame, fraction: float) -> dict[str, float]:
    if frame["pred_return"].nunique(dropna=True) < 2:
        return {
            "side_count": 0,
            "top_mean_true_return": float("nan"),
            "bottom_mean_true_return": float("nan"),
            "long_short_spread": float("nan"),
            "top_positive_rate": float("nan"),
        }
    ordered = frame.sort_values(["pred_return", "symbol"], ascending=[False, True])
    side_count = max(1, int(np.floor(len(ordered) * fraction)))
    top = ordered.head(side_count)
    bottom = ordered.tail(side_count)
    return {
        "side_count": int(side_count),
        "top_mean_true_return": float(top["true_return"].mean()),
        "bottom_mean_true_return": float(bottom["true_return"].mean()),
        "long_short_spread": float(top["true_return"].mean() - bottom["true_return"].mean()),
        "top_positive_rate": float((top["true_return"] > 0).mean()),
    }


def summarize(directions: pd.DataFrame, fraction: float, min_assets: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    for (model, target_end), group in directions.groupby(["model", "target_end"], sort=True):
        group = group.dropna(subset=["true_return", "pred_return"]).drop_duplicates("symbol")
        if len(group) < min_assets:
            continue
        rows.append(
            {
                "model": model,
                "target_end": target_end,
                "asset_count": int(len(group)),
                "rank_ic": rank_ic(group),
                "directional_accuracy": float(
                    (np.sign(group["true_return"]) == np.sign(group["pred_return"])).mean()
                ),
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
        by_window.groupby("model", as_index=False)
        .agg(
            window_count=("rank_ic", "size"),
            valid_rank_ic_count=("rank_ic", "count"),
            mean_rank_ic=("rank_ic", "mean"),
            median_rank_ic=("rank_ic", "median"),
            positive_rank_ic_rate=("rank_ic", lambda x: float((x.dropna() > 0).mean()) if len(x.dropna()) else np.nan),
            rank_ic_ir=("rank_ic", ir),
            mean_long_short_spread=("long_short_spread", "mean"),
            mean_directional_accuracy=("directional_accuracy", "mean"),
            mean_asset_count=("asset_count", "mean"),
        )
        .sort_values("mean_rank_ic", ascending=False, na_position="last")
    )
    return by_window, summary


def write_report(path: Path, summary: pd.DataFrame, by_window: pd.DataFrame, args: argparse.Namespace) -> None:
    lines = [
        "# P63 h12 Same-window Leaderboard",
        "",
        "This table forces all compared models onto the same all-A 300 h12 calendar windows.",
        "",
        f"- reference directions: `{args.reference_directions}`",
        f"- min_assets: {args.min_assets}",
        f"- long_short_fraction: {args.long_short_fraction:g}",
        "",
        "| model | windows | mean RankIC | positive rate | RankIC IR | long-short spread | direction acc. | mean assets |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.to_dict("records"):
        lines.append(
            "| {model} | {windows} | {rankic:.6f} | {pos:.2%} | {ir:.6f} | {spread:.6f} | {acc:.2%} | {assets:.1f} |".format(
                model=row["model"],
                windows=int(row["window_count"]),
                rankic=float(row["mean_rank_ic"]) if pd.notna(row["mean_rank_ic"]) else float("nan"),
                pos=float(row["positive_rank_ic_rate"]) if pd.notna(row["positive_rank_ic_rate"]) else float("nan"),
                ir=float(row["rank_ic_ir"]) if pd.notna(row["rank_ic_ir"]) else float("nan"),
                spread=float(row["mean_long_short_spread"]) if pd.notna(row["mean_long_short_spread"]) else float("nan"),
                acc=float(row["mean_directional_accuracy"]) if pd.notna(row["mean_directional_accuracy"]) else float("nan"),
                assets=float(row["mean_asset_count"]) if pd.notna(row["mean_asset_count"]) else float("nan"),
            )
        )
    lines.extend(
        [
            "",
            "## By-window",
            "",
            "| target_end | model | assets | RankIC | long-short spread |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in by_window.sort_values(["target_end", "model"]).to_dict("records"):
        lines.append(
            "| {date} | {model} | {assets} | {rankic:.6f} | {spread:.6f} |".format(
                date=row["target_end"],
                model=row["model"],
                assets=int(row["asset_count"]),
                rankic=float(row["rank_ic"]) if pd.notna(row["rank_ic"]) else float("nan"),
                spread=float(row["long_short_spread"]) if pd.notna(row["long_short_spread"]) else float("nan"),
            )
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    reference = read_reference(Path(args.reference_directions))
    frames: list[pd.DataFrame] = []
    for spec in args.baseline_directions:
        path = Path(spec)
        if path.exists():
            frames.append(normalize_same_window(path))
    for spec in args.kronos_directions:
        path = Path(spec)
        if path.exists():
            frames.append(normalize_kronos(path, reference))
    for spec in args.extra_directions:
        _, path = parse_labeled_path(spec)
        if path.exists():
            frames.append(normalize_extra(spec, reference, args.horizon))
    if not frames:
        raise RuntimeError("no directions available for P63 leaderboard")
    directions = pd.concat([frame for frame in frames if not frame.empty], ignore_index=True)
    directions = directions.dropna(subset=["true_return", "pred_return"])
    directions = directions.drop_duplicates(["symbol", "context_end", "model"], keep="last")
    by_window, summary = summarize(directions, args.long_short_fraction, args.min_assets)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    directions.to_csv(metrics_dir / f"{prefix}_directions.csv", index=False)
    by_window.to_csv(metrics_dir / f"{prefix}_rankic.csv", index=False)
    summary.to_csv(metrics_dir / f"{prefix}_summary.csv", index=False)
    write_report(metrics_dir / f"{prefix}_report.md", summary, by_window, args)
    print(summary.to_string(index=False))
    print(f"wrote {metrics_dir / (prefix + '_report.md')}")


if __name__ == "__main__":
    main()
