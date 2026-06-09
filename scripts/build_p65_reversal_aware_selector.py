from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


DEFAULT_CANDIDATES = [
    "reversal_40",
    "reversal_5",
    "p63_kline_ridge_h12",
    "p63_dlinear_h12",
    "p63_patchtst_tiny_seed2026",
    "p63_patchtst_tiny_seed7",
    "NeoQuasar/Kronos-small",
    "NeoQuasar/Kronos-base",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P65 reversal-aware rolling selector audit for h12 same-window benchmark.")
    parser.add_argument(
        "--directions",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p64_all_a_300_h12_n24_same_window_leaderboard_directions.csv"),
    )
    parser.add_argument("--candidate", action="append", default=[], help="Candidate model name. Defaults to P64 key models.")
    parser.add_argument("--lookbacks", type=int, nargs="+", default=[3, 5, 8])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--min-assets", type=int, default=250)
    parser.add_argument("--output-prefix", default="p65_reversal_aware_selector")
    return parser.parse_args()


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


def summarize_directions(directions: pd.DataFrame, fraction: float, min_assets: int) -> tuple[pd.DataFrame, pd.DataFrame]:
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


def load_directions(path: Path, candidates: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["target_end"] = pd.to_datetime(frame["target_end"]).dt.strftime("%Y-%m-%d")
    frame["context_end"] = pd.to_datetime(frame["context_end"]).dt.strftime("%Y-%m-%d")
    frame["true_return"] = pd.to_numeric(frame["true_return"], errors="coerce")
    frame["pred_return"] = pd.to_numeric(frame["pred_return"], errors="coerce")
    frame = frame.dropna(subset=["symbol", "target_end", "model", "true_return", "pred_return"])
    present = [candidate for candidate in candidates if candidate in set(frame["model"])]
    if not present:
        raise RuntimeError("No requested candidate models found in directions.")
    return frame[frame["model"].isin(present)].copy()


def choose_from_history(history: pd.DataFrame, candidates: list[str], score: str) -> str | None:
    if history.empty:
        return None
    rows: list[dict[str, object]] = []
    for candidate in candidates:
        values = history[history["model"] == candidate]["rank_ic"].dropna()
        spreads = history[history["model"] == candidate]["long_short_spread"].dropna()
        if values.empty:
            continue
        if score == "mean_rankic":
            metric = float(values.mean())
        elif score == "rankic_ir":
            std = float(values.std(ddof=1))
            metric = float(values.mean() / std) if np.isfinite(std) and std > 0 else float(values.mean())
        elif score == "mean_long_short":
            metric = float(spreads.mean()) if not spreads.empty else float("-inf")
        else:
            raise ValueError(f"unknown score: {score}")
        rows.append({"model": candidate, "metric": metric, "mean_rank_ic": float(values.mean())})
    if not rows:
        return None
    table = pd.DataFrame(rows).sort_values(["metric", "mean_rank_ic", "model"], ascending=[False, False, True])
    return str(table.iloc[0]["model"])


def build_selector_directions(
    directions: pd.DataFrame,
    by_window: pd.DataFrame,
    candidates: list[str],
    lookback: int,
    warmup: int,
    score: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = sorted(by_window["target_end"].unique())
    selected_frames: list[pd.DataFrame] = []
    choices: list[dict[str, object]] = []
    selector_name = f"rolling_{score}_lb{lookback}_warm{warmup}"
    for index, target_end in enumerate(dates):
        prior_dates = dates[max(0, index - lookback) : index]
        if len(prior_dates) < warmup:
            continue
        history = by_window[by_window["target_end"].isin(prior_dates)]
        chosen = choose_from_history(history, candidates, score)
        if chosen is None:
            continue
        current = directions[(directions["target_end"] == target_end) & (directions["model"] == chosen)].copy()
        if current.empty:
            continue
        current["source_model"] = chosen
        current["model"] = selector_name
        selected_frames.append(current)
        choices.append(
            {
                "selector": selector_name,
                "target_end": target_end,
                "lookback": lookback,
                "warmup": warmup,
                "score": score,
                "chosen_model": chosen,
                "history_dates": ",".join(prior_dates),
            }
        )
    selected = pd.concat(selected_frames, ignore_index=True) if selected_frames else pd.DataFrame()
    return selected, pd.DataFrame(choices)


def build_oracle_directions(directions: pd.DataFrame, by_window: pd.DataFrame, candidates: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected_frames: list[pd.DataFrame] = []
    choices: list[dict[str, object]] = []
    for target_end, group in by_window[by_window["model"].isin(candidates)].groupby("target_end", sort=True):
        best = group.sort_values(["rank_ic", "long_short_spread", "model"], ascending=[False, False, True]).iloc[0]
        chosen = str(best["model"])
        current = directions[(directions["target_end"] == target_end) & (directions["model"] == chosen)].copy()
        if current.empty:
            continue
        current["source_model"] = chosen
        current["model"] = "nondeployable_oracle_best_per_window"
        selected_frames.append(current)
        choices.append(
            {
                "selector": "nondeployable_oracle_best_per_window",
                "target_end": target_end,
                "lookback": 0,
                "warmup": 0,
                "score": "current_rankic_oracle",
                "chosen_model": chosen,
                "history_dates": "",
            }
        )
    selected = pd.concat(selected_frames, ignore_index=True) if selected_frames else pd.DataFrame()
    return selected, pd.DataFrame(choices)


def summarize_choices(choices: pd.DataFrame) -> pd.DataFrame:
    if choices.empty:
        return pd.DataFrame()
    rows: list[dict[str, object]] = []
    for selector, group in choices.groupby("selector", sort=True):
        counts = Counter(group["chosen_model"].astype(str))
        rows.append(
            {
                "selector": selector,
                "window_count": int(len(group)),
                "chosen_counts": "; ".join(f"{model}:{count}" for model, count in sorted(counts.items())),
            }
        )
    return pd.DataFrame(rows)


def common_date_fixed_summary(
    fixed_by_window: pd.DataFrame,
    choices: pd.DataFrame,
    candidates: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for selector, group in choices.groupby("selector", sort=True):
        dates = set(group["target_end"])
        sub = fixed_by_window[(fixed_by_window["target_end"].isin(dates)) & (fixed_by_window["model"].isin(candidates))]
        for model, model_rows in sub.groupby("model", sort=True):
            values = model_rows["rank_ic"].dropna()
            spreads = model_rows["long_short_spread"].dropna()
            rows.append(
                {
                    "selector": selector,
                    "fixed_model": model,
                    "window_count": int(len(model_rows)),
                    "mean_rank_ic": float(values.mean()) if not values.empty else float("nan"),
                    "positive_rank_ic_rate": float((values > 0).mean()) if not values.empty else float("nan"),
                    "mean_long_short_spread": float(spreads.mean()) if not spreads.empty else float("nan"),
                }
            )
    return pd.DataFrame(rows).sort_values(["selector", "mean_rank_ic"], ascending=[True, False])


def fmt(value: object, digits: int = 6) -> str:
    if pd.isna(value):
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_report(
    path: Path,
    fixed_summary: pd.DataFrame,
    selector_summary: pd.DataFrame,
    choice_summary: pd.DataFrame,
    common_fixed: pd.DataFrame,
    by_window: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    lines = [
        "# P65 Reversal-aware Rolling Selector Audit",
        "",
        f"Directions: `{args.directions}`",
        "",
        "This audit tests whether a deployable rolling selector can beat the strong `reversal_40` baseline without looking at future labels.",
        "",
        "## Fixed Candidates",
        "",
        "| model | windows | mean RankIC | positive rate | RankIC IR | long-short | direction acc. |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in fixed_summary.head(16).to_dict("records"):
        lines.append(
            "| {model} | {windows} | {rankic} | {pos} | {ir} | {spread} | {acc} |".format(
                model=row["model"],
                windows=int(row["window_count"]),
                rankic=fmt(row["mean_rank_ic"]),
                pos=f"{float(row['positive_rank_ic_rate']):.2%}" if pd.notna(row["positive_rank_ic_rate"]) else "n/a",
                ir=fmt(row["rank_ic_ir"]),
                spread=fmt(row["mean_long_short_spread"]),
                acc=f"{float(row['mean_directional_accuracy']):.2%}" if pd.notna(row["mean_directional_accuracy"]) else "n/a",
            )
        )

    lines.extend(
        [
            "",
            "## Rolling Selectors",
            "",
            "| selector | windows | mean RankIC | positive rate | RankIC IR | long-short | chosen models |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    choice_map = {row["selector"]: row["chosen_counts"] for row in choice_summary.to_dict("records")}
    selector_sorted = selector_summary.sort_values("mean_rank_ic", ascending=False, na_position="last")
    for row in selector_sorted.to_dict("records"):
        lines.append(
            "| {model} | {windows} | {rankic} | {pos} | {ir} | {spread} | {choices} |".format(
                model=row["model"],
                windows=int(row["window_count"]),
                rankic=fmt(row["mean_rank_ic"]),
                pos=f"{float(row['positive_rank_ic_rate']):.2%}" if pd.notna(row["positive_rank_ic_rate"]) else "n/a",
                ir=fmt(row["rank_ic_ir"]),
                spread=fmt(row["mean_long_short_spread"]),
                choices=choice_map.get(row["model"], ""),
            )
        )

    lines.extend(
        [
            "",
            "## Same-date Fixed Baselines For Each Selector",
            "",
            "The rolling selectors start after warmup, so fixed candidates are also recomputed on each selector's exact evaluation dates.",
            "",
            "| selector | fixed model | windows | mean RankIC | positive rate | long-short |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in common_fixed.head(80).to_dict("records"):
        lines.append(
            "| {selector} | {model} | {windows} | {rankic} | {pos} | {spread} |".format(
                selector=row["selector"],
                model=row["fixed_model"],
                windows=int(row["window_count"]),
                rankic=fmt(row["mean_rank_ic"]),
                pos=f"{float(row['positive_rank_ic_rate']):.2%}" if pd.notna(row["positive_rank_ic_rate"]) else "n/a",
                spread=fmt(row["mean_long_short_spread"]),
            )
        )

    lines.extend(
        [
            "",
            "## By-window Diagnostic",
            "",
            "| target_end | model | RankIC | long-short |",
            "|---|---|---:|---:|",
        ]
    )
    key_models = ["reversal_40", "p63_kline_ridge_h12", "p63_dlinear_h12", "p63_patchtst_tiny_seed2026", "NeoQuasar/Kronos-small", "NeoQuasar/Kronos-base"]
    diagnostic = by_window[by_window["model"].isin(key_models)].sort_values(["target_end", "model"])
    for row in diagnostic.to_dict("records"):
        lines.append(
            "| {date} | {model} | {rankic} | {spread} |".format(
                date=row["target_end"],
                model=row["model"],
                rankic=fmt(row["rank_ic"]),
                spread=fmt(row["long_short_spread"]),
            )
        )

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    candidates = args.candidate or DEFAULT_CANDIDATES
    directions = load_directions(Path(args.directions), candidates)
    candidates = [candidate for candidate in candidates if candidate in set(directions["model"])]

    by_window, fixed_summary = summarize_directions(directions, args.long_short_fraction, args.min_assets)

    selector_frames: list[pd.DataFrame] = []
    choice_frames: list[pd.DataFrame] = []
    for lookback in args.lookbacks:
        for score in ["mean_rankic", "rankic_ir", "mean_long_short"]:
            selected, choices = build_selector_directions(
                directions=directions,
                by_window=by_window,
                candidates=candidates,
                lookback=int(lookback),
                warmup=int(args.warmup),
                score=score,
            )
            if not selected.empty:
                selector_frames.append(selected)
                choice_frames.append(choices)

    oracle, oracle_choices = build_oracle_directions(directions, by_window, candidates)
    if not oracle.empty:
        selector_frames.append(oracle)
        choice_frames.append(oracle_choices)

    selector_directions = pd.concat(selector_frames, ignore_index=True) if selector_frames else pd.DataFrame()
    choices = pd.concat(choice_frames, ignore_index=True) if choice_frames else pd.DataFrame()
    selector_by_window, selector_summary = summarize_directions(
        selector_directions, args.long_short_fraction, args.min_assets
    )
    choice_summary = summarize_choices(choices)
    common_fixed = common_date_fixed_summary(by_window, choices, candidates)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    paths = {
        "fixed_by_window": metrics_dir / f"{prefix}_fixed_by_window.csv",
        "fixed_summary": metrics_dir / f"{prefix}_fixed_summary.csv",
        "selector_directions": metrics_dir / f"{prefix}_selector_directions.csv",
        "selector_by_window": metrics_dir / f"{prefix}_selector_by_window.csv",
        "selector_summary": metrics_dir / f"{prefix}_selector_summary.csv",
        "choices": metrics_dir / f"{prefix}_choices.csv",
        "choice_summary": metrics_dir / f"{prefix}_choice_summary.csv",
        "common_fixed": metrics_dir / f"{prefix}_same_date_fixed_summary.csv",
        "report": metrics_dir / f"{prefix}_report.md",
    }
    by_window.to_csv(paths["fixed_by_window"], index=False)
    fixed_summary.to_csv(paths["fixed_summary"], index=False)
    selector_directions.to_csv(paths["selector_directions"], index=False)
    selector_by_window.to_csv(paths["selector_by_window"], index=False)
    selector_summary.to_csv(paths["selector_summary"], index=False)
    choices.to_csv(paths["choices"], index=False)
    choice_summary.to_csv(paths["choice_summary"], index=False)
    common_fixed.to_csv(paths["common_fixed"], index=False)
    write_report(paths["report"], fixed_summary, selector_summary, choice_summary, common_fixed, by_window, args)
    for path in paths.values():
        print(f"wrote {path}")
    if not selector_summary.empty:
        print(selector_summary.sort_values("mean_rank_ic", ascending=False).head(12).to_string(index=False))


if __name__ == "__main__":
    main()
