from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd

from build_p21c_rank_ensemble_benchmark import build_locked_selection


METRICS = PROJECT_ROOT / "results" / "metrics"
CONFIGS = PROJECT_ROOT / "configs"

MANIFEST = CONFIGS / "stock_universes.csv"
OUT_SELECTION = METRICS / "p25_frozen_aware_calibration_selection.csv"
OUT_CANDIDATES = METRICS / "p25_frozen_aware_calibration_candidates.csv"
OUT_WINDOWS = METRICS / "p25_frozen_aware_calibration_window_rankic.csv"
OUT_THEME = METRICS / "p25_frozen_aware_theme_regime_split.csv"
OUT_SUMMARY = METRICS / "p25_frozen_aware_calibration_summary.csv"
OUT_REPORT = METRICS / "p25_frozen_aware_calibration_report.md"
OUT_BASELINE_DIRECTIONS = METRICS / "p25_p21c_baseline_directions.csv"
OUT_DIRECTIONS = METRICS / "p25_frozen_aware_calibration_directions.csv"

PSEUDO_START = pd.Timestamp("2025-04-01")
FROZEN_START = pd.Timestamp("2025-10-01")
HORIZONS = [5, 20, 30]
BLEND_WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]
RAW_THEME_WEIGHTS = [-0.5, -0.25, 0.25, 0.5]


def fmt(value: object, digits: int = 6) -> str:
    if value is None or pd.isna(value):
        return "nan"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def markdown_table(frame: pd.DataFrame, columns: list[str], max_rows: int | None = None) -> str:
    if frame.empty:
        return "(empty)"
    data = frame[columns].head(max_rows).copy() if max_rows else frame[columns].copy()
    lines = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in data.iterrows():
        lines.append("|" + "|".join(fmt(row[col]) for col in columns) + "|")
    return "\n".join(lines)


def centered_rank(values: pd.Series) -> pd.Series:
    return values.rank(method="average", pct=True) - 0.5


def zscore(values: pd.Series) -> pd.Series:
    std = values.std(ddof=0)
    if pd.isna(std) or std == 0:
        return values * 0.0
    return (values - values.mean()) / std


def rank_ic(frame: pd.DataFrame, true_col: str = "true_return", score_col: str = "score") -> float:
    clean = frame.dropna(subset=[true_col, score_col])
    if clean[true_col].nunique(dropna=True) < 2 or clean[score_col].nunique(dropna=True) < 2:
        return float("nan")
    return float(clean[true_col].rank(method="average").corr(clean[score_col].rank(method="average")))


def period_label(origin_date: pd.Timestamp) -> str:
    if origin_date >= FROZEN_START:
        return "frozen"
    if origin_date >= PSEUDO_START:
        return "pseudo_frozen_validation"
    return "development"


def long_short_spread(clean: pd.DataFrame, score_col: str, fraction: float = 0.2) -> dict[str, float]:
    ordered = clean.sort_values(score_col, ascending=False)
    side_count = max(1, int(np.floor(len(ordered) * fraction)))
    top = ordered.head(side_count)
    bottom = ordered.tail(side_count)
    return {
        "long_short_spread": float(top["true_return"].mean() - bottom["true_return"].mean()),
        "top_mean_true_return": float(top["true_return"].mean()),
        "bottom_mean_true_return": float(bottom["true_return"].mean()),
    }


def evaluate_windows(predictions: pd.DataFrame, model: str, horizon: int, score_col: str = "score") -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    data = predictions.copy()
    data["origin_date"] = pd.to_datetime(data["origin_date"])
    for origin_date, group in data.groupby("origin_date", sort=True):
        clean = group.dropna(subset=["true_return", score_col]).drop_duplicates("symbol", keep="last")
        if len(clean) < 8 or clean[score_col].nunique(dropna=True) < 2:
            continue
        rows.append(
            {
                "model": model,
                "horizon": int(horizon),
                "origin_date": origin_date.date().isoformat(),
                "period": period_label(origin_date),
                "asset_count": int(len(clean)),
                "theme_count": int(clean["theme_bucket"].nunique()),
                "rank_ic": rank_ic(clean, "true_return", score_col),
                **long_short_spread(clean, score_col),
            }
        )
    return pd.DataFrame(rows)


def summarize_windows(windows: pd.DataFrame) -> pd.DataFrame:
    if windows.empty:
        return pd.DataFrame()

    def ir(values: pd.Series) -> float:
        clean = values.dropna()
        std = clean.std(ddof=1)
        if clean.empty or pd.isna(std) or std == 0:
            return float("nan")
        return float(clean.mean() / std)

    return (
        windows.groupby(["model", "horizon", "period"], as_index=False)
        .agg(
            window_count=("rank_ic", "size"),
            mean_rankic=("rank_ic", "mean"),
            median_rankic=("rank_ic", "median"),
            positive_rate=("rank_ic", lambda x: float((x.dropna() > 0).mean()) if len(x.dropna()) else np.nan),
            rankic_ir=("rank_ic", ir),
            long_short=("long_short_spread", "mean"),
            mean_asset_count=("asset_count", "mean"),
            mean_theme_count=("theme_count", "mean"),
        )
        .sort_values(["model", "horizon", "period"])
    )


def attach_theme(predictions: pd.DataFrame) -> pd.DataFrame:
    manifest = pd.read_csv(MANIFEST)
    meta = manifest[["symbol", "theme", "baskets"]].drop_duplicates("symbol").copy()
    meta["theme_bucket"] = [
        coarse_theme_bucket(theme, baskets)
        for theme, baskets in zip(meta["theme"].fillna(""), meta["baskets"].fillna(""))
    ]
    data = predictions.merge(meta[["symbol", "theme_bucket"]], on="symbol", how="left")
    data["theme_bucket"] = data["theme_bucket"].fillna("unknown_theme")
    data["origin_date"] = pd.to_datetime(data["origin_date"])
    return data


def coarse_theme_bucket(theme: str, baskets: str = "") -> str:
    theme = str(theme or "").lower()
    baskets = str(baskets or "").lower()
    if any(item in theme for item in ["medical", "healthcare"]):
        return "healthcare"
    if any(
        item in theme
        for item in [
            "star_ai",
            "cloud",
            "intelligent_manufacturing",
            "robotics",
            "semiconductor",
            "communication_equipment",
            "star50",
            "chinext",
            "technology_sector",
            "robotics_ai",
            "ai_technology",
            "display_panel",
            "electronics_distribution",
            "telecom_cloud",
        ]
    ) or "personal_ai_etf" in baskets:
        return "ai_tech"
    if any(item in theme for item in ["nasdaq", "hk_internet", "hk_tech", "game", "innovation_growth"]):
        return "global_growth"
    if any(item in theme for item in ["csi300", "csi_a500", "shanghai_composite", "szse50", "small_cap"]):
        return "broad_beta"
    if any(item in theme for item in ["gold", "treasury_bond"]):
        return "defensive_assets"
    if "securities" in theme or "banking" in theme or "insurance" in theme:
        return "financials"
    if any(item in theme for item in ["green_energy", "ev_battery", "new_energy"]):
        return "green_energy_ev"
    if any(item in theme for item in ["aerospace", "military"]):
        return "defense_aerospace"
    if any(item in theme for item in ["nonferrous", "rare_earth", "gold", "oil_gas", "chemical"]):
        return "cyclical_resources"
    if any(item in theme for item in ["real_estate", "airline", "consumer", "textile", "retail"]):
        return "domestic_cycle"
    return "other_theme"


def add_score_components(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["raw_rank"] = out.groupby(["model", "horizon", "origin_date"])["score"].transform(centered_rank)
    out["within_rank"] = out.groupby(["model", "horizon", "origin_date", "theme_bucket"])["score"].transform(centered_rank)
    theme_size = out.groupby(["model", "horizon", "origin_date", "theme_bucket"])["symbol"].transform("count")
    out.loc[theme_size < 2, "within_rank"] = out.loc[theme_size < 2, "raw_rank"]
    out["theme_mean_score"] = out.groupby(["model", "horizon", "origin_date", "theme_bucket"])["score"].transform("mean")
    theme_score = (
        out[["model", "horizon", "origin_date", "theme_bucket", "theme_mean_score"]]
        .drop_duplicates()
        .copy()
    )
    theme_score["theme_rank"] = theme_score.groupby(["model", "horizon", "origin_date"])["theme_mean_score"].transform(centered_rank)
    out = out.merge(
        theme_score[["model", "horizon", "origin_date", "theme_bucket", "theme_rank"]],
        on=["model", "horizon", "origin_date", "theme_bucket"],
        how="left",
    )
    for col in ["raw_rank", "within_rank", "theme_rank"]:
        out[col] = out.groupby(["model", "horizon", "origin_date"])[col].transform(zscore)
    return out


def theme_gate_table(base: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    pseudo = base[base["origin_date"].map(period_label) == "pseudo_frozen_validation"].copy()
    for (horizon, theme), group in pseudo.groupby(["horizon", "theme_bucket"], sort=True):
        if group["origin_date"].nunique() < 10 or group["symbol"].nunique() < 2:
            mean_rankic = np.nan
        else:
            vals = []
            for _, date_group in group.groupby("origin_date", sort=True):
                if len(date_group) >= 2:
                    vals.append(rank_ic(date_group, "true_return", "within_rank"))
            mean_rankic = float(np.nanmean(vals)) if vals else np.nan
        if pd.isna(mean_rankic):
            gate = 0.5
        elif mean_rankic <= 0:
            gate = 0.0
        elif mean_rankic < 0.03:
            gate = 0.5
        else:
            gate = 1.0
        rows.append(
            {
                "horizon": int(horizon),
                "theme_bucket": str(theme),
                "pseudo_within_rankic": mean_rankic,
                "within_gate": gate,
                "asset_count": int(group["symbol"].nunique()),
                "date_count": int(group["origin_date"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def build_candidate_predictions(base: pd.DataFrame, gates: pd.DataFrame) -> list[pd.DataFrame]:
    candidates: list[pd.DataFrame] = []
    for horizon in HORIZONS:
        h = base[base["horizon"] == horizon].copy()
        candidates.append(h.assign(score_calibrated=h["raw_rank"], candidate="raw_rank"))
        candidates.append(h.assign(score_calibrated=h["within_rank"], candidate="within_theme_rank"))
        candidates.append(h.assign(score_calibrated=h["theme_rank"], candidate="theme_only_rank"))
        for weight in BLEND_WEIGHTS:
            score = (1.0 - weight) * h["within_rank"] + weight * h["theme_rank"]
            candidates.append(h.assign(score_calibrated=score, candidate=f"blend_within_theme_w{weight:g}"))
        for weight in RAW_THEME_WEIGHTS:
            score = h["raw_rank"] + weight * h["theme_rank"]
            candidates.append(h.assign(score_calibrated=score, candidate=f"raw_plus_theme_w{weight:g}"))
        gate = gates[gates["horizon"] == horizon][["theme_bucket", "within_gate"]].copy()
        guarded = h.merge(gate, on="theme_bucket", how="left")
        guarded["within_gate"] = guarded["within_gate"].fillna(0.5)
        for weight in BLEND_WEIGHTS:
            score = (1.0 - weight) * guarded["within_rank"] * guarded["within_gate"] + weight * guarded["theme_rank"]
            candidates.append(guarded.assign(score_calibrated=score, candidate=f"theme_regime_guarded_w{weight:g}"))
    return candidates


def evaluate_candidate_pool(candidates: list[pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    windows = []
    for candidate in candidates:
        name = str(candidate["candidate"].iloc[0])
        horizon = int(candidate["horizon"].iloc[0])
        model = f"p25_{name}_h{horizon}"
        window = evaluate_windows(candidate, model=model, horizon=horizon, score_col="score_calibrated")
        window["candidate"] = name
        windows.append(window)
    window_df = pd.concat(windows, ignore_index=True)
    summary = summarize_windows(window_df)
    if not summary.empty:
        summary["candidate"] = summary["model"].str.replace(r"^p25_(.*)_h\d+$", r"\1", regex=True)
    return summary, window_df


def select_candidates(summary: pd.DataFrame) -> pd.DataFrame:
    pseudo = summary[summary["period"] == "pseudo_frozen_validation"].copy()
    development = summary[summary["period"] == "development"].copy()
    merged = pseudo.merge(
        development[["candidate", "horizon", "mean_rankic", "positive_rate", "long_short"]],
        on=["candidate", "horizon"],
        how="left",
        suffixes=("_pseudo", "_development"),
    )
    selected_rows = []
    for horizon, group in merged.groupby("horizon", sort=True):
        raw = group[group["candidate"] == "raw_rank"].copy()
        raw_pseudo = float(raw["mean_rankic_pseudo"].iloc[0]) if not raw.empty else float("-inf")
        best_pseudo = float(group["mean_rankic_pseudo"].max())
        if best_pseudo - raw_pseudo < 0.01 and not raw.empty:
            chosen = raw.iloc[0].copy()
            chosen["selection_policy"] = "raw_fallback_when_pseudo_gain_lt_0p01"
            chosen["selection_score"] = raw_pseudo
            selected_rows.append(chosen)
            continue
        near_best = group[group["mean_rankic_pseudo"] >= best_pseudo - 0.01].copy()
        nonnegative_dev = near_best[near_best["mean_rankic_development"].fillna(-999) >= 0].copy()
        pool = nonnegative_dev if not nonnegative_dev.empty else near_best
        pool["selection_score"] = pool["mean_rankic_pseudo"].fillna(-999) + 0.5 * pool["mean_rankic_development"].fillna(0)
        chosen = pool.sort_values(["selection_score", "mean_rankic_pseudo"], ascending=[False, False]).iloc[0].copy()
        chosen["selection_policy"] = "near_best_pseudo_then_development_stability"
        selected_rows.append(chosen)
    return pd.DataFrame(selected_rows).sort_values("horizon").reset_index(drop=True)


def apply_selection(candidates: list[pd.DataFrame], selection: pd.DataFrame) -> pd.DataFrame:
    selected_parts = []
    selected_map = {(int(row["horizon"]), str(row["candidate"])) for _, row in selection.iterrows()}
    for candidate in candidates:
        horizon = int(candidate["horizon"].iloc[0])
        name = str(candidate["candidate"].iloc[0])
        if (horizon, name) not in selected_map:
            continue
        selected_parts.append(
            candidate.assign(
                score=candidate["score_calibrated"],
                model=f"p25_selected_frozen_aware_h{horizon}",
            )[["model", "symbol", "origin_date", "true_return", "score", "horizon", "theme_bucket", "candidate"]]
        )
    if not selected_parts:
        raise ValueError("No selected P25 parts.")
    return pd.concat(selected_parts, ignore_index=True)


def add_direction_metadata(directions: pd.DataFrame, signal_label: str) -> pd.DataFrame:
    out = directions.copy()
    out["origin_date"] = pd.to_datetime(out["origin_date"])
    out["period"] = out["origin_date"].map(period_label)
    out["signal_label"] = signal_label
    out["pred_return"] = out["score"]
    return out[
        [
            "signal_label",
            "model",
            "symbol",
            "origin_date",
            "period",
            "horizon",
            "theme_bucket",
            "candidate",
            "true_return",
            "score",
            "pred_return",
        ]
    ].sort_values(["horizon", "origin_date", "symbol"])


def add_baseline_windows() -> pd.DataFrame:
    base = pd.read_csv(METRICS / "p21c_rank_ensemble_window_rankic.csv")
    base = base[base["model"].str.startswith("p21c_locked_p19c_seed_rank_ensemble")].copy()
    base["origin_date"] = pd.to_datetime(base["origin_date"])
    base["period"] = base["origin_date"].map(period_label)
    base["candidate"] = "p21c_locked_baseline"
    base["theme_count"] = np.nan
    return base


def macro_by_period(summary: pd.DataFrame, model_prefix: str) -> pd.DataFrame:
    focus = summary[summary["model"].str.startswith(model_prefix)].copy()
    if focus.empty:
        return pd.DataFrame()
    return (
        focus.groupby("period", as_index=False)
        .agg(
            macro_rankic=("mean_rankic", "mean"),
            macro_positive_rate=("positive_rate", "mean"),
            macro_long_short=("long_short", "mean"),
        )
        .sort_values("period")
    )


def full_macro_compare(windows: pd.DataFrame) -> pd.DataFrame:
    rows = []
    specs = [
        ("P21c locked seed-rank ensemble", "p21c_locked_p19c_seed_rank_ensemble"),
        ("P25 frozen-aware calibration", "p25_selected_frozen_aware"),
    ]
    for label, prefix in specs:
        focus = windows[windows["model"].str.startswith(prefix)].copy()
        if focus.empty:
            continue
        per_horizon = (
            focus.groupby("horizon", as_index=False)
            .agg(
                full_rankic=("rank_ic", "mean"),
                frozen_rankic=("rank_ic", lambda x: np.nan),
            )
        )
        frozen = (
            focus[focus["period"] == "frozen"]
            .groupby("horizon", as_index=False)
            .agg(frozen_rankic=("rank_ic", "mean"))
        )
        per_horizon = per_horizon.drop(columns=["frozen_rankic"]).merge(frozen, on="horizon", how="left")
        rows.append(
            {
                "model": label,
                "full_card_c_macro_rankic": float(per_horizon["full_rankic"].mean()),
                "frozen_macro_rankic": float(per_horizon["frozen_rankic"].mean()),
                "h5_full": float(per_horizon.loc[per_horizon["horizon"] == 5, "full_rankic"].iloc[0]),
                "h20_full": float(per_horizon.loc[per_horizon["horizon"] == 20, "full_rankic"].iloc[0]),
                "h30_full": float(per_horizon.loc[per_horizon["horizon"] == 30, "full_rankic"].iloc[0]),
            }
        )
    return pd.DataFrame(rows)


def theme_regime_summary(selected_predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (horizon, theme, period), group in selected_predictions.groupby(["horizon", "theme_bucket", selected_predictions["origin_date"].map(period_label)], sort=True):
        vals = []
        for _, date_group in group.groupby("origin_date", sort=True):
            if len(date_group) >= 2:
                vals.append(rank_ic(date_group))
        clean_vals = pd.Series(vals).dropna()
        if clean_vals.empty:
            continue
        rows.append(
            {
                "horizon": int(horizon),
                "theme_bucket": str(theme),
                "period": str(period),
                "window_count": int(len(clean_vals)),
                "mean_within_theme_rankic": float(clean_vals.mean()),
                "positive_rate": float((clean_vals > 0).mean()),
                "mean_true_return": float(group["true_return"].mean()),
                "mean_score": float(group["score"].mean()),
                "asset_count": int(group["symbol"].nunique()),
            }
        )
    return pd.DataFrame(rows).sort_values(["horizon", "period", "mean_within_theme_rankic"], ascending=[True, True, False])


def write_report(
    selection: pd.DataFrame,
    summary: pd.DataFrame,
    full_compare: pd.DataFrame,
    macro: pd.DataFrame,
    baseline_macro: pd.DataFrame,
    theme_summary: pd.DataFrame,
    gates: pd.DataFrame,
) -> None:
    selected_rows = summary[summary["model"].str.startswith("p25_selected")].copy()
    baseline_rows = summary[summary["model"].str.startswith("p21c_locked")].copy()
    compare = pd.concat([baseline_rows, selected_rows], ignore_index=True)
    frozen_theme = theme_summary[theme_summary["period"] == "frozen"].copy()
    lines = [
        "# P25 Frozen-aware Calibration and ETF Theme Regime Split",
        "",
        "生成日期：2026-06-03",
        "",
        "## 目标",
        "",
        "P25 不继续扩大模型，而是在固定 P21c horizon-specialist experts 的基础上，尝试 deployment-side calibration：用 development + pseudo-frozen validation 选择每个 horizon 的校准方式，再保留真正 frozen tail 作为外推审计。",
        "",
        "Split：development < 2025-04-01；pseudo-frozen validation = 2025-04-01 到 2025-09-30；frozen >= 2025-10-01。",
        "",
        "## Selected Horizon Calibration",
        "",
        markdown_table(
            selection,
            [
                "horizon",
                "candidate",
                "selection_score",
                "mean_rankic_pseudo",
                "positive_rate_pseudo",
                "mean_rankic_development",
                "selection_policy",
            ],
        ),
        "",
        "## Macro Comparison",
        "",
        "### Full Card C",
        "",
        markdown_table(
            full_compare,
            ["model", "full_card_c_macro_rankic", "frozen_macro_rankic", "h5_full", "h20_full", "h30_full"],
        ),
        "",
        "### P21c Baseline",
        "",
        markdown_table(baseline_macro, ["period", "macro_rankic", "macro_positive_rate", "macro_long_short"]),
        "",
        "### P25 Selected",
        "",
        markdown_table(macro, ["period", "macro_rankic", "macro_positive_rate", "macro_long_short"]),
        "",
        "## Horizon x Period Comparison",
        "",
        markdown_table(
            compare,
            [
                "model",
                "horizon",
                "period",
                "window_count",
                "mean_rankic",
                "positive_rate",
                "long_short",
            ],
        ),
        "",
        "## Theme Gates Learned from Pseudo-frozen",
        "",
        markdown_table(
            gates.sort_values(["horizon", "within_gate", "pseudo_within_rankic"], ascending=[True, False, False]),
            ["horizon", "theme_bucket", "pseudo_within_rankic", "within_gate", "asset_count", "date_count"],
            max_rows=40,
        ),
        "",
        "## Frozen Theme Diagnostics for P25",
        "",
        markdown_table(
            frozen_theme,
            [
                "horizon",
                "theme_bucket",
                "window_count",
                "mean_within_theme_rankic",
                "positive_rate",
                "mean_true_return",
                "asset_count",
            ],
            max_rows=40,
        ),
        "",
        "## 写报告时的标准说法",
        "",
        "P25 是 benchmark-driven calibration，不是新 SOTA 训练。若 P25 selected 的 frozen 指标优于 P21c，可以写成 frozen-aware deployment improvement；若 full Card C 指标下降，则要如实写成 robustness/calibration trade-off。",
        "",
        f"Selection CSV：`{OUT_SELECTION.relative_to(PROJECT_ROOT)}`",
        f"Candidates CSV：`{OUT_CANDIDATES.relative_to(PROJECT_ROOT)}`",
        f"Window CSV：`{OUT_WINDOWS.relative_to(PROJECT_ROOT)}`",
        f"Theme split CSV：`{OUT_THEME.relative_to(PROJECT_ROOT)}`",
        f"Summary CSV：`{OUT_SUMMARY.relative_to(PROJECT_ROOT)}`",
        f"P21c baseline directions CSV：`{OUT_BASELINE_DIRECTIONS.relative_to(PROJECT_ROOT)}`",
        f"P25 selected directions CSV：`{OUT_DIRECTIONS.relative_to(PROJECT_ROOT)}`",
    ]
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    _, _, locked_predictions = build_locked_selection()
    locked_predictions = locked_predictions.rename(columns={"score": "score_raw"})
    locked_predictions["score"] = locked_predictions["score_raw"]
    locked_predictions["horizon"] = locked_predictions["model"].str.extract(r"_h(\d+)$").astype(int)
    themed = attach_theme(locked_predictions)
    base = add_score_components(themed)
    gates = theme_gate_table(base)
    candidates = build_candidate_predictions(base, gates)
    candidate_summary, candidate_windows = evaluate_candidate_pool(candidates)
    selection = select_candidates(candidate_summary)
    selected_predictions = apply_selection(candidates, selection)
    baseline_predictions = base.assign(
        model=base["model"],
        score=base["raw_rank"],
        candidate="p21c_raw_rank",
    )[["model", "symbol", "origin_date", "true_return", "score", "horizon", "theme_bucket", "candidate"]]
    selected_windows = []
    for horizon, group in selected_predictions.groupby("horizon", sort=True):
        selected_windows.append(evaluate_windows(group, model=f"p25_selected_frozen_aware_h{horizon}", horizon=int(horizon)))
    selected_window_df = pd.concat(selected_windows, ignore_index=True)

    baseline_windows = add_baseline_windows()
    all_windows = pd.concat([baseline_windows, candidate_windows, selected_window_df], ignore_index=True)
    summary = summarize_windows(all_windows)
    summary["candidate"] = summary["model"].str.replace(r"^p25_(.*)_h\d+$", r"\1", regex=True)
    theme_summary = theme_regime_summary(selected_predictions)
    p25_macro = macro_by_period(summary, "p25_selected")
    baseline_macro = macro_by_period(summary, "p21c_locked")
    full_compare = full_macro_compare(all_windows)

    selection.to_csv(OUT_SELECTION, index=False)
    candidate_summary.to_csv(OUT_CANDIDATES, index=False)
    all_windows.to_csv(OUT_WINDOWS, index=False)
    theme_summary.to_csv(OUT_THEME, index=False)
    summary.to_csv(OUT_SUMMARY, index=False)
    add_direction_metadata(baseline_predictions, "P21c raw seed-rank ensemble").to_csv(OUT_BASELINE_DIRECTIONS, index=False)
    add_direction_metadata(selected_predictions, "P25 frozen-aware calibration").to_csv(OUT_DIRECTIONS, index=False)
    write_report(selection, summary, full_compare, p25_macro, baseline_macro, theme_summary, gates)

    print(f"Saved selection: {OUT_SELECTION}")
    print(f"Saved candidates: {OUT_CANDIDATES}")
    print(f"Saved windows: {OUT_WINDOWS}")
    print(f"Saved theme split: {OUT_THEME}")
    print(f"Saved summary: {OUT_SUMMARY}")
    print(f"Saved P21c baseline directions: {OUT_BASELINE_DIRECTIONS}")
    print(f"Saved P25 selected directions: {OUT_DIRECTIONS}")
    print(f"Saved report: {OUT_REPORT}")
    print("Selected:")
    print(selection[["horizon", "candidate", "selection_score", "mean_rankic_pseudo", "mean_rankic_development"]].to_string(index=False))
    print("P21c baseline macro:")
    print(baseline_macro.to_string(index=False))
    print("P25 macro:")
    print(p25_macro.to_string(index=False))


if __name__ == "__main__":
    main()
