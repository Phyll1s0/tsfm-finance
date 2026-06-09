from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS = PROJECT_ROOT / "results" / "metrics"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build P56 same-date return forecasting benchmark table.")
    parser.add_argument("--metrics-dir", default=str(METRICS))
    parser.add_argument("--output-prefix", default="p56_same_date_return_benchmark")
    return parser.parse_args()


def load_rankic(path: Path, model_id: str, family: str, scope: str, note: str) -> pd.DataFrame:
    if path.exists():
        frame = pd.read_csv(path)
    else:
        raw_fallback = path.parent / "p56_same_date_return_benchmark_raw_rankic_by_date.csv"
        if not raw_fallback.exists():
            raise FileNotFoundError(path)
        raw = pd.read_csv(raw_fallback)
        if "model_id" not in raw.columns:
            raise FileNotFoundError(path)
        frame = raw[raw["model_id"].astype(str) == model_id].copy()
        if frame.empty:
            raise FileNotFoundError(path)
    if "date" in frame.columns and "origin_date" not in frame.columns:
        frame = frame.rename(columns={"date": "origin_date"})
    if "split" in frame.columns:
        frame = frame[frame["split"].astype(str) == "test"].copy()
    frame["origin_date"] = frame["origin_date"].astype(str)
    frame["horizon"] = frame["horizon"].astype(int)
    frame["rankic"] = pd.to_numeric(frame["rankic"], errors="coerce")
    frame["asset_count"] = pd.to_numeric(frame.get("asset_count", np.nan), errors="coerce")
    out = frame[["horizon", "origin_date", "rankic", "asset_count"]].copy()
    out["model_id"] = model_id
    out["family"] = family
    out["universe_scope"] = scope
    out["note"] = note
    return out


def load_rankic_model_column(
    path: Path,
    source_model: str,
    model_id: str,
    family: str,
    scope: str,
    note: str,
) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "date" in frame.columns and "origin_date" not in frame.columns:
        frame = frame.rename(columns={"date": "origin_date"})
    frame = frame[frame["model"].astype(str) == source_model].copy()
    frame["origin_date"] = frame["origin_date"].astype(str)
    frame["horizon"] = frame["horizon"].astype(int)
    frame["rankic"] = pd.to_numeric(frame["rankic"], errors="coerce")
    frame["asset_count"] = pd.to_numeric(frame.get("asset_count", np.nan), errors="coerce")
    out = frame[["horizon", "origin_date", "rankic", "asset_count"]].copy()
    out["model_id"] = model_id
    out["family"] = family
    out["universe_scope"] = scope
    out["note"] = note
    return out


def model_frames(metrics_dir: Path) -> list[pd.DataFrame]:
    models: list[pd.DataFrame] = []

    ridge = pd.read_csv(metrics_dir / "p51_compare_ridge_all_a_300_seed7_rankic_by_date.csv")
    ridge = ridge[(ridge["score"] == "kline_ridge") & (ridge["scale_label"].astype(str) == "300")].copy()
    ridge = ridge.rename(columns={"date": "origin_date"})
    ridge["origin_date"] = ridge["origin_date"].astype(str)
    ridge["model_id"] = "ridge_kline_all_a_300"
    ridge["family"] = "linear_baseline"
    ridge["universe_scope"] = "all-A 300 full test universe"
    ridge["note"] = "Ridge K-line baseline from P51 same-seed comparison."
    models.append(ridge[["horizon", "origin_date", "rankic", "asset_count", "model_id", "family", "universe_scope", "note"]])

    models.append(
        load_rankic(
            metrics_dir / "p51_all_a_300_no_ce_cuda_ablation_rankic_by_date.csv",
            "p51_patch_transformer_context60_no_ce",
            "continuous_patch_transformer",
            "all-A 300 full test universe",
            "Current strongest P51 context=60 no-CE variant.",
        )
    )
    dlinear_path = metrics_dir / "p60_dlinear_all_a_300_h5_h20_h30_ctx60_rankloss_seed7_rankic_by_date.csv"
    if dlinear_path.exists():
        dlinear_note = "P60.2 full rank-loss DLinear decomposition baseline trained with the same P51 all-A 300 protocol."
    else:
        dlinear_path = metrics_dir / "p60_dlinear_smoke_all_a_300_epoch1_rankic_by_date.csv"
        dlinear_note = "P60.2 1-epoch DLinear smoke baseline; temporary row until full rank-loss output is synced."
    if dlinear_path.exists():
        models.append(
            load_rankic(
                dlinear_path,
                "p60_dlinear_context60",
                "dlinear_baseline",
                "all-A 300 full test universe",
                dlinear_note,
            )
        )
    patchtst_path = metrics_dir / "p60_patchtst_tiny_smoke_all_a_300_epoch1_rankic_by_date.csv"
    if patchtst_path.exists():
        models.append(
            load_rankic(
                patchtst_path,
                "p60_patchtst_tiny_context60",
                "patchtst_baseline",
                "all-A 300 full test universe",
                "P60.2b tiny random-batch PatchTST smoke; engineering baseline after date-batch OOM.",
            )
        )
    patchtst_ensemble_path = metrics_dir / "p60_patchtst_tiny_robustness_audit_rank_mean_ensemble_rankic_by_date.csv"
    if patchtst_ensemble_path.exists():
        models.append(
            load_rankic(
                patchtst_ensemble_path,
                "p60_patchtst_tiny_rank_mean_ensemble",
                "patchtst_seed_ensemble",
                "all-A 300 full test universe",
                "P60.2c three-seed PatchTST rank-mean ensemble after frozen-tail robustness audit.",
            )
        )
    patchtst_dm32_ensemble_path = (
        metrics_dir / "p60_patchtst_capacity_dm32_l1_rank0_e1_multiseed_audit_rank_mean_ensemble_rankic_by_date.csv"
    )
    if patchtst_dm32_ensemble_path.exists():
        models.append(
            load_rankic(
                patchtst_dm32_ensemble_path,
                "p60_patchtst_dm32_rank_mean_ensemble",
                "patchtst_seed_ensemble",
                "all-A 300 full test universe",
                "P60.2d three-seed d_model=32 PatchTST rank-mean ensemble capacity ablation.",
            )
        )
    long_path = metrics_dir / "p57_p51_all_a_300_longctx240_patch5_no_ce_cuda_pilot_rankic_summary.csv"
    long_by_date = metrics_dir / "p57_p51_all_a_300_longctx240_patch5_no_ce_cuda_pilot_rankic_by_date.csv"
    if long_by_date.exists():
        models.append(
            load_rankic(
                long_by_date,
                "p57_p51_long_context240_no_ce",
                "continuous_patch_transformer",
                "all-A 300 full test universe",
                "Diagnostic long-context negative result; included to prevent cherry-picking.",
            )
        )
    elif long_path.exists():
        # The summary exists locally even when the larger by-date file was not synced.
        # Leave the detailed same-date table to the synced by-date models.
        pass

    models.append(
        load_rankic(
            metrics_dir / "p52_all_a_300_kronos_style_token_lm_cuda_test_autoregressive_probe_rankic_by_date.csv",
            "p52_kronos_style_token_lm_probe",
            "causal_token_lm",
            "all-A 300 sampled autoregressive probe",
            "P52 deterministic-token LM probe; sampled rows, not full all-A 300 universe.",
        )
    )

    p53 = pd.read_csv(metrics_dir / "p56_p53_all_a_300_cached_multiseed_ensemble_rankic_by_date.csv")
    p53 = p53[(p53["split"].astype(str) == "test") & (p53["branch"].astype(str) == "rank_mean_ensemble")].copy()
    p53["origin_date"] = p53["origin_date"].astype(str)
    p53["model_id"] = "p53_cached_token_adapter_rank_ensemble"
    p53["family"] = "return_aware_token_adapter"
    p53["universe_scope"] = "all-A 300 sampled token-cache universe"
    p53["note"] = "P56-scored P53 rank_mean_ensemble over seed7/42/2026; sampled cache, not full universe."
    models.append(p53[["horizon", "origin_date", "rankic", "asset_count", "model_id", "family", "universe_scope", "note"]])

    p53_full_path = metrics_dir / "p56b_p53_all_a_300_fulltest_cached_multiseed_ensemble_rankic_by_date.csv"
    if p53_full_path.exists():
        p53_full = pd.read_csv(p53_full_path)
        p53_full = p53_full[
            (p53_full["split"].astype(str) == "test")
            & (p53_full["branch"].astype(str) == "rank_mean_ensemble")
        ].copy()
        p53_full["origin_date"] = p53_full["origin_date"].astype(str)
        p53_full["model_id"] = "p53_cached_token_adapter_rank_ensemble_fulltest"
        p53_full["family"] = "return_aware_token_adapter"
        p53_full["universe_scope"] = "all-A 300 full-test token-cache universe"
        p53_full["note"] = "P56.3b full-test cache score over seed7/42/2026; strict same-date universe is closer to Ridge/P51."
        models.append(
            p53_full[
                ["horizon", "origin_date", "rankic", "asset_count", "model_id", "family", "universe_scope", "note"]
            ]
        )

    p58_slices = metrics_dir / "p58_horizon_gate_slices_rankic_by_date.csv"
    if p58_slices.exists():
        scope = "all-A 300 full common token-cache universe"
        models.append(
            load_rankic_model_column(
                p58_slices,
                "short_only",
                "p53_single_short_context60_fulltest",
                "return_aware_token_adapter",
                scope,
                "Single-seed P53 context=60 cached adapter scored on the P57/P58 full common universe.",
            )
        )
        models.append(
            load_rankic_model_column(
                p58_slices,
                "global_val_selected:gate_high_disagreement_q0.20_a0.50",
                "p57_common_full_global_context_gate",
                "multi_resolution_token_adapter",
                scope,
                "P57.8 validation-selected global recency gate between P53 context=60 and context=120.",
            )
        )
        models.append(
            load_rankic_model_column(
                p58_slices,
                "horizon_specific_val_selected",
                "p58_horizon_specific_context_gate",
                "multi_resolution_token_adapter",
                scope,
                "P58.1 horizon-specific validation-selected multi-resolution context gate.",
            )
        )
    p58_guarded = metrics_dir / "p58_guarded_context_gate_rankic_by_date.csv"
    p58_guarded_selected = metrics_dir / "p58_guarded_context_gate_selected_test.csv"
    if p58_guarded.exists() and p58_guarded_selected.exists():
        selected = pd.read_csv(p58_guarded_selected)
        if not selected.empty:
            selected_model = str(selected.iloc[0]["model"])
            models.append(
                load_rankic_model_column(
                    p58_guarded,
                    selected_model,
                    "p58_guarded_context_gate",
                    "multi_resolution_token_adapter",
                    "all-A 300 full common token-cache universe",
                    f"P58.3 validation-selected guarded gate `{selected_model}`; mixed result, included as guardrail audit.",
                )
            )

    return models


def summarize(all_rankic: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    overlap_rows: list[dict[str, object]] = []
    for horizon, h_frame in all_rankic.groupby("horizon", sort=True):
        model_dates = {
            model_id: set(group["origin_date"].dropna().astype(str))
            for model_id, group in h_frame.groupby("model_id")
        }
        common_dates = set.intersection(*(dates for dates in model_dates.values())) if model_dates else set()
        common_dates = sorted(common_dates)
        overlap_rows.append(
            {
                "horizon": int(horizon),
                "model_count": len(model_dates),
                "common_date_count": len(common_dates),
                "models": ",".join(sorted(model_dates)),
            }
        )
        common = h_frame[h_frame["origin_date"].isin(common_dates)].copy()
        ridge_common = common[common["model_id"] == "ridge_kline_all_a_300"]["rankic"].mean()
        for model_id, group in h_frame.groupby("model_id", sort=True):
            common_group = common[common["model_id"] == model_id]
            row = {
                "horizon": int(horizon),
                "model_id": model_id,
                "family": str(group["family"].iloc[0]),
                "universe_scope": str(group["universe_scope"].iloc[0]),
                "rankic_all_available_dates": float(group["rankic"].mean()),
                "rankic_common_dates": float(common_group["rankic"].mean()) if not common_group.empty else np.nan,
                "lift_vs_ridge_common": (
                    float(common_group["rankic"].mean() - ridge_common)
                    if model_id != "ridge_kline_all_a_300" and not common_group.empty and pd.notna(ridge_common)
                    else 0.0 if model_id == "ridge_kline_all_a_300" else np.nan
                ),
                "date_count_all": int(group["rankic"].notna().sum()),
                "date_count_common": int(common_group["rankic"].notna().sum()),
                "mean_asset_count_all": float(group["asset_count"].mean()),
                "mean_asset_count_common": float(common_group["asset_count"].mean()) if not common_group.empty else np.nan,
                "note": str(group["note"].iloc[0]),
            }
            rows.append(row)

        rows.append(
            {
                "horizon": int(horizon),
                "model_id": "zero_return_constant",
                "family": "naive_baseline",
                "universe_scope": "all-A 300 full test universe",
                "rankic_all_available_dates": np.nan,
                "rankic_common_dates": np.nan,
                "lift_vs_ridge_common": np.nan,
                "date_count_all": len(common_dates),
                "date_count_common": len(common_dates),
                "mean_asset_count_all": np.nan,
                "mean_asset_count_common": np.nan,
                "note": "Constant zero-return score has no cross-sectional rank, so RankIC is undefined; keep it for forecasting-error baselines only.",
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(overlap_rows)


def fmt(value: object) -> str:
    try:
        if pd.isna(value):
            return "nan"
        return f"{float(value):.6f}"
    except Exception:
        return str(value)


def write_report(path: Path, table: pd.DataFrame, overlap: pd.DataFrame) -> None:
    lines = [
        "# P56.3 Same-Date Return Forecasting Benchmark",
        "",
        "This report aligns available all-A return-forecasting RankIC results by horizon and common test dates.",
        "",
        "Important fairness note:",
        "- Ridge and P51 use the full all-A 300 test universe.",
        "- The original P52/P53 rows are sampled probe/cache evaluations; if `p53_cached_token_adapter_rank_ensemble_fulltest` is present, that row uses the full P53 test cache and is the stricter P53 comparison.",
        "- `zero_return_constant` is listed as a naive baseline, but its RankIC is undefined because a constant score has no cross-sectional rank.",
        "",
        "## Common Date Audit",
        "",
        "| horizon | model count | common dates |",
        "|---:|---:|---:|",
    ]
    for row in overlap.to_dict("records"):
        lines.append(f"| {int(row['horizon'])} | {int(row['model_count'])} | {int(row['common_date_count'])} |")

    lines.extend(
        [
            "",
            "## Same-Date Test RankIC",
            "",
            "| horizon | model | common RankIC | lift vs Ridge | all-date RankIC | common dates | mean assets | scope |",
            "|---:|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    ordered = table.sort_values(["horizon", "rankic_common_dates"], ascending=[True, False], na_position="last")
    for row in ordered.to_dict("records"):
        lines.append(
            "| {horizon} | {model} | {common} | {lift} | {all_date} | {dates} | {assets} | {scope} |".format(
                horizon=int(row["horizon"]),
                model=row["model_id"],
                common=fmt(row["rankic_common_dates"]),
                lift=fmt(row["lift_vs_ridge_common"]),
                all_date=fmt(row["rankic_all_available_dates"]),
                dates=int(row["date_count_common"]),
                assets=fmt(row["mean_asset_count_common"]),
                scope=row["universe_scope"],
            )
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- DLinear is included as a paper-style decomposition baseline when P60.2 outputs are available; compare it directly with Ridge and P51 because they share the all-A 300 full-universe protocol.",
            "- PatchTST tiny smoke is included when P60.2b outputs are available; if it leads the table, treat it as a promising baseline that still needs full/multi-seed/frozen audit.",
            "- PatchTST rank-mean ensemble is included when P60.2c outputs are available; this is the stricter PatchTST row because it averages three independently seeded within-date ranks and passed a frozen-tail positivity audit.",
            "- PatchTST dm32 rank-mean ensemble is included when P60.2d outputs are available; it tests whether modest capacity helps after the tiny model passed robustness checks.",
            "- P51 context=60 no-CE was the previous strongest Transformer row; after adding DLinear, check the table rather than assuming the Transformer dominates every horizon.",
            "- P53 rank ensemble should be interpreted by its full-test row when available; the sampled-cache row is kept only as an audit of earlier P56.3 results.",
            "- P57 long-context P51 is included as a negative result: longer daily context alone degraded all horizons.",
            "- P57/P58 multi-resolution rows are P53-token-adapter based full-common-universe audits; they are not P51 Patch Transformer replacements.",
            "- The next rigorous upgrade after this table is either dedicated volatility training or Chronos-style probabilistic scoring, not another loose single-metric comparison.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    metrics_dir = Path(args.metrics_dir)
    frames = model_frames(metrics_dir)
    all_rankic = pd.concat(frames, ignore_index=True)
    table, overlap = summarize(all_rankic)

    metrics_dir.mkdir(parents=True, exist_ok=True)
    raw_path = metrics_dir / f"{args.output_prefix}_raw_rankic_by_date.csv"
    table_path = metrics_dir / f"{args.output_prefix}_table.csv"
    overlap_path = metrics_dir / f"{args.output_prefix}_overlap.csv"
    report_path = metrics_dir / f"{args.output_prefix}_report.md"

    all_rankic.to_csv(raw_path, index=False)
    table.to_csv(table_path, index=False)
    overlap.to_csv(overlap_path, index=False)
    write_report(report_path, table, overlap)
    print(f"wrote {raw_path}")
    print(f"wrote {table_path}")
    print(f"wrote {overlap_path}")
    print(f"wrote {report_path}")
    print(table.sort_values(['horizon', 'rankic_common_dates'], ascending=[True, False], na_position='last').to_string(index=False))


if __name__ == "__main__":
    main()
