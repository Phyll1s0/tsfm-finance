from __future__ import annotations

import csv
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"
SUMMARY_CSV = METRICS / "p95_data_scale_effect_summary.csv"
EVIDENCE_CSV = METRICS / "p95_data_scale_effect_evidence_matrix.csv"
REPORT_MD = METRICS / "p95_data_scale_effect_report.md"
HORIZONS = (5, 20, 30)


P30_RIDGE_REFERENCE = {
    50: {5: 0.067691, 20: 0.068398, 30: 0.057886},
    100: {5: 0.071898, 20: 0.067057, 30: 0.057399},
    300: {5: 0.084421, 20: 0.086298, 30: 0.073827},
    1000: {5: 0.089603, 20: 0.102377, 30: 0.097611},
    3000: {5: 0.083793, 20: 0.097279, 30: 0.092842},
}


SUMMARY_FIELDS = [
    "card",
    "model_family",
    "branch",
    "scale",
    "seed_or_stat",
    "h5",
    "h20",
    "h30",
    "macro",
    "weighted",
    "baseline",
    "baseline_macro",
    "delta_vs_baseline",
    "comparison_level",
    "caveat",
]

EVIDENCE_FIELDS = [
    "evidence_id",
    "question",
    "comparison",
    "strictness",
    "metric",
    "finding",
    "paper_claim",
    "next_action",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def safe_float(value: object) -> float | None:
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def fmt(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{value:.6f}"


def macro(values: dict[int, float | None], horizons: tuple[int, ...] = HORIZONS) -> float | None:
    parsed = [values.get(h) for h in horizons]
    good = [v for v in parsed if v is not None and math.isfinite(v)]
    return sum(good) / len(good) if good else None


def add_summary(
    rows: list[dict[str, str]],
    *,
    card: str,
    model_family: str,
    branch: str,
    scale: int | str,
    seed_or_stat: str,
    values: dict[int, float | None],
    weighted: float | None = None,
    baseline: str = "",
    baseline_macro: float | None = None,
    comparison_level: str,
    caveat: str,
) -> dict[str, str]:
    m = macro(values)
    delta = m - baseline_macro if m is not None and baseline_macro is not None else None
    row = {
        "card": card,
        "model_family": model_family,
        "branch": branch,
        "scale": str(scale),
        "seed_or_stat": seed_or_stat,
        "h5": fmt(values.get(5)),
        "h20": fmt(values.get(20)),
        "h30": fmt(values.get(30)),
        "macro": fmt(m),
        "weighted": fmt(weighted),
        "baseline": baseline,
        "baseline_macro": fmt(baseline_macro),
        "delta_vs_baseline": fmt(delta),
        "comparison_level": comparison_level,
        "caveat": caveat,
    }
    rows.append(row)
    return row


def rankic_summary_values(path: Path) -> dict[int, float | None]:
    values: dict[int, float | None] = {}
    for row in read_csv(path):
        if row.get("split") != "test":
            continue
        h = safe_float(row.get("horizon"))
        v = safe_float(row.get("mean_rankic"))
        if h is not None and int(h) in HORIZONS:
            values[int(h)] = v
    return values


def collect_p51(rows: list[dict[str, str]], evidence: list[dict[str, str]]) -> None:
    strict_rows = read_csv(METRICS / "p51_date_intersection_audit.csv")
    by_sample: dict[int, dict[int, tuple[float | None, float | None]]] = {}
    for row in strict_rows:
        sample = int(row["sample"])
        horizon = int(row["horizon"])
        by_sample.setdefault(sample, {})[horizon] = (
            safe_float(row.get("p51_intersection_mean")),
            safe_float(row.get("ridge_intersection_mean")),
        )
    added: dict[int, dict[str, str]] = {}
    for sample, horizon_map in sorted(by_sample.items()):
        p51 = {h: pair[0] for h, pair in horizon_map.items()}
        ridge = {h: pair[1] for h, pair in horizon_map.items()}
        row = add_summary(
            rows,
            card="A",
            model_family="P51 continuous Patch Transformer",
            branch="strict date-intersection vs Ridge",
            scale=sample,
            seed_or_stat="seed7",
            values=p51,
            baseline="Ridge same-date",
            baseline_macro=macro(ridge),
            comparison_level="A: same split/date-intersection",
            caveat="h5/h20 loose-date lifts disappear under strict date intersection; h30 remains positive.",
        )
        added[sample] = row
    if 300 in added and 1000 in added:
        m300 = safe_float(added[300]["macro"])
        m1000 = safe_float(added[1000]["macro"])
        delta = m1000 - m300 if m300 is not None and m1000 is not None else None
        evidence.append(
            {
                "evidence_id": "P95-A1",
                "question": "Does simply expanding P51 from 300 to 1000 improve RankIC?",
                "comparison": "P51 strict-date macro, scale 1000 vs 300",
                "strictness": "High: same model family and strict date intersection, but single seed.",
                "metric": f"macro delta={fmt(delta)}",
                "finding": "No. The 1000-pool P51 macro is lower than the 300-pool macro.",
                "paper_claim": "Data scale is not a monotonic free lunch for financial TSFM; wider universes add heterogeneity and long-tail noise.",
                "next_action": "Use stronger conditioning or capacity matching before claiming scale effect.",
            }
        )


def collect_p30_ridge(rows: list[dict[str, str]], evidence: list[dict[str, str]]) -> None:
    ridge_macros: dict[int, float | None] = {}
    for scale, values in P30_RIDGE_REFERENCE.items():
        row = add_summary(
            rows,
            card="A0",
            model_family="P30 Ridge K-line reference",
            branch="all-A scale curve",
            scale=scale,
            seed_or_stat="reference",
            values=values,
            comparison_level="B: tabular baseline scale stress test",
            caveat="Hard-coded from the P30/P86 reference table because the large raw P30 output is kept on SSH.",
        )
        ridge_macros[scale] = safe_float(row["macro"])
    if 1000 in ridge_macros and 3000 in ridge_macros:
        delta = None
        if ridge_macros[1000] is not None and ridge_macros[3000] is not None:
            delta = ridge_macros[3000] - ridge_macros[1000]  # type: ignore[operator]
        evidence.append(
            {
                "evidence_id": "P95-A0",
                "question": "Does the simple K-line Ridge baseline improve with larger stock universes?",
                "comparison": "P30 Ridge 50/100/300/1000/3000 scale curve",
                "strictness": "Medium: same baseline family, but reference values come from previous remote scale report.",
                "metric": f"1000 macro={fmt(ridge_macros[1000])}, 3000 macro={fmt(ridge_macros[3000])}, delta={fmt(delta)}",
                "finding": "Ridge improves from 50/100 to 1000, then weakens at 3000.",
                "paper_claim": "The benchmark should include several scale points, because the best scale can be interior rather than largest.",
                "next_action": "Report scale curves instead of only comparing smallest vs largest universe.",
            }
        )


def collect_p53(rows: list[dict[str, str]], evidence: list[dict[str, str]]) -> None:
    base300_rows = [r for r in read_csv(METRICS / "p53_all_a_300_cached_horizon_adapter_cuda_multiseed_aggregate_summary.csv") if r.get("split") == "test"]
    base300_macro: float | None = None
    base300_weighted: float | None = None
    if base300_rows:
        row = base300_rows[0]
        values = {
            5: safe_float(row.get("h5_rankic_mean_mean")),
            20: safe_float(row.get("h20_rankic_mean_mean")),
            30: safe_float(row.get("h30_rankic_mean_mean")),
        }
        base300_macro = macro(values)
        base300_weighted = safe_float(row.get("rankic_weighted_mean"))
        add_summary(
            rows,
            card="B",
            model_family="P53 Kronos-style token adapter",
            branch="300 cached adapter multiseed mean",
            scale=300,
            seed_or_stat=row.get("seeds", "3 seeds"),
            values=values,
            weighted=base300_weighted,
            comparison_level="A-: same token adapter family, multiseed",
            caveat="300-pool token adapter reference; not a direct baseline for adapted 1000 tokenizer.",
        )

    single1000_specs = [
        (
            "1000 original cached adapter seed7",
            METRICS / "p53_all_a_1000_cached_horizon_adapter_cuda_summary.csv",
        ),
        (
            "1000 pool-adapted cached adapter seed7",
            METRICS / "p53_all_a_1000_adapted_cached_horizon_adapter_cuda_summary.csv",
        ),
    ]
    for branch, path in single1000_specs:
        test_rows = [r for r in read_csv(path) if r.get("split") == "test"]
        if not test_rows:
            continue
        row = test_rows[0]
        values = {
            5: safe_float(row.get("h5_rankic_mean")),
            20: safe_float(row.get("h20_rankic_mean")),
            30: safe_float(row.get("h30_rankic_mean")),
        }
        add_summary(
            rows,
            card="B",
            model_family="P53 Kronos-style token adapter",
            branch=branch,
            scale=1000,
            seed_or_stat="seed7",
            values=values,
            weighted=safe_float(row.get("rankic_weighted")),
            baseline="P53 300 cached adapter multiseed mean",
            baseline_macro=base300_macro,
            comparison_level="B: same broad family, scale and tokenizer/training details differ",
            caveat="Useful for scale diagnosis, but not a pure controlled scale experiment.",
        )

    ensemble_rows = [r for r in read_csv(METRICS / "p53_all_a_1000_adapted_multiseed_ensemble_summary.csv") if r.get("split") == "test" and r.get("branch") == "rank_mean_ensemble"]
    if ensemble_rows:
        row = ensemble_rows[0]
        values = {
            5: safe_float(row.get("h5_rankic_mean")),
            20: safe_float(row.get("h20_rankic_mean")),
            30: safe_float(row.get("h30_rankic_mean")),
        }
        out = add_summary(
            rows,
            card="B",
            model_family="P53 Kronos-style token adapter",
            branch="1000 adapted rank-mean ensemble",
            scale=1000,
            seed_or_stat="rank ensemble",
            values=values,
            weighted=safe_float(row.get("rankic_weighted")),
            baseline="P53 300 cached adapter multiseed mean",
            baseline_macro=base300_macro,
            comparison_level="B+: scale plus domain adaptation plus multiseed ensemble",
            caveat="Positive evidence for scalable token adaptation, but confounds data scale with adaptation and ensemble.",
        )
        delta_macro = safe_float(out["delta_vs_baseline"])
        delta_weighted = None
        weighted = safe_float(out["weighted"])
        if weighted is not None and base300_weighted is not None:
            delta_weighted = weighted - base300_weighted
        evidence.append(
            {
                "evidence_id": "P95-B1",
                "question": "Can token adaptation recover performance after expanding from 300 to 1000?",
                "comparison": "P53 1000 adapted rank ensemble vs P53 300 cached multiseed mean",
                "strictness": "Medium: same broad Kronos-style adapter family, but adaptation and ensemble are added.",
                "metric": f"macro delta={fmt(delta_macro)}, weighted delta={fmt(delta_weighted)}",
                "finding": "Yes after adaptation/ensemble, while the raw 1000 cached adapter is weaker.",
                "paper_claim": "More data helps only when the token/domain adapter is allowed to adapt to the wider universe.",
                "next_action": "Use this as contrast for P95b: token adaptation recovered at 1000, while the P92/P94 scale=1000 stress test remains negative and needs P99 slice diagnosis.",
            }
        )


def collect_p83_p84(rows: list[dict[str, str]], evidence: list[dict[str, str]]) -> None:
    specs = [
        ("P83 same-capacity Transformer-MoE", "no-condition P60-init", 300, "seed7", METRICS / "p83_patchtst_moe_from_p60_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_e6_seed7_rankic_summary.csv"),
        ("P83 same-capacity Transformer-MoE", "no-condition P60-init", 1000, "seed7", METRICS / "p83_patchtst_moe_from_p60_all_a_1000_h5_h20_h30_ctx60_p15s15_dm16_l1_e6_seed7_rankic_summary.csv"),
        ("P84 industry-aware Transformer-MoE", "full metadata gate", 300, "seed7", METRICS / "p84_industry_patchtst_moe_from_p60_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_e6_industry_l1-industry_l2-board_group-volatility_regime-liquidity_regime_seed7_rankic_summary.csv"),
        ("P84 industry-aware Transformer-MoE", "full metadata gate", 1000, "seed7", METRICS / "p84_industry_patchtst_moe_from_p60_all_a_1000_h5_h20_h30_ctx60_p15s15_dm16_l1_e6_industry_l1-industry_l2-board_group-volatility_regime-liquidity_regime_seed7_rankic_summary.csv"),
    ]
    macros: dict[tuple[str, int], float] = {}
    for family, branch, scale, seed, path in specs:
        values = rankic_summary_values(path)
        row = add_summary(
            rows,
            card="C",
            model_family=family,
            branch=branch,
            scale=scale,
            seed_or_stat=seed,
            values=values,
            comparison_level="A-: same seed and same MoE family, but single seed for 1000",
            caveat="Good controlled smoke for industry conditioning; still needs multiseed backfill at scale=1000.",
        )
        m = safe_float(row["macro"])
        if m is not None:
            macros[(family, scale)] = m

    p83_delta = macros.get(("P83 same-capacity Transformer-MoE", 1000), float("nan")) - macros.get(("P83 same-capacity Transformer-MoE", 300), float("nan"))
    p84_delta = macros.get(("P84 industry-aware Transformer-MoE", 1000), float("nan")) - macros.get(("P84 industry-aware Transformer-MoE", 300), float("nan"))
    p84_vs_p83_300 = macros.get(("P84 industry-aware Transformer-MoE", 300), float("nan")) - macros.get(("P83 same-capacity Transformer-MoE", 300), float("nan"))
    p84_vs_p83_1000 = macros.get(("P84 industry-aware Transformer-MoE", 1000), float("nan")) - macros.get(("P83 same-capacity Transformer-MoE", 1000), float("nan"))
    evidence.append(
        {
            "evidence_id": "P95-C1",
            "question": "Does industry conditioning become more useful in a wider universe?",
            "comparison": "P84 industry gate vs P83 no-condition at scale 300 and 1000, seed7",
            "strictness": "Medium-high: same seed and architecture, but only one seed at scale=1000.",
            "metric": f"P84-P83 delta: 300={fmt(p84_vs_p83_300)}, 1000={fmt(p84_vs_p83_1000)}; scale deltas P83={fmt(p83_delta)}, P84={fmt(p84_delta)}",
            "finding": "Absolute macro drops from 300 to 1000, but the industry-conditioned advantage over P83 is larger at 1000.",
            "paper_claim": "Industry information is more valuable when the universe becomes more heterogeneous, even if raw absolute RankIC declines.",
            "next_action": "Backfill P92/P94 condition adapter at scale=1000 with seeds 7/42/2026.",
        }
    )


def collect_p85_p92_p86(rows: list[dict[str, str]], evidence: list[dict[str, str]]) -> None:
    for row in read_csv(METRICS / "p85_transformer_moe_variant_stability.csv"):
        if row.get("scale") == "300" and row.get("variant") == "l1" and row.get("temperature") == "0.7" and row.get("condition_dropout") == "0" and row.get("horizon_specific_gate") == "0":
            add_summary(
                rows,
                card="D",
                model_family="P85 tuned coarse industry_l1 Transformer-MoE",
                branch="scale=300 three-seed stability",
                scale=300,
                seed_or_stat=row.get("seeds", "3 seeds"),
                values={5: safe_float(row.get("h5_mean")), 20: safe_float(row.get("h20_mean")), 30: safe_float(row.get("h30_mean"))},
                comparison_level="A: multiseed selected MoE at scale=300",
                caveat="Strong 300-pool MoE baseline, but no same-config 1000 result.",
            )

    p92_macro: float | None = None
    p95b_macro: float | None = None
    p95b_seed_count = 0
    p95b_seeds = ""
    for row in read_csv(METRICS / "p87_industry_prior_moe_stability.csv"):
        family = row.get("family", "")
        if family.startswith("P92 condition-adapter"):
            out = add_summary(
                rows,
                card="D",
                model_family="P92/P94 condition-to-hidden Transformer-MoE",
                branch="industry supergroup hidden adapter",
                scale=row.get("scale", "300"),
                seed_or_stat=row.get("seeds", "3 seeds"),
                values={5: safe_float(row.get("h5_mean")), 20: safe_float(row.get("h20_mean")), 30: safe_float(row.get("h30_mean"))},
                comparison_level="A: current main MoE, three-seed at scale=300",
                caveat="Main MoE claim at scale=300; P95b scale=1000 is now running and must be interpreted separately.",
            )
            p92_macro = safe_float(out["macro"])
        elif family.startswith("P95b scale1000"):
            seed_count = row.get("seed_count", "")
            p95b_seed_count = int(seed_count) if seed_count.isdigit() else 0
            p95b_seeds = row.get("seeds", "")
            is_complete = p95b_seed_count >= 3
            out = add_summary(
                rows,
                card="D",
                model_family="P95b scale1000 P92/P94 condition-to-hidden Transformer-MoE",
                branch="industry supergroup hidden adapter scale=1000",
                scale=row.get("scale", "1000"),
                seed_or_stat=row.get("seeds", "running"),
                values={5: safe_float(row.get("h5_mean")), 20: safe_float(row.get("h20_mean")), 30: safe_float(row.get("h30_mean"))},
                comparison_level="A-: same P92/P94 configuration at scale=1000; three-seed evidence is required for a final scale claim",
                caveat=(
                    "P95b scale=1000 three-seed run is complete."
                    if is_complete
                    else f"P95b is still running; current seed_count={seed_count}. Treat as partial scale-transfer evidence, not final three-seed conclusion."
                ),
            )
            p95b_macro = safe_float(out["macro"])

    p86_macro: float | None = None
    for row in read_csv(METRICS / "p86_transformer_moe_full_stability.csv"):
        out = add_summary(
            rows,
            card="D",
            model_family=row.get("family", "P86 coarse industry_l1 Transformer-MoE"),
            branch="scale=1000 three-seed full",
            scale=row.get("scale", "1000"),
            seed_or_stat=row.get("seeds", "3 seeds"),
            values={5: safe_float(row.get("h5_mean")), 20: safe_float(row.get("h20_mean")), 30: safe_float(row.get("h30_mean"))},
            comparison_level="B: same MoE family but not same P92 adapter configuration",
            caveat="Important negative/mixed result: naive 1000 coarse gate is weaker than 300 tuned/adapter MoE.",
        )
        p86_macro = safe_float(out["macro"])

    if p92_macro is not None and p95b_macro is not None:
        p95b_status = "three-seed" if p95b_seed_count >= 3 else f"partial {p95b_seed_count}-seed"
        p95b_finding = (
            "The complete P95b scale=1000 result is still below the scale=300 main result, so scale transfer is a negative stress-test result."
            if p95b_seed_count >= 3 and p95b_macro < p92_macro
            else "The current P95b scale=1000 partial result is below the scale=300 main result, so scale transfer is not automatic."
        )
        p95b_next = (
            "Rerun the P97 economic/industry exposure audit on the scale=1000 directions and diagnose universe quality/capacity mismatch."
            if p95b_seed_count >= 3
            else "Let P95b remaining seeds finish, then rerun P97 economic/industry exposure audit on the scale=1000 directions."
        )
        evidence.append(
            {
                "evidence_id": "P95-D0",
                "question": "Does the current main P92/P94 condition-to-hidden MoE transfer from 300 to 1000 stocks?",
                "comparison": f"P92/P94 scale=300 three-seed mean vs P95b same-config scale=1000 {p95b_status} result",
                "strictness": "High after three seeds; medium while P95b is still partial.",
                "metric": f"P92 300 macro={fmt(p92_macro)}, P95b 1000 {p95b_status} macro={fmt(p95b_macro)} seeds={p95b_seeds}",
                "finding": p95b_finding,
                "paper_claim": "The project should present scale effect as a stress test with negative evidence, not as a guaranteed improvement.",
                "next_action": p95b_next,
            }
        )

    if p92_macro is not None and p86_macro is not None:
        evidence.append(
            {
                "evidence_id": "P95-D1",
                "question": "Can we already claim the P92 main MoE has positive scale effect?",
                "comparison": "P92/P94 scale=300 vs P86 coarse MoE scale=1000",
                "strictness": "Low for direct scale claim: configurations differ.",
                "metric": f"P92 300 macro={fmt(p92_macro)}, P86 1000 macro={fmt(p86_macro)}",
                "finding": "No. This is evidence that naive 1000 MoE can degrade, not evidence that P92 scales.",
                "paper_claim": "The scientific gap is now directly tested by P95b; the scale=1000 stress test is negative for the current P92/P94 configuration.",
                "next_action": "Use P99 slice diagnosis and P96 no-prior ablation before deciding whether to try capacity-matched scale=1000 training.",
            }
        )


def collect_p48(rows: list[dict[str, str]], evidence: list[dict[str, str]]) -> None:
    grouped: dict[str, dict[int, float | None]] = {}
    net: dict[str, dict[int, float | None]] = {}
    for row in read_csv(METRICS / "p48_lowmem_rolling_summary.csv"):
        model = row.get("model", "")
        h = int(row.get("horizon", "0"))
        grouped.setdefault(model, {})[h] = safe_float(row.get("board_neutral_rankic_mean"))
        net.setdefault(model, {})[h] = safe_float(row.get("mean_net_long_only_return"))
    base_macro = macro(grouped.get("global_hgb", {}), horizons=(20, 30))
    for model, values in sorted(grouped.items()):
        add_summary(
            rows,
            card="E",
            model_family="P48 3000-pool tabular risk-aware baseline",
            branch=model,
            scale=3000,
            seed_or_stat="5 rolling windows",
            values=values,
            baseline="global_hgb h20/h30 average" if model != "global_hgb" else "",
            baseline_macro=base_macro if model != "global_hgb" else None,
            comparison_level="C: auxiliary non-Transformer scale stress test",
            caveat="Useful to show alpha survives 3000-pool stress, but cannot prove Transformer scale effect.",
        )
    risk_macro = macro(grouped.get("risk_weighted_hgb", {}), horizons=(20, 30))
    delta = risk_macro - base_macro if risk_macro is not None and base_macro is not None else None
    evidence.append(
        {
            "evidence_id": "P95-E1",
            "question": "Does any K-line alpha survive in a 3000-pool setting?",
            "comparison": "P48 risk_weighted_hgb vs global_hgb, h20/h30 rolling board-neutral RankIC",
            "strictness": "Auxiliary: tabular/risk-aware, not TSFM.",
            "metric": f"h20/h30 macro lift={fmt(delta)}",
            "finding": "Yes for risk-weighted tabular alpha; this supports that the signal is not only a small-watchlist artifact.",
            "paper_claim": "Use as robustness motivation, not as the final TSFM model claim.",
            "next_action": "When discussing scale, explicitly separate tabular robustness from Transformer-MoE scale effect.",
        }
    )


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(rows: list[dict[str, str]], fields: list[str]) -> list[str]:
    lines = [
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join("---" for _ in fields) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row.get(field, "") for field in fields) + " |")
    return lines


def build_report(summary_rows: list[dict[str, str]], evidence_rows: list[dict[str, str]]) -> None:
    display_fields = [
        "card",
        "model_family",
        "branch",
        "scale",
        "seed_or_stat",
        "h5",
        "h20",
        "h30",
        "macro",
        "baseline",
        "delta_vs_baseline",
        "comparison_level",
    ]
    evidence_fields = ["evidence_id", "question", "metric", "finding", "paper_claim", "next_action"]
    p95b_rows = [r for r in summary_rows if r.get("model_family", "").startswith("P95b scale1000")]
    if p95b_rows:
        p95b_row = p95b_rows[0]
        p95b_complete = str(p95b_row.get("seed_or_stat", "")).count(",") >= 2
        if p95b_complete:
            p95b_action = (
                "The three-seed result is complete and negative for scale transfer; rerun the P97 economic/industry exposure audit on the scale=1000 directions, "
                "then use P99 slice diagnostics to decide whether to try industry calibration, gate stabilization, or a capacity-matched smoke."
            )
        else:
            p95b_action = (
                "Treat this as partial evidence; wait for the remaining seed(s), then rerun the P97 economic/industry exposure audit on the scale=1000 directions."
            )
        p95b_next = (
            f"P95b is the same P92/P94 condition-to-hidden Transformer-MoE at scale=1000. "
            f"Current completed seeds are `{p95b_row.get('seed_or_stat', '')}` with macro RankIC `{p95b_row.get('macro', '')}`. "
            f"{p95b_action} Only the full three-seed result should decide whether the final MoE innovation truly scales beyond 300 stocks."
        )
    else:
        p95b_next = (
            "P95b should run the current main Transformer-MoE, P92/P94 condition-to-hidden adapter, at scale=1000 with seeds 7/42/2026. "
            "Only the full three-seed result should decide whether the final MoE innovation truly scales beyond 300 stocks."
        )
    lines = [
        "# P95 Data Scale Effect Scientific Benchmark",
        "",
        "## Protocol",
        "",
        "- Research question: does a larger stock universe improve the same financial TSFM family under h5/h20/h30 RankIC?",
        "- Primary metric: date-mean RankIC on the test split; macro is the average of h5/h20/h30 when all three horizons exist.",
        "- Fairness rule: compare within the same model family first. HGB/Ridge 3000-pool results are auxiliary stress tests, not proof that Transformer-MoE scales.",
        "- Claim rule: a scale-effect claim needs same split, same horizons, same model configuration, and ideally three seeds. Mixed or confounded comparisons must be labeled.",
        "",
        "## Summary Table",
        "",
        *markdown_table(summary_rows, display_fields),
        "",
        "## Evidence Matrix",
        "",
        *markdown_table(evidence_rows, evidence_fields),
        "",
        "## Scientific Conclusion",
        "",
        "1. The current evidence does not support a simple monotonic claim like `more stocks always improve training`.",
        "2. P51 and P83/P84 show that expanding from 300 to 1000 can reduce absolute RankIC, probably because the wider universe adds industry heterogeneity, liquidity noise, and long-tail symbols.",
        "3. P84 shows a more useful pattern: the industry-conditioned advantage over the no-condition MoE is larger at 1000 than at 300, so data scale interacts with model structure.",
        "4. P53 shows that raw 1000-pool token adaptation can underperform, but domain adaptation plus multiseed rank ensembling can recover and exceed the 300-pool token reference.",
        "5. P48 supports that K-line/risk alpha can survive a 3000-pool stress test, but this is auxiliary because it is tabular rather than Transformer.",
        "",
        "## Next Controlled Experiment",
        "",
        p95b_next,
        "",
        f"CSV outputs: `{SUMMARY_CSV.relative_to(ROOT)}`, `{EVIDENCE_CSV.relative_to(ROOT)}`.",
        "",
    ]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    summary_rows: list[dict[str, str]] = []
    evidence_rows: list[dict[str, str]] = []

    collect_p30_ridge(summary_rows, evidence_rows)
    collect_p51(summary_rows, evidence_rows)
    collect_p53(summary_rows, evidence_rows)
    collect_p83_p84(summary_rows, evidence_rows)
    collect_p85_p92_p86(summary_rows, evidence_rows)
    collect_p48(summary_rows, evidence_rows)

    write_csv(SUMMARY_CSV, summary_rows, SUMMARY_FIELDS)
    write_csv(EVIDENCE_CSV, evidence_rows, EVIDENCE_FIELDS)
    build_report(summary_rows, evidence_rows)
    print(f"wrote {SUMMARY_CSV}")
    print(f"wrote {EVIDENCE_CSV}")
    print(f"wrote {REPORT_MD}")


if __name__ == "__main__":
    main()
