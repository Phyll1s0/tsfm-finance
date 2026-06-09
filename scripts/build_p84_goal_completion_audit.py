#!/usr/bin/env python3
"""Audit whether P84 Transformer-MoE has enough evidence to be a main claim."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"
CONFIGS = ROOT / "configs"
DATA = ROOT / "data" / "processed"
SCRIPTS = ROOT / "scripts"
DEMO = ROOT / "demo"

CSV_OUT = METRICS / "p84_goal_completion_audit.csv"
REPORT_OUT = METRICS / "p84_goal_completion_audit_report.md"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def count_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as handle:
        return max(sum(1 for _ in handle) - 1, 0)


def parse_rankic(path: Path) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = {}
    for row in read_csv(path):
        try:
            horizon = int(float(row.get("horizon", "")))
            value = float(row.get("mean_rankic", ""))
        except ValueError:
            continue
        out.setdefault(row.get("split", ""), {})[horizon] = value
    return out


def fmt(value: Any) -> str:
    if value is None or value == "":
        return "pending"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def add(
    rows: list[dict[str, str]],
    requirement: str,
    status: str,
    evidence: str,
    next_action: str,
) -> None:
    rows.append(
        {
            "requirement": requirement,
            "status": status,
            "evidence": evidence,
            "next_action": next_action,
        }
    )


def audit_labels(rows: list[dict[str, str]]) -> None:
    industry = CONFIGS / "a_share_industry_labels.csv"
    condition = CONFIGS / "p84_condition_labels.csv"
    industry_rows = read_csv(industry)
    condition_rows = read_csv(condition)
    if industry_rows:
        known = [row for row in industry_rows if row.get("industry_l1") not in {"", "unknown_industry"}]
        coverage = len(known) / len(industry_rows)
        status = "done" if len(industry_rows) >= 5000 and coverage >= 0.95 else "weak"
        add(
            rows,
            "补齐 A股行业信息",
            status,
            f"{industry.name}: rows={len(industry_rows)}, coverage={coverage:.3f}",
            "如果远端重建，继续使用 baostock 标签，不要退回 fallback 作为论文证据。",
        )
    else:
        add(rows, "补齐 A股行业信息", "missing", f"missing {industry}", "运行 scripts/build_p84_industry_labels.py")

    if condition_rows:
        sources = Counter(row.get("industry_source", "unknown") for row in condition_rows)
        l1 = len({row.get("industry_l1", "") for row in condition_rows if row.get("industry_l1")})
        l2 = len({row.get("industry_l2", "") for row in condition_rows if row.get("industry_l2")})
        status = "done" if sources.get("baostock_query_stock_industry", 0) >= 5000 else "weak"
        add(
            rows,
            "补齐 ETF/主题条件信息",
            status,
            f"{condition.name}: rows={len(condition_rows)}, l1={l1}, l2={l2}, sources={dict(sources)}",
            "all-A 训练用 A股行业，关注池/demo 用主题标签补齐 ETF。",
        )
    else:
        add(rows, "补齐 ETF/主题条件信息", "missing", f"missing {condition}", "运行 scripts/build_p84_condition_labels.py")


def audit_training_chain(rows: list[dict[str, str]]) -> None:
    train_script = SCRIPTS / "train_p51_financial_patch_transformer.py"
    launch_script = SCRIPTS / "launch_p84_industry_transformer_moe_detached.sh"
    status_script = SCRIPTS / "status_p84_industry_transformer_moe.sh"
    report_script = SCRIPTS / "build_p84_industry_moe_report.py"
    decision_script = SCRIPTS / "build_p84_main_selling_point_decision.py"
    suite_script = SCRIPTS / "launch_p84_official_moe_benchmark_suite_detached.sh"
    suite_status_script = SCRIPTS / "status_p84_official_moe_benchmark_suite.sh"
    train_text = train_script.read_text(encoding="utf-8") if train_script.exists() else ""
    has_moe = "patchtst_moe" in train_text and "--industry-labels" in train_text
    required_scripts = [launch_script, status_script, report_script, decision_script]
    script_status = "done" if has_moe and all(path.exists() for path in required_scripts) else "missing"
    add(
        rows,
        "完成 P84 MoE 训练链路",
        script_status,
        f"model_family_patchtst_moe={has_moe}, scripts={[path.name for path in required_scripts if path.exists()]}",
        "远端恢复后先跑 P84 preflight，再跑 smoke。",
    )

    suite_ready = suite_script.exists() and suite_status_script.exists()
    add(
        rows,
        "完成 official P84/P83 对照 suite",
        "done" if suite_ready else "missing",
        f"scripts={[path.name for path in (suite_script, suite_status_script) if path.exists()]}",
        "远端可读后用 suite 保证 P84/P83/P81/P82 同协议对照和报告自动重建。",
    )

    init = read_json(METRICS / "p84_p60_init_coverage_summary.json")
    if init:
        ratio = init.get("loaded_param_ratio_vs_p60")
        status = "done" if float(ratio or 0.0) >= 0.95 else "weak"
        add(
            rows,
            "完成 P60 checkpoint 初始化审计",
            status,
            (
                f"matched_keys={init.get('matched_key_count')}/{init.get('p60_key_count')}, "
                f"loaded_params={init.get('loaded_param_count')}, ratio_vs_p60={fmt(ratio)}, "
                f"ratio_vs_p84={fmt(init.get('loaded_param_ratio_vs_p84'))}"
            ),
            "论文里写 shared backbone 初始化，不能写完整预测头继承。",
        )
    else:
        add(rows, "完成 P60 checkpoint 初始化审计", "missing", "missing p84_p60_init_coverage_summary.json", "运行 scripts/audit_p84_p60_init_coverage.py")


def smoke_evidence(path: Path) -> str:
    values = parse_rankic(path)
    test = values.get("test", {})
    if not test:
        return f"{path.name}: missing test RankIC"
    return f"{path.name}: test h5={fmt(test.get(5))}, h20={fmt(test.get(20))}, h30={fmt(test.get(30))}"


def local_ablation_evidence() -> str:
    rows = read_csv(METRICS / "p84_local_condition_ablation.csv")
    test_deltas: list[float] = []
    parts: list[str] = []
    for row in rows:
        if row.get("split") != "test":
            continue
        try:
            horizon = int(float(row.get("horizon", "")))
            delta = float(row.get("delta_p84_minus_p83", ""))
            p83 = float(row.get("p83_nocond_rankic", ""))
            p84 = float(row.get("p84_conditioned_rankic", ""))
        except ValueError:
            continue
        test_deltas.append(delta)
        parts.append(f"h{horizon}: p83={p83:.6f}, p84={p84:.6f}, delta={delta:+.6f}")
    if not test_deltas:
        return "missing p84_local_condition_ablation.csv test deltas"
    macro_delta = sum(test_deltas) / len(test_deltas)
    return f"test_macro_delta={macro_delta:+.6f}; " + "; ".join(parts)


def audit_smoke_and_full(rows: list[dict[str, str]]) -> None:
    smoke_files = [
        METRICS / "p84_local_synthetic_patchtst_moe_smoke_rankic_summary.csv",
        METRICS / "p84_local_synthetic_p60init_patchtst_moe_smoke_rankic_summary.csv",
        METRICS / "p84_local_realdata_personal_watchlist_p60init_theme_smoke_rankic_summary.csv",
    ]
    existing = [path for path in smoke_files if path.exists()]
    status = "pipeline_done" if len(existing) == len(smoke_files) else "missing"
    add(
        rows,
        "跑通 local smoke",
        status,
        " | ".join(smoke_evidence(path) for path in existing) if existing else "no local smoke summaries",
        "这些只证明 pipeline/debug，不能进入正式 all-A 主表。",
    )

    ablation_path = METRICS / "p84_local_condition_ablation.csv"
    add(
        rows,
        "跑 P83/P84 local condition ablation",
        "pipeline_done" if ablation_path.exists() else "missing",
        local_ablation_evidence() if ablation_path.exists() else "no p84_local_condition_ablation.csv",
        "这是本地调试证据；正式主张仍需 all-A P83/P84 同 split 对照。",
    )

    feature_files = [DATA / f"p51_all_a_{scale}_features_h5_h20_h30.csv" for scale in (300, 1000, 3000)]
    present_features = [path.name for path in feature_files if path.exists()]
    add(
        rows,
        "准备 all-A feature 数据",
        "remote_only" if not present_features else "partial_local",
        f"local_present={present_features or 'none'}, local_missing={[path.name for path in feature_files if not path.exists()]}",
        "正式 all-A 保持在远端跑；不要用 synthetic 或关注池替代。",
    )

    official = sorted(METRICS.glob("p84_industry_patchtst_moe_from_p60_*_rankic_summary.csv"))
    if official:
        add(
            rows,
            "跑 P84 official all-A smoke/full",
            "done_or_partial",
            f"{len(official)} summary files, latest={official[-1].name}",
            "生成 comparison report，判断是否超过 same-scale P60/P83。",
        )
    else:
        add(
            rows,
            "跑 P84 official all-A smoke/full",
            "pending_official",
            "no p84_industry_patchtst_moe_from_p60_*_rankic_summary.csv found",
            "远端认证恢复后运行 SCALES=\"300 1000\" SEEDS=\"7\" EPOCHS=2 smoke。",
        )

    p83 = sorted(METRICS.glob("p83_patchtst_moe_from_p60_all_a_*_rankic_summary.csv"))
    p81 = sorted(METRICS.glob("p81_patchtst_moe_all_a_*_rankic_summary.csv"))
    p82 = sorted(METRICS.glob("p82_*all_a*_rankic_summary.csv"))
    add(
        rows,
        "跑 P83/P81/P82 official all-A MoE 对照",
        "pending_official" if not (p83 or p81 or p82) else "partial",
        f"p83={len(p83)}, p81={len(p81)}, p82={len(p82)} summary files",
        "P84 要成为主卖点，至少需要 P83 no-industry MoE 和 P60 same-scale 对照。",
    )


def audit_gate_and_materials(rows: list[dict[str, str]]) -> None:
    separation = read_csv(METRICS / "p82_gate_condition_audit_separation.csv")
    local_p84 = [row for row in separation if "p84_local_realdata" in row.get("run_id", "")]
    official_p84 = [row for row in separation if "p84_industry_patchtst_moe_from_p60" in row.get("run_id", "")]
    if local_p84:
        top = max(local_p84, key=lambda row: float(row.get("spread") or 0.0))
        add(
            rows,
            "生成 local gate/行业分工审计",
            "pipeline_done",
            (
                f"local_rows={len(local_p84)}, top={top.get('condition_column')}/{top.get('expert')} "
                f"spread={fmt(top.get('spread'))}"
            ),
            "等待 official P84 directions 后重建 gate audit。",
        )
    else:
        add(rows, "生成 local gate/行业分工审计", "missing", "no local P84 gate separation rows", "运行 scripts/build_p82_gate_condition_audit_report.py")

    if official_p84:
        add(rows, "生成 official gate/行业分工审计", "done_or_partial", f"official_rows={len(official_p84)}", "纳入 P84 主报告。")
    else:
        add(rows, "生成 official gate/行业分工审计", "pending_official", "no official P84 gate separation rows", "需要先跑 official all-A directions。")

    decision_rows = read_csv(METRICS / "p84_main_selling_point_decision.csv")
    if decision_rows:
        decision = decision_rows[0].get("decision", "")
        status = "pending_official" if decision.startswith("PENDING") else "done_or_partial"
        add(
            rows,
            "生成 P84 主卖点严格判定",
            status,
            f"decision={decision}, report=p84_main_selling_point_decision_report.md",
            "official all-A P84/P83/gate 指标齐全后，用 strong/positive/mixed/negative 判定论文定位。",
        )
    else:
        add(
            rows,
            "生成 P84 主卖点严格判定",
            "missing",
            "missing p84_main_selling_point_decision.csv",
            "运行 scripts/build_p84_main_selling_point_decision.py。",
        )

    materials = [
        ROOT / "P84_Industry_Aware_Transformer_MoE_Plan_2026-06-07.md",
        ROOT / "P84_Transformer_MoE_主卖点进度_2026-06-07.md",
        METRICS / "p84_industry_transformer_moe_report.md",
        DEMO / "p84_transformer_moe_teacher_demo.html",
    ]
    existing = [path.name for path in materials if path.exists()]
    status = "done" if len(existing) == len(materials) else "partial"
    add(
        rows,
        "生成论文展示材料",
        status,
        f"existing={existing}",
        "official all-A 出结果后更新主表和 demo pending 区。",
    )


def write_csv(rows: list[dict[str, str]]) -> None:
    CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    with CSV_OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["requirement", "status", "evidence", "next_action"])
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(rows: list[dict[str, str]]) -> str:
    lines = ["| requirement | status | evidence | next action |", "|---|---|---|---|"]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                str(row[column]).replace("\n", " ").replace("|", "/")
                for column in ("requirement", "status", "evidence", "next_action")
            )
            + " |"
        )
    return "\n".join(lines)


def write_report(rows: list[dict[str, str]]) -> None:
    blockers = [row for row in rows if row["status"] in {"pending_official", "missing"}]
    pipeline_only = [row for row in rows if row["status"] in {"pipeline_done", "remote_only"}]
    done = [row for row in rows if row["status"] == "done"]
    verdict = "NOT COMPLETE" if blockers else "COMPLETE"
    lines = [
        "# P84 Goal Completion Audit",
        "",
        f"Verdict: {verdict}",
        "",
        f"Done requirements: {len(done)}",
        f"Pipeline-only / remote-only requirements: {len(pipeline_only)}",
        f"Missing or official-pending requirements: {len(blockers)}",
        "",
        "This audit is intentionally strict: local smoke proves the training pipeline, but it does not prove the official all-A benchmark claim.",
        "",
        "## Requirement Table",
        "",
        markdown_table(rows),
        "",
        "## Current Main Claim Boundary",
        "",
        "Can claim: P84 has an industry/theme-conditioned Transformer-MoE training chain, P60 shared-backbone initialization, local synthetic/real-data smoke, and local gate specialization audit.",
        "",
        "Cannot claim yet: P84 beats P60, P83, Kronos-style baselines, or any official all-A benchmark.",
        "",
        "## Minimum Evidence Needed To Make P84 The Main Selling Point",
        "",
        "1. P84 official all-A smoke with non-collapsed gate.",
        "2. P83 no-industry MoE or same-scale P60 baseline comparison on the same split.",
        "3. Full multi-seed P84 all-A results if smoke is positive.",
        "4. Official gate separation report showing industry/theme/regime specialization.",
        "5. Updated paper/demo table where P84 no longer shows pending in the official benchmark row.",
        "",
    ]
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    rows: list[dict[str, str]] = []
    audit_labels(rows)
    audit_training_chain(rows)
    audit_smoke_and_full(rows)
    audit_gate_and_materials(rows)
    write_csv(rows)
    write_report(rows)
    print(REPORT_OUT)


if __name__ == "__main__":
    main()
