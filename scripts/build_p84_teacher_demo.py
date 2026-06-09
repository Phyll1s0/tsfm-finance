#!/usr/bin/env python3
"""Build a teacher-facing P84 Transformer-MoE evidence dashboard."""

from __future__ import annotations

import csv
import html
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"
CONFIGS = ROOT / "configs"
OUT = ROOT / "demo" / "p84_transformer_moe_teacher_demo.html"


P60_REFERENCES = [
    {"model": "P60 PatchTST tiny ensemble", "h5": 0.110129, "h20": 0.130091, "h30": 0.127746, "scope": "all-A 300 official"},
    {"model": "P60 PatchTST dm32 ensemble", "h5": 0.108277, "h20": 0.134906, "h30": 0.139007, "scope": "all-A 300 official"},
    {"model": "P44 HGB soft-MoE", "h5": 0.097563, "h20": 0.132125, "h30": 0.119505, "scope": "tabular baseline"},
    {"model": "P84 Transformer-MoE", "h5": None, "h20": None, "h30": None, "scope": "official all-A pending"},
]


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


def fmt(value: Any, digits: int = 6) -> str:
    if value is None or value == "":
        return "pending"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{number:.{digits}f}"


def fmt_short(value: Any) -> str:
    if value is None or value == "":
        return "pending"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(number) >= 1000:
        return f"{number:,.0f}"
    return f"{number:.4f}"


def parse_rankic(path: Path) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = {}
    for row in read_csv(path):
        split = row.get("split", "")
        try:
            horizon = int(float(row.get("horizon", "")))
            value = float(row.get("mean_rankic", ""))
        except ValueError:
            continue
        out.setdefault(split, {})[horizon] = value
    return out


def rankic_rows(path: Path, run: str, label: str, status: str) -> list[dict[str, Any]]:
    values = parse_rankic(path)
    rows: list[dict[str, Any]] = []
    for split in ("val", "test"):
        if split not in values:
            continue
        rows.append(
            {
                "run": run,
                "label": label,
                "status": status,
                "split": split,
                "h5": values[split].get(5),
                "h20": values[split].get(20),
                "h30": values[split].get(30),
            }
        )
    return rows


def load_condition_summary() -> dict[str, Any]:
    rows = read_csv(CONFIGS / "p84_condition_labels.csv")
    sources = Counter(row.get("industry_source", "unknown") for row in rows)
    l1 = len({row.get("industry_l1", "") for row in rows if row.get("industry_l1")})
    l2 = len({row.get("industry_l2", "") for row in rows if row.get("industry_l2")})
    return {
        "rows": len(rows),
        "sources": dict(sources),
        "industry_l1_count": l1,
        "industry_l2_count": l2,
        "theme_rows": sources.get("stock_universes_theme", 0),
        "a_share_rows": sources.get("baostock_query_stock_industry", 0),
    }


def load_smoke_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rows.extend(
        rankic_rows(
            METRICS / "p84_local_synthetic_patchtst_moe_smoke_rankic_summary.csv",
            "synthetic no-init",
            "Synthetic smoke",
            "pipeline only",
        )
    )
    rows.extend(
        rankic_rows(
            METRICS / "p84_local_synthetic_p60init_patchtst_moe_smoke_rankic_summary.csv",
            "synthetic P60-init",
            "Synthetic + P60 init",
            "pipeline only",
        )
    )
    rows.extend(
        rankic_rows(
            METRICS / "p84_local_realdata_personal_watchlist_p60init_theme_smoke_rankic_summary.csv",
            "watchlist theme P60-init",
            "Real-data watchlist",
            "debug only",
        )
    )
    return rows


def load_gate_highlights() -> list[dict[str, Any]]:
    rows = [
        row
        for row in read_csv(METRICS / "p82_gate_condition_audit_separation.csv")
        if "p84_local_realdata_personal_watchlist_p60init_theme_smoke" in row.get("run_id", "")
    ]
    rows.sort(key=lambda row: float(row.get("spread") or 0.0), reverse=True)
    seen: set[tuple[str, str, str]] = set()
    compact: list[dict[str, Any]] = []
    for row in rows:
        key = (row.get("condition_column", ""), row.get("expert", ""), row.get("spread", ""))
        if key in seen:
            continue
        seen.add(key)
        compact.append(row)
        if len(compact) >= 8:
            break
    return compact


def load_goal_audit_summary() -> dict[str, Any]:
    rows = read_csv(METRICS / "p84_goal_completion_audit.csv")
    counts = Counter(row.get("status", "unknown") for row in rows)
    blockers = counts.get("pending_official", 0) + counts.get("missing", 0)
    verdict = "NOT COMPLETE" if blockers else ("COMPLETE" if rows else "pending")
    return {
        "verdict": verdict,
        "done": counts.get("done", 0),
        "pipeline": counts.get("pipeline_done", 0) + counts.get("remote_only", 0),
        "pending": blockers,
    }


def load_decision_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in read_csv(METRICS / "p84_main_selling_point_decision.csv"):
        rows.append(
            {
                "decision": row.get("decision", "pending"),
                "reason": row.get("reason", "pending"),
                "scale": row.get("scale", "pending"),
                "seed": row.get("seed", "pending"),
                "p84_macro_rankic": row.get("p84_macro_rankic", "pending"),
                "p83_reference_macro_rankic": row.get("p83_reference_macro_rankic", "pending"),
                "p60_best_macro_rankic": row.get("p60_best_macro_rankic", "pending"),
                "gate_status": row.get("gate_status", "pending"),
                "max_gate_spread": row.get("max_gate_spread", "pending"),
            }
        )
    return rows


def load_local_ablation_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in read_csv(METRICS / "p84_local_condition_ablation.csv"):
        rows.append(
            {
                "split": row.get("split", ""),
                "horizon": row.get("horizon", ""),
                "p83_nocond_rankic": row.get("p83_nocond_rankic", ""),
                "p84_conditioned_rankic": row.get("p84_conditioned_rankic", ""),
                "delta_p84_minus_p83": row.get("delta_p84_minus_p83", ""),
            }
        )
    return rows


def local_ablation_macro_delta(rows: list[dict[str, Any]]) -> float | None:
    deltas: list[float] = []
    for row in rows:
        if row.get("split") != "test":
            continue
        try:
            deltas.append(float(row.get("delta_p84_minus_p83", "")))
        except ValueError:
            continue
    return sum(deltas) / len(deltas) if deltas else None


def load_summary_rows(path: Path) -> dict[str, dict[int, dict[str, Any]]]:
    out: dict[str, dict[int, dict[str, Any]]] = {}
    for row in read_csv(path):
        split = row.get("split", "")
        try:
            horizon = int(float(row.get("horizon", "")))
        except ValueError:
            continue
        out.setdefault(split, {})[horizon] = row
    return out


def html_table(rows: list[dict[str, Any]], columns: list[tuple[str, str]]) -> str:
    if not rows:
        return '<p class="empty">pending</p>'
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label in columns)
    body: list[str] = []
    for row in rows:
        cells = []
        for key, _ in columns:
            value = row.get(key, "")
            if isinstance(value, float):
                rendered = fmt(value)
            else:
                rendered = str(value) if value is not None else "pending"
            cells.append(f"<td>{html.escape(rendered)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def metric_card(label: str, value: str, foot: str, tone: str = "green") -> str:
    return f"""
    <div class="metric {tone}">
      <span class="label">{html.escape(label)}</span>
      <strong>{html.escape(value)}</strong>
      <span class="foot">{html.escape(foot)}</span>
    </div>
    """


def smoke_bars(rows: list[dict[str, Any]]) -> str:
    test_rows = [row for row in rows if row["split"] == "test"]
    max_abs = max((abs(float(row[key])) for row in test_rows for key in ("h5", "h20", "h30") if row.get(key) is not None), default=1.0)
    parts: list[str] = []
    for row in test_rows:
        bars = []
        for key, label in (("h5", "h5"), ("h20", "h20"), ("h30", "h30")):
            value = row.get(key)
            width = abs(float(value or 0.0)) / max_abs * 100.0
            bars.append(
                f"""
                <div class="bar-row">
                  <span>{label}</span>
                  <div class="bar-track"><i style="width:{width:.1f}%"></i></div>
                  <b>{fmt(value)}</b>
                </div>
                """
            )
        parts.append(
            f"""
            <article class="panel">
              <h3>{html.escape(row['label'])}</h3>
              <p class="muted">{html.escape(row['status'])}</p>
              {''.join(bars)}
            </article>
            """
        )
    return "\n".join(parts)


def gate_bars(rows: list[dict[str, Any]]) -> str:
    max_spread = max((float(row.get("spread") or 0.0) for row in rows), default=1.0)
    parts: list[str] = []
    for row in rows:
        spread = float(row.get("spread") or 0.0)
        width = spread / max_spread * 100.0
        title = f"{row.get('condition_column', '')} / {row.get('expert', '')}"
        min_text = f"{row.get('min_condition', '')}: {fmt(row.get('min_mean_gate'))}"
        max_text = f"{row.get('max_condition', '')}: {fmt(row.get('max_mean_gate'))}"
        parts.append(
            f"""
            <div class="gate-item">
              <div>
                <strong>{html.escape(title)}</strong>
                <p>{html.escape(min_text)} → {html.escape(max_text)}</p>
              </div>
              <div class="bar-track"><i style="width:{width:.1f}%"></i></div>
              <b>{fmt(spread)}</b>
            </div>
            """
        )
    return "\n".join(parts) if parts else '<p class="empty">pending</p>'


def build_payload() -> dict[str, Any]:
    init = read_json(METRICS / "p84_p60_init_coverage_summary.json")
    condition = load_condition_summary()
    smoke = load_smoke_rows()
    real_summary = load_summary_rows(METRICS / "p84_local_realdata_personal_watchlist_p60init_theme_smoke_summary.csv")
    return {
        "init": init,
        "condition": condition,
        "smoke": smoke,
        "gate": load_gate_highlights(),
        "goal_audit": load_goal_audit_summary(),
        "decision": load_decision_rows(),
        "local_ablation": load_local_ablation_rows(),
        "real_summary": real_summary,
    }


def render() -> str:
    payload = build_payload()
    init = payload["init"]
    condition = payload["condition"]
    smoke_rows = payload["smoke"]
    gate_rows = payload["gate"]
    goal_audit = payload["goal_audit"]
    decision_rows = payload["decision"]
    decision_label = decision_rows[0]["decision"] if decision_rows else "pending"
    local_ablation = payload["local_ablation"]
    ablation_delta = local_ablation_macro_delta(local_ablation)
    real_test = payload["real_summary"].get("test", {})
    entropy = next((row.get("mean_gate_entropy") for row in real_test.values() if row.get("mean_gate_entropy")), None)

    ref_rows = [
        {
            "model": row["model"],
            "scope": row["scope"],
            "h5": fmt(row["h5"]),
            "h20": fmt(row["h20"]),
            "h30": fmt(row["h30"]),
        }
        for row in P60_REFERENCES
    ]
    smoke_table = [
        {
            "run": row["run"],
            "split": row["split"],
            "h5": fmt(row["h5"]),
            "h20": fmt(row["h20"]),
            "h30": fmt(row["h30"]),
            "status": row["status"],
        }
        for row in smoke_rows
    ]
    init_rows = [
        {
            "item": "P60 shared backbone loaded",
            "value": f"{init.get('matched_key_count', 'pending')} / {init.get('p60_key_count', 'pending')} keys",
            "note": f"{fmt(init.get('loaded_param_ratio_vs_p60'))} of P60 params",
        },
        {
            "item": "New MoE parameters",
            "value": f"{init.get('missing_key_count_after_load', 'pending')} keys",
            "note": "condition embeddings, gate and expert heads are newly trained",
        },
        {
            "item": "Condition columns",
            "value": ", ".join(init.get("condition_columns", [])) or "pending",
            "note": "industry/theme + board + volatility + liquidity",
        },
    ]

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>P84 Transformer-MoE 主卖点候选</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f5f7f6;
      --surface: #ffffff;
      --surface-2: #eef3f1;
      --ink: #17212b;
      --muted: #63717c;
      --line: #d4dfdc;
      --green: #126b54;
      --blue: #245f8f;
      --amber: #936516;
      --red: #a33d4a;
      --violet: #65518f;
      --soft-green: #e7f4ef;
      --soft-blue: #e8f1f8;
      --soft-amber: #fff6e0;
      --soft-red: #fff0f2;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      min-height: 100vh;
      background: var(--bg);
      color: var(--ink);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      letter-spacing: 0;
    }}
    button {{ font: inherit; }}
    .app {{
      min-height: 100vh;
      display: grid;
      grid-template-columns: 286px minmax(0, 1fr);
    }}
    aside {{
      position: sticky;
      top: 0;
      height: 100vh;
      padding: 20px 16px;
      border-right: 1px solid var(--line);
      background: #ffffff;
      display: grid;
      align-content: start;
      gap: 15px;
    }}
    .brand {{
      display: grid;
      gap: 8px;
      padding-bottom: 14px;
      border-bottom: 1px solid var(--line);
    }}
    .brand strong {{ font-size: 19px; line-height: 1.2; }}
    .brand span, .muted {{ color: var(--muted); }}
    .brand span {{ font-size: 12px; line-height: 1.55; }}
    .nav {{ display: grid; gap: 7px; }}
    .nav button {{
      min-height: 42px;
      border: 1px solid var(--line);
      background: #ffffff;
      color: var(--ink);
      cursor: pointer;
      text-align: left;
      padding: 0 12px;
      border-radius: 6px;
    }}
    .nav button.active {{
      border-color: #a7cfc0;
      background: var(--soft-green);
      color: var(--green);
      font-weight: 760;
    }}
    .warning {{
      border: 1px solid #e2cc91;
      background: var(--soft-amber);
      color: #6e5014;
      border-radius: 6px;
      padding: 12px;
      font-size: 12px;
      line-height: 1.55;
    }}
    main {{
      min-width: 0;
      display: grid;
      align-content: start;
      gap: 14px;
      padding: 20px;
    }}
    header {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 18px;
      align-items: start;
      padding: 8px 0 2px;
    }}
    h1, h2, h3, p {{ margin: 0; }}
    h1 {{ font-size: 28px; line-height: 1.15; max-width: 980px; }}
    h2 {{ font-size: 18px; line-height: 1.25; }}
    h3 {{ font-size: 14px; line-height: 1.25; }}
    .lead {{
      margin-top: 8px;
      max-width: 1020px;
      color: var(--muted);
      line-height: 1.55;
      font-size: 14px;
    }}
    .stamp {{
      width: 270px;
      border: 1px solid #e2cc91;
      background: var(--soft-amber);
      color: #6e5014;
      padding: 11px 12px;
      border-radius: 6px;
      font-size: 12px;
      line-height: 1.45;
    }}
    .metric-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
    }}
    .metric {{
      min-height: 116px;
      border: 1px solid var(--line);
      background: var(--surface);
      border-radius: 6px;
      padding: 13px;
      display: grid;
      align-content: space-between;
      gap: 9px;
    }}
    .metric .label, .metric .foot {{ color: var(--muted); font-size: 12px; line-height: 1.35; }}
    .metric strong {{ font-size: 24px; line-height: 1; }}
    .metric.green strong {{ color: var(--green); }}
    .metric.blue strong {{ color: var(--blue); }}
    .metric.amber strong {{ color: var(--amber); }}
    .metric.red strong {{ color: var(--red); }}
    .section {{ display: none; gap: 14px; }}
    .section.active {{ display: grid; }}
    .band {{
      border-top: 1px solid var(--line);
      border-bottom: 1px solid var(--line);
      background: var(--surface);
      padding: 16px;
    }}
    .band-head {{
      display: flex;
      justify-content: space-between;
      gap: 12px;
      align-items: baseline;
      margin-bottom: 12px;
    }}
    .band-head p {{ color: var(--muted); font-size: 13px; line-height: 1.45; }}
    .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }}
    .grid-3 {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }}
    .panel {{
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #ffffff;
      padding: 14px;
      display: grid;
      gap: 10px;
      align-content: start;
    }}
    .flow {{
      display: grid;
      grid-template-columns: repeat(5, minmax(120px, 1fr));
      gap: 8px;
      align-items: stretch;
    }}
    .node {{
      min-height: 116px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #ffffff;
      padding: 12px;
      display: grid;
      gap: 7px;
      align-content: start;
    }}
    .node b {{ color: var(--green); }}
    .node span {{ color: var(--muted); font-size: 12px; line-height: 1.45; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      border-bottom: 1px solid var(--line);
      padding: 9px 8px;
      text-align: left;
      vertical-align: top;
      overflow-wrap: anywhere;
    }}
    th {{ color: var(--muted); font-size: 12px; font-weight: 760; }}
    .bar-row, .gate-item {{
      display: grid;
      grid-template-columns: 44px minmax(0, 1fr) 88px;
      gap: 9px;
      align-items: center;
      font-size: 12px;
    }}
    .gate-item {{
      grid-template-columns: minmax(230px, 1fr) minmax(130px, 0.9fr) 86px;
      padding: 10px 0;
      border-bottom: 1px solid var(--line);
    }}
    .gate-item p {{ margin-top: 4px; color: var(--muted); line-height: 1.45; }}
    .bar-track {{
      height: 10px;
      background: var(--surface-2);
      border: 1px solid var(--line);
      border-radius: 999px;
      overflow: hidden;
    }}
    .bar-track i {{
      display: block;
      height: 100%;
      background: var(--green);
    }}
    .pill-row {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .pill {{
      border: 1px solid var(--line);
      background: var(--surface-2);
      border-radius: 999px;
      padding: 7px 10px;
      font-size: 12px;
      color: var(--ink);
    }}
    .checklist {{ display: grid; gap: 9px; }}
    .check {{
      border-left: 4px solid var(--green);
      background: #ffffff;
      padding: 10px 12px;
      border-radius: 0 6px 6px 0;
      line-height: 1.45;
      font-size: 13px;
    }}
    .check.pending {{ border-left-color: var(--amber); }}
    .check strong {{ display: block; margin-bottom: 3px; }}
    .empty {{ color: var(--muted); font-size: 13px; }}
    code {{
      background: var(--surface-2);
      border: 1px solid var(--line);
      border-radius: 4px;
      padding: 1px 5px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.92em;
    }}
    @media (max-width: 980px) {{
      .app {{ grid-template-columns: 1fr; }}
      aside {{ position: static; height: auto; border-right: 0; border-bottom: 1px solid var(--line); }}
      header {{ grid-template-columns: 1fr; }}
      .stamp {{ width: auto; }}
      .metric-grid, .grid-2, .grid-3, .flow {{ grid-template-columns: 1fr; }}
      .gate-item {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="app">
    <aside>
      <div class="brand">
        <strong>P84 Transformer-MoE</strong>
        <span>行业条件专家路由，把 PatchTST 主干从“一个统一模型”升级成“按行业与市场状态分工的 TSFM”。</span>
      </div>
      <nav class="nav" aria-label="sections">
        <button class="active" data-section="overview">当前证据</button>
        <button data-section="architecture">模型结构</button>
        <button data-section="benchmark">Benchmark 对照</button>
        <button data-section="gate">Gate 分工</button>
        <button data-section="roadmap">训练路线</button>
      </nav>
      <div class="warning">正式 all-A smoke/full 仍未启动；本页中 P84 local smoke 只证明训练和审计链路，不作为最终论文主表分数。</div>
    </aside>
    <main>
      <header>
        <div>
          <h1>Industry-Aware Transformer-MoE 主卖点候选</h1>
          <p class="lead">P84 的目标不是再做一个表格模型，而是在 P60 PatchTST 表征上加入行业/主题/波动/流动性条件 gate，让不同专家学习不同市场结构。当前阶段已经完成链路、标签、初始化和本地 smoke，等待远端 all-A 正式训练验证。</p>
        </div>
        <div class="stamp">状态：engineering ready, official all-A pending<br />更新：2026-06-07</div>
      </header>

      <section id="overview" class="section active">
        <div class="metric-grid">
          {metric_card("行业/主题标签", f"{condition['rows']:,}", f"A股 {condition['a_share_rows']:,} + 主题/ETF {condition['theme_rows']:,}", "green")}
          {metric_card("P60 初始化参数", f"{int(init.get('loaded_param_count', 0)):,}", f"占 P60 {fmt(init.get('loaded_param_ratio_vs_p60'), 4)}", "blue")}
          {metric_card("真实关注池 smoke", fmt(parse_rankic(METRICS / "p84_local_realdata_personal_watchlist_p60init_theme_smoke_rankic_summary.csv").get("test", {}).get(20)), "h20 RankIC，debug only", "amber")}
          {metric_card("正式 all-A", "pending", "等待远端 preflight + smoke", "red")}
          {metric_card("严格审计", str(goal_audit["verdict"]), f"done {goal_audit['done']} / pending {goal_audit['pending']}", "red")}
          {metric_card("主卖点判定", str(decision_label), "official evidence gate", "red")}
          {metric_card("Local ablation", fmt(ablation_delta), "P84 - P83 test macro, debug only", "blue")}
        </div>
        <div class="band">
          <div class="band-head">
            <h2>已经完成什么</h2>
            <p>这部分可以作为答辩中的“工程与科研严谨性”证据。</p>
          </div>
          <div class="grid-3">
            <article class="panel">
              <h3>行业条件补齐</h3>
              <p class="muted">baostock 行业标签覆盖 5207 只 A 股，`stock_universes.csv` 补齐 ETF 和跨市场主题，使关注池标签覆盖率达到 1.000。</p>
            </article>
            <article class="panel">
              <h3>P60 checkpoint 初始化</h3>
              <p class="muted">共享 PatchTST backbone 可加载 22 个 key / 68300 个参数；MoE gate、condition embeddings、expert heads 保持新训。</p>
            </article>
            <article class="panel">
              <h3>Gate 审计可解释</h3>
              <p class="muted">已能输出每个行业/主题/市场状态对各 expert 的平均权重差异，用来判断 MoE 是否真的分工。</p>
            </article>
          </div>
        </div>
        <div class="band">
          <div class="band-head">
            <h2>链路自检指标</h2>
            <p>只展示 smoke，不把它包装成正式胜负。</p>
          </div>
          <div class="grid-3">{smoke_bars(smoke_rows)}</div>
        </div>
      </section>

      <section id="architecture" class="section">
        <div class="band">
          <div class="band-head">
            <h2>从统一 Transformer 到条件专家</h2>
            <p>P84 的卖点是“行业-aware 路由”，不是简单扩大模型。</p>
          </div>
          <div class="flow">
            <div class="node"><b>1. K线序列</b><span>OHLCV、收益率、波动率、量价结构，按窗口输入。</span></div>
            <div class="node"><b>2. PatchTST 主干</b><span>从 P60 checkpoint 初始化共享表征，保留已学到的时序结构。</span></div>
            <div class="node"><b>3. 条件嵌入</b><span>industry_l1、industry_l2、board、volatility、liquidity。</span></div>
            <div class="node"><b>4. Soft gate</b><span>g = softmax(MLP([h,c]) / tau)，每只股票动态分配专家权重。</span></div>
            <div class="node"><b>5. Expert heads</b><span>return、direction、volatility 多任务输出，支持 h5/h20/h30。</span></div>
          </div>
        </div>
        <div class="band">
          <div class="band-head">
            <h2>初始化审计</h2>
            <p>这说明 P84 不是从零乱训，而是从已经验证过的 P60 TSFM 主干迁移。</p>
          </div>
          {html_table(init_rows, [("item", "项目"), ("value", "数值"), ("note", "解释")])}
          <div class="pill-row" style="margin-top:12px">
            <span class="pill">industry_l1: {init.get("condition_cardinalities", {}).get("industry_l1", "pending")}</span>
            <span class="pill">industry_l2: {init.get("condition_cardinalities", {}).get("industry_l2", "pending")}</span>
            <span class="pill">board_group: {init.get("condition_cardinalities", {}).get("board_group", "pending")}</span>
            <span class="pill">volatility_regime: {init.get("condition_cardinalities", {}).get("volatility_regime", "pending")}</span>
            <span class="pill">liquidity_regime: {init.get("condition_cardinalities", {}).get("liquidity_regime", "pending")}</span>
          </div>
        </div>
      </section>

      <section id="benchmark" class="section">
        <div class="band">
          <div class="band-head">
            <h2>同 benchmark 对照位</h2>
            <p>P84 必须和 P60/P83/P82 在同一 all-A split 下比较，smoke 不能替代正式 benchmark。</p>
          </div>
          {html_table(ref_rows, [("model", "模型"), ("scope", "口径"), ("h5", "h5"), ("h20", "h20"), ("h30", "h30")])}
        </div>
        <div class="band">
          <div class="band-head">
            <h2>主卖点严格判定</h2>
            <p>只有 official all-A P84/P83/gate 证据齐全后，才允许把 P84 升级为主创新。</p>
          </div>
          {html_table(decision_rows, [("decision", "decision"), ("reason", "reason"), ("scale", "scale"), ("seed", "seed"), ("p84_macro_rankic", "P84 macro"), ("p83_reference_macro_rankic", "P83 ref"), ("p60_best_macro_rankic", "P60 ref"), ("gate_status", "gate"), ("max_gate_spread", "max spread")])}
        </div>
        <div class="band">
          <div class="band-head">
            <h2>Local smoke 明细</h2>
            <p>这些数字用于调试训练脚本、标签合并和 gate 输出。</p>
          </div>
          {html_table(smoke_table, [("run", "run"), ("split", "split"), ("h5", "h5"), ("h20", "h20"), ("h30", "h30"), ("status", "状态")])}
        </div>
        <div class="band">
          <div class="band-head">
            <h2>P83/P84 条件消融</h2>
            <p>同一真实关注池 smoke 下，只比较 no-condition MoE 和 industry/theme-conditioned MoE。</p>
          </div>
          {html_table(local_ablation, [("split", "split"), ("horizon", "horizon"), ("p83_nocond_rankic", "P83 no-cond"), ("p84_conditioned_rankic", "P84 cond"), ("delta_p84_minus_p83", "delta")])}
        </div>
      </section>

      <section id="gate" class="section">
        <div class="band">
          <div class="band-head">
            <h2>真实关注池 gate preview</h2>
            <p>当前只是 smoke，但已经能看到 industry_l2 / ETF theme 对 expert 权重有可审计差异。</p>
          </div>
          <div class="grid-2">
            <article class="panel">
              <h3>Gate 熵</h3>
              <p class="muted">真实关注池 P60-init theme smoke 的平均 gate entropy 约为 {fmt(entropy)}；6 expert 的最大熵 log(6)=1.791759，说明 smoke 中没有塌缩到单一专家。</p>
            </article>
            <article class="panel">
              <h3>最强分工信号</h3>
              <p class="muted">当前最大 spread 来自 industry_l2 / gate_expert_0，说明行业二级标签是最有解释力的 gate 条件之一。</p>
            </article>
          </div>
          <div style="margin-top:12px">{gate_bars(gate_rows)}</div>
        </div>
      </section>

      <section id="roadmap" class="section">
        <div class="band">
          <div class="band-head">
            <h2>成为主卖点的验收标准</h2>
            <p>这也是下一轮训练的 TODO 核心。</p>
          </div>
          <div class="checklist">
            <div class="check"> <strong>Strong claim</strong>P84 在 same-scale all-A 上超过 P60/P83，并且 gate 在 industry/regime 上有清晰 separation。</div>
            <div class="check"> <strong>Positive claim</strong>P84 RankIC 为正但低于 P60 ensemble，gate 分工清楚，则写成重要增强分支。</div>
            <div class="check pending"> <strong>Mixed result</strong>RankIC 为正但 gate 接近塌缩，写成条件 MoE 的边界和未来工作。</div>
            <div class="check pending"> <strong>Negative result</strong>低于 P60/P83 且 gate 无分工，则不作为主卖点。</div>
          </div>
        </div>
        <div class="band">
          <div class="band-head">
            <h2>下一步训练</h2>
            <p>远端恢复后按这个顺序推进。</p>
          </div>
          <div class="grid-2">
            <article class="panel">
              <h3>Strict audit</h3>
              <p class="muted">当前 verdict 是 {html.escape(str(goal_audit["verdict"]))}：done={goal_audit["done"]}，pipeline/remote-only={goal_audit["pipeline"]}，official-pending={goal_audit["pending"]}。</p>
            </article>
            <article class="panel">
              <h3>Smoke</h3>
              <p class="muted"><code>SCALES="300 1000" SEEDS="7" EPOCHS=2</code>，先检查数据、显存、gate 不塌缩和 RankIC 正负。</p>
            </article>
            <article class="panel">
              <h3>Full</h3>
              <p class="muted"><code>SCALES="300 1000 3000" SEEDS="7 42 2026" EPOCHS=4</code>，再和 P60/P83/P82/Kronos-style benchmark 做同口径对照。</p>
            </article>
          </div>
        </div>
      </section>
    </main>
  </div>
  <script>
    const buttons = Array.from(document.querySelectorAll(".nav button"));
    const sections = Array.from(document.querySelectorAll(".section"));
    buttons.forEach((button) => {{
      button.addEventListener("click", () => {{
        buttons.forEach((item) => item.classList.remove("active"));
        sections.forEach((item) => item.classList.remove("active"));
        button.classList.add("active");
        document.getElementById(button.dataset.section).classList.add("active");
      }});
    }});
  </script>
</body>
</html>
"""


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
