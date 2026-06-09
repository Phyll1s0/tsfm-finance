from __future__ import annotations

import csv
import html
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
DEMO_PATH = PROJECT_ROOT / "demo" / "p87_industry_prior_moe_teacher_demo.html"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def fnum(value: object, digits: int = 4) -> str:
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(parsed):
        return ""
    return f"{parsed:.{digits}f}"


def pct_width(value: object, floor: float = 0.0, ceil: float = 0.15) -> str:
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        parsed = 0.0
    clipped = min(max(parsed, floor), ceil)
    return f"{(clipped - floor) / (ceil - floor) * 100:.1f}%"


def first_row(rows: list[dict[str, str]], **filters: str) -> dict[str, str]:
    for row in rows:
        if all(str(row.get(key, "")) == value for key, value in filters.items()):
            return row
    return {}


def p85_row() -> dict[str, str]:
    rows = read_csv(METRICS_DIR / "p85_transformer_moe_variant_stability.csv")
    return first_row(
        rows,
        scale="300",
        variant="l1",
        temperature="0.7",
        condition_dropout="0",
        horizon_specific_gate="0",
    )


def p86_rows() -> tuple[dict[str, str], list[dict[str, str]]]:
    stability = read_csv(METRICS_DIR / "p86_transformer_moe_full_stability.csv")
    comparison = [
        row
        for row in read_csv(METRICS_DIR / "p86_transformer_moe_full_comparison_summary.csv")
        if row.get("family") == "P86 coarse industry_l1 Transformer-MoE"
    ]
    return (stability[0] if stability else {}, comparison)


def p87_rows() -> tuple[list[dict[str, str]], dict[str, str], dict[str, str]]:
    comparison = read_csv(METRICS_DIR / "p87_industry_prior_moe_comparison_summary.csv")
    p87_smoke = first_row(comparison, family="P87 CPU smoke debug", run_kind="smoke")
    p86_seed7 = first_row(comparison, family="P86 coarse industry_l1 Transformer-MoE", scale="1000", seed="7")
    return comparison, p87_smoke, p86_seed7


def gate_rows() -> list[dict[str, str]]:
    official = METRICS_DIR / "p87_unified_moe_gate_audit_official_overall.csv"
    fallback = METRICS_DIR / "p87_unified_moe_gate_audit_p86_seed7_p87_smoke_overall.csv"
    rows = read_csv(official if official.exists() else fallback)
    wanted = []
    for row in rows:
        if row.get("horizon") in {"5", "20", "30"} and row.get("family") in {
            "P85 selected coarse industry_l1 MoE",
            "P86 coarse industry_l1 MoE",
            "P87 industry-prior MoE",
            "P88 balanced industry-prior MoE",
            "P89 weak balanced industry-prior MoE",
            "P90 entropy-guarded weak-prior MoE",
            "P91 route-prior strength sweep MoE",
            "P91 prior0p001 inverse_sqrt MoE",
            "P91 prior0p002 inverse_sqrt MoE",
            "P91 prior0p005 no_balance MoE",
            "P92 condition-adapter industry MoE",
            "P93 prior0p002 seed2026 confirm MoE",
            "P87 CPU smoke",
        }:
            wanted.append(row)
    return wanted


def stability_row(path: str, family: str) -> dict[str, str]:
    rows = read_csv(METRICS_DIR / path)
    return first_row(rows, family=family) if rows else {}


def status_from_log(path: Path, running_text: str, queued_text: str) -> str:
    if not path.exists():
        return queued_text
    text = path.read_text(encoding="utf-8", errors="ignore")
    if "train scale=" in text and "finished" not in text.rsplit("train scale=", 1)[-1]:
        return running_text
    if "waiting for extra pid_file=results/logs/p89_weak_balanced_industry_prior_moe.pid" in text:
        return "waiting P89"
    if "waiting for extra pid_file=" in text:
        return "waiting"
    if "train scale=" in text:
        return "done/next"
    return queued_text


def metric_card(title: str, value: str, label: str, tone: str = "neutral") -> str:
    return f"""
      <section class="metric {tone}">
        <div class="metric-title">{html.escape(title)}</div>
        <div class="metric-value">{html.escape(value)}</div>
        <div class="metric-label">{html.escape(label)}</div>
      </section>
    """


def run_bar(name: str, value: str, note: str, tone: str = "") -> str:
    return f"""
      <div class="bar-row {tone}">
        <div class="bar-label">{html.escape(name)}</div>
        <div class="bar-track"><span style="width:{pct_width(value)}"></span></div>
        <div class="bar-value">{html.escape(fnum(value, 4))}</div>
        <div class="bar-note">{html.escape(note)}</div>
      </div>
    """


def gate_table(rows: list[dict[str, str]]) -> str:
    body = []
    for row in rows:
        entropy = fnum(row.get("normalized_gate_entropy"), 3)
        spread = fnum(row.get("gate_spread"), 3)
        body.append(
            "<tr>"
            f"<td>{html.escape(row.get('family', ''))}</td>"
            f"<td>{html.escape(row.get('horizon', ''))}</td>"
            f"<td class='num'>{html.escape(entropy)}</td>"
            f"<td class='num'>{html.escape(spread)}</td>"
            f"<td>{html.escape(row.get('dominant_expert', ''))}</td>"
            f"<td class='num'>{html.escape(fnum(row.get('pooled_spearman'), 4))}</td>"
            "</tr>"
        )
    if not body:
        body.append("<tr><td colspan='6'>等待 official gate audit 结果</td></tr>")
    return "\n".join(body)


def main() -> None:
    p85 = p85_row()
    p86_stability, p86_runs = p86_rows()
    comparison, p87_smoke, p86_seed7 = p87_rows()
    p87_stability = stability_row("p87_industry_prior_moe_stability.csv", "P87 industry-prior Transformer-MoE")
    p88_stability = stability_row(
        "p87_industry_prior_moe_stability.csv",
        "P88 balanced industry-prior Transformer-MoE",
    )
    p89_stability = stability_row(
        "p87_industry_prior_moe_stability.csv",
        "P89 weak balanced industry-prior Transformer-MoE",
    )
    p90_stability = stability_row(
        "p87_industry_prior_moe_stability.csv",
        "P90 entropy-guarded weak-prior Transformer-MoE",
    )
    p91_stability = stability_row(
        "p87_industry_prior_moe_stability.csv",
        "P91 prior0p002 inverse_sqrt Transformer-MoE",
    )
    p91_001_stability = stability_row(
        "p87_industry_prior_moe_stability.csv",
        "P91 prior0p001 inverse_sqrt Transformer-MoE",
    )
    p91_no_balance_stability = stability_row(
        "p87_industry_prior_moe_stability.csv",
        "P91 prior0p005 no_balance Transformer-MoE",
    )
    p92_stability = stability_row(
        "p87_industry_prior_moe_stability.csv",
        "P92 condition-adapter industry Transformer-MoE",
    )
    p93_stability = stability_row(
        "p87_industry_prior_moe_stability.csv",
        "P93 prior0p002 seed2026 confirm Transformer-MoE",
    )
    gates = gate_rows()
    p86_seed7_macro = fnum(first_row(p86_runs, seed="7").get("macro_rankic"), 4)
    p86_seed42_macro = fnum(first_row(p86_runs, seed="42").get("macro_rankic"), 4)
    p87_seed7 = first_row(
        comparison,
        family="P87 industry-prior Transformer-MoE",
        run_kind="official",
        scale="300",
        seed="7",
    )
    p88_seed7 = first_row(
        comparison,
        family="P88 balanced industry-prior Transformer-MoE",
        run_kind="official",
        scale="300",
        seed="7",
    )
    p88_seed42 = first_row(
        comparison,
        family="P88 balanced industry-prior Transformer-MoE",
        run_kind="official",
        scale="300",
        seed="42",
    )
    p88_seed2026 = first_row(
        comparison,
        family="P88 balanced industry-prior Transformer-MoE",
        run_kind="official",
        scale="300",
        seed="2026",
    )
    p89_seed7 = first_row(
        comparison,
        family="P89 weak balanced industry-prior Transformer-MoE",
        run_kind="official",
        scale="300",
        seed="7",
    )
    p89_seed42 = first_row(
        comparison,
        family="P89 weak balanced industry-prior Transformer-MoE",
        run_kind="official",
        scale="300",
        seed="42",
    )
    p89_seed2026 = first_row(
        comparison,
        family="P89 weak balanced industry-prior Transformer-MoE",
        run_kind="official",
        scale="300",
        seed="2026",
    )
    p90_seed7 = first_row(
        comparison,
        family="P90 entropy-guarded weak-prior Transformer-MoE",
        run_kind="official",
        scale="300",
        seed="7",
    )
    p90_seed42 = first_row(
        comparison,
        family="P90 entropy-guarded weak-prior Transformer-MoE",
        run_kind="official",
        scale="300",
        seed="42",
    )
    p88_status = status_from_log(PROJECT_ROOT / "results" / "logs" / "p88_balanced_industry_prior_moe.log", "running", "queued")
    p89_status = status_from_log(
        PROJECT_ROOT / "results" / "logs" / "p89_weak_balanced_industry_prior_moe.log",
        "running",
        "queued",
    )
    p90_status = status_from_log(
        PROJECT_ROOT / "results" / "logs" / "p90_entropy_guarded_weak_prior_moe.log",
        "running",
        "queued",
    )
    p91_status = status_from_log(
        PROJECT_ROOT / "results" / "logs" / "p91_route_prior_strength_sweep.log",
        "running/waiting",
        "queued",
    )
    p92_status = status_from_log(
        PROJECT_ROOT / "results" / "logs" / "p92_condition_adapter_moe.log",
        "running/waiting",
        "queued",
    )
    p93_status = status_from_log(
        PROJECT_ROOT / "results" / "logs" / "p93_prior0p002_seed2026_confirm.log",
        "running/waiting",
        "queued",
    )

    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>P87-P94 Transformer-MoE 主创新展示</title>
  <style>
    :root {{
      color-scheme: light;
      --ink: #17212b;
      --muted: #5f6e7a;
      --line: #d8e0e8;
      --panel: #f6f8fb;
      --good: #12715f;
      --warn: #a15b15;
      --bad: #9b3131;
      --blue: #235b8f;
      --accent: #0f766e;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: #ffffff;
      color: var(--ink);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      letter-spacing: 0;
    }}
    main {{
      width: min(1180px, calc(100vw - 28px));
      margin: 0 auto;
      padding: 26px 0 42px;
    }}
    header {{
      border-bottom: 1px solid var(--line);
      padding: 8px 0 18px;
      margin-bottom: 18px;
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: 30px;
      line-height: 1.16;
      letter-spacing: 0;
    }}
    h2 {{
      margin: 0 0 12px;
      font-size: 20px;
      line-height: 1.2;
      letter-spacing: 0;
    }}
    p {{
      color: var(--muted);
      line-height: 1.65;
      margin: 0;
    }}
    .subtitle {{ max-width: 940px; }}
    .band {{
      border-top: 1px solid var(--line);
      padding: 20px 0;
    }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 10px;
    }}
    .metric {{
      border: 1px solid var(--line);
      background: var(--panel);
      padding: 14px;
      min-height: 112px;
    }}
    .metric-title {{
      font-size: 13px;
      color: var(--muted);
      margin-bottom: 10px;
    }}
    .metric-value {{
      font-size: 27px;
      line-height: 1.1;
      font-weight: 760;
      font-variant-numeric: tabular-nums;
      margin-bottom: 8px;
    }}
    .metric-label {{
      font-size: 12px;
      color: var(--muted);
      line-height: 1.45;
    }}
    .positive .metric-value {{ color: var(--good); }}
    .negative .metric-value {{ color: var(--bad); }}
    .pending .metric-value {{ color: var(--warn); }}
    .flow {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 8px;
      align-items: stretch;
    }}
    .flow-step {{
      border: 1px solid var(--line);
      padding: 12px;
      background: #fff;
      min-height: 118px;
    }}
    .flow-step b {{ display: block; margin-bottom: 7px; font-size: 14px; }}
    .flow-step span {{ display: block; color: var(--muted); font-size: 12px; line-height: 1.5; }}
    .bars {{ display: grid; gap: 8px; }}
    .bar-row {{
      display: grid;
      grid-template-columns: 210px 1fr 82px 260px;
      gap: 10px;
      align-items: center;
      font-size: 13px;
    }}
    .bar-label {{ font-weight: 700; }}
    .bar-track {{
      height: 14px;
      background: #e7edf3;
      border: 1px solid #cfd9e3;
      overflow: hidden;
    }}
    .bar-track span {{
      display: block;
      height: 100%;
      background: linear-gradient(90deg, #2f7d72, #6fb2a6);
    }}
    .bar-row.warn .bar-track span {{ background: linear-gradient(90deg, #b86d28, #d9a15e); }}
    .bar-row.bad .bar-track span {{ background: linear-gradient(90deg, #9b3b3b, #c07171); }}
    .bar-value {{
      text-align: right;
      font-variant-numeric: tabular-nums;
      font-weight: 720;
    }}
    .bar-note {{
      color: var(--muted);
      line-height: 1.35;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      table-layout: fixed;
      font-size: 13px;
    }}
    th, td {{
      border-bottom: 1px solid var(--line);
      padding: 9px 8px;
      text-align: left;
      overflow-wrap: anywhere;
    }}
    th {{ background: #edf3f7; color: #26323d; }}
    .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .callout {{
      border-left: 4px solid var(--accent);
      background: #f3faf8;
      padding: 13px 14px;
      color: #28453f;
      line-height: 1.6;
    }}
    .grid2 {{
      display: grid;
      grid-template-columns: 1.05fr 0.95fr;
      gap: 16px;
      align-items: start;
    }}
    @media (max-width: 860px) {{
      .metrics, .flow, .grid2 {{ grid-template-columns: 1fr; }}
      .bar-row {{ grid-template-columns: 1fr; gap: 5px; }}
      .bar-value {{ text-align: left; }}
      h1 {{ font-size: 24px; }}
    }}
  </style>
</head>
<body>
<main>
  <header>
    <h1>Transformer-MoE：从普通行业 gate 到可解释行业专家 prior</h1>
    <p class="subtitle">这页把 MoE 主线讲成一个科学故事：先有 P85 的小规模正证据，再用 P86 放大审计发现普通 gate 不稳，P87/P88 强先验暴露 gate collapse，然后转向 P89/P90/P91 的弱先验软路由，用 P92 检验行业信息是否能直接修正 Transformer hidden representation，并用 P93/P94 分别给 P91/P92 补第三个 seed。</p>
  </header>

  <section class="band">
    <div class="metrics">
      {metric_card("P85 coarse industry_l1", fnum(p85.get("macro_mean"), 4), "scale=300 三 seed macro RankIC；相对 P83/P84 mean 为正", "positive")}
      {metric_card("P86 scale=1000", fnum(p86_stability.get("macro_mean"), 4), "seed7/42 mean；放大后普通 coarse gate 稳健性不足", "negative")}
      {metric_card("P87 official mean", fnum(p87_stability.get("macro_mean"), 4), "三 seed 低于 P83/P84/P85；强 route-prior 过硬", "negative")}
      {metric_card("P87 gate entropy", fnum(p87_seed7.get("normalized_gate_entropy"), 3), "official gate entropy 接近 0，专家化但预测下降", "negative")}
      {metric_card("P88 official mean", fnum(p88_stability.get("macro_mean"), 4) or p88_status, "balanced route-prior 三 seed 仍为负增益，gate 仍接近硬路由", "negative" if p88_stability else "pending")}
      {metric_card("P89 weak-prior mean", fnum(p89_stability.get("macro_mean"), 4) or fnum(p89_seed7.get("macro_rankic"), 4) or p89_status, "三 seed 救回 hard collapse，但均值仍低于 P85 coarse l1", "negative" if p89_stability and float(p89_stability.get("macro_mean", "0") or 0) < 0.129 else ("positive" if p89_seed7 else "pending"))}
      {metric_card("P90 entropy floor", fnum(p90_stability.get("macro_mean"), 4) or fnum(p90_seed7.get("macro_rankic"), 4) or p90_status, "三 seed 几乎复现 P89；低 floor 是 safety guard 负消融", "pending" if not p90_stability else "negative")}
      {metric_card("P91 prior0p002", fnum(p91_stability.get("macro_mean"), 4) or p91_status, "两 seed mixed-positive；P93 seed2026 低于 P85", "warn")}
      {metric_card("P92 hidden adapter", fnum(p92_stability.get("macro_mean"), 4) or p92_status, "三 seed 已超过同 seed P83/P84/P85，当前主卖点", "positive" if p92_stability else "pending")}
      {metric_card("P93 third seed", fnum(p93_stability.get("macro_mean"), 4) or p93_status, "P91 prior=0.002 的 seed2026 确认，低于 P85", "warn" if p93_stability else "pending")}
    </div>
  </section>

  <section class="band">
    <h2>模型工作流</h2>
    <div class="flow">
      <div class="flow-step"><b>P60 checkpoint</b><span>从已训练 PatchTST 初始化共享 K 线 Transformer backbone。</span></div>
      <div class="flow-step"><b>行业标签</b><span>A 股来自 baostock 行业，ETF/主题资产用规则兜底，不使用未来收益。</span></div>
      <div class="flow-step"><b>Soft MoE gate</b><span>hidden + industry embedding 产生 6 个 expert 权重。</span></div>
      <div class="flow-step"><b>P87 prior</b><span>24 类 industry_l1 合并成 6 个 expert prior，弱监督 gate。</span></div>
      <div class="flow-step"><b>P88 balance</b><span>对 route-prior CE 加类别权重，审计样本不均衡偏置。</span></div>
      <div class="flow-step"><b>P89 weak prior</b><span>降低 route-prior 权重，检查专家化能否不牺牲 RankIC。</span></div>
      <div class="flow-step"><b>P90 entropy floor</b><span>限制 gate 过度确定化，让行业偏好保持为软路由。</span></div>
      <div class="flow-step"><b>P91 sweep</b><span>扫描更弱 route-prior 和 no-balance，定位 seed 不稳定来源。</span></div>
      <div class="flow-step"><b>P92 adapter</b><span>把行业 embedding 变成 hidden residual adapter，检验真正行业表征修正。</span></div>
      <div class="flow-step"><b>P93 confirm</b><span>给 P91 prior0p002 补 seed2026，判断 mixed-positive 是否可保留。</span></div>
      <div class="flow-step"><b>P94 confirm</b><span>给 P92 hidden adapter 补 seed2026，判断它能否成为最终主卖点。</span></div>
    </div>
  </section>

  <section class="band grid2">
    <div>
      <h2>RankIC 证据链</h2>
      <div class="bars">
        {run_bar("P85 l1 temp=0.7", p85.get("macro_mean", ""), "scale=300 三 seed，当前正向证据", "")}
        {run_bar("P86 seed7", p86_seed7_macro, "1000 池，输给同 seed P83/P84", "warn")}
        {run_bar("P86 seed42", p86_seed42_macro, "1000 池，只略高于 Ridge reference", "bad")}
        {run_bar("P86 mean", p86_stability.get("macro_mean", ""), "普通 coarse gate 放大后不稳", "bad")}
        {run_bar("P87 smoke", p87_smoke.get("macro_rankic", ""), "只证明工程链路，不参与胜负", "warn")}
        {run_bar("P87 seed7", p87_seed7.get("macro_rankic", ""), "official 首 seed 低于 P83/P84/P85，gate entropy 接近 0", "bad")}
        {run_bar("P87 mean", p87_stability.get("macro_mean", ""), "三 seed 强先验负结果", "bad")}
        {run_bar("P88 seed7", p88_seed7.get("macro_rankic", ""), "类别均衡强先验首 seed 仍为负增益", "bad")}
        {run_bar("P88 seed42", p88_seed42.get("macro_rankic", ""), "第二 seed 继续负增益，val/test 都弱", "bad")}
        {run_bar("P88 seed2026", p88_seed2026.get("macro_rankic", ""), "第三 seed 略高于 P83，但仍低于 P84/P85", "warn")}
        {run_bar("P88 mean", p88_stability.get("macro_mean", ""), "三 seed mean 低于 P83/P84/P85", "bad")}
        {run_bar("P89 seed7", p89_seed7.get("macro_rankic", ""), "weak prior 首 seed 恢复 RankIC", "")}
        {run_bar("P89 seed42", p89_seed42.get("macro_rankic", ""), "第二 seed 低于 P83/P84/P85，暴露不稳定", "bad" if p89_seed42 else "warn")}
        {run_bar("P89 seed2026", p89_seed2026.get("macro_rankic", ""), "第三 seed 高于 P83/P84，但仍低于 P85", "warn" if p89_seed2026 else "warn")}
        {run_bar("P89 mean", p89_stability.get("macro_mean", ""), "三 seed 均值仅略高于 P83，低于 P84/P85", "bad" if p89_stability else "warn")}
        {run_bar("P90 seed7", p90_seed7.get("macro_rankic", ""), "entropy floor=0.35 与 P89 seed7 相同", "warn" if p90_seed7 else "warn")}
        {run_bar("P90 seed42", p90_seed42.get("macro_rankic", ""), "低 entropy floor 基本复现 P89 seed42", "warn" if p90_seed42 else "warn")}
        {run_bar("P90 mean", p90_stability.get("macro_mean", ""), "三 seed mean 仍低于 P85 coarse industry_l1", "bad" if p90_stability else "warn")}
        {run_bar("P91 0.002 mean", p91_stability.get("macro_mean", ""), "两 seed 高于 P83/P84 mean，但仍低于 P85", "warn")}
        {run_bar("P91 0.001 mean", p91_001_stability.get("macro_mean", ""), "更弱 prior，当前两 seed 与 0.002 基本接近", "warn" if p91_001_stability else "warn")}
        {run_bar("P91 no-balance", p91_no_balance_stability.get("macro_mean", ""), "去掉 class balance 后退化，gate 更偏单专家", "bad" if p91_no_balance_stability else "warn")}
        {run_bar("P92 mean", p92_stability.get("macro_mean", ""), "condition-to-hidden adapter，三 seed 超过同 seed P85", "" if p92_stability else "warn")}
        {run_bar("P93 mean", p93_stability.get("macro_mean", ""), "P91 prior=0.002 seed2026 confirm，低于 P85", "warn")}
      </div>
    </div>
    <div>
      <h2>当前结论</h2>
      <div class="callout">
        普通 P86 不能写成最终胜利。P87 三 seed 进一步说明，单纯把 gate 推得更专家化也不够；强先验会让 entropy 接近 0 并损害 RankIC。P88 seed7/42/2026 显示类别均衡本身也不够。P89/P90 证明弱行业先验能把 gate 从 hard collapse 拉回 soft routing，但均值仍低于 P85 coarse industry_l1。P91 prior0p002 的 P93 seed2026 低于 P85，说明弱先验本身不能成为最终主线。P92 hidden adapter 已完成三 seed：mean 超过同 seed P83/P84/P85，且 gate 仍保持 soft routing，因此可以作为 Transformer-MoE 主创新卖点。
      </div>
    </div>
  </section>

  <section class="band">
    <h2>Gate 专家化审计</h2>
    <table>
      <thead>
        <tr>
          <th>run</th>
          <th>horizon</th>
          <th class="num">normalized entropy</th>
          <th class="num">gate spread</th>
          <th>dominant expert</th>
          <th class="num">pooled spearman</th>
        </tr>
      </thead>
      <tbody>
        {gate_table(gates)}
      </tbody>
    </table>
  </section>

  <section class="band">
    <h2>P87/P88/P89/P90/P91/P92/P93/P94 验收标准</h2>
    <table>
      <thead><tr><th>要求</th><th>证据</th><th>当前状态</th></tr></thead>
      <tbody>
        <tr><td>RankIC 不塌</td><td>同 scale/seed 对比 P83/P84/P85</td><td>P89 三 seed 救回 P87/P88，但仍低于 P85</td></tr>
        <tr><td>专家分工更清楚</td><td>normalized entropy、gate spread、行业 dominant expert</td><td>P87 已证明能专家化，但过硬</td></tr>
        <tr><td>不被类别不均衡带偏</td><td>P87 vs P88 balanced route-prior 对照</td><td>P88 三 seed 仍负，official gate audit 已同步</td></tr>
        <tr><td>弱先验恢复 RankIC</td><td>P89 weak balanced prior vs P85/P87</td><td>P89 三 seed mean=0.125046，机制正向但效果未胜</td></tr>
        <tr><td>软路由防塌缩</td><td>P90 entropy floor 的 gate entropy 与 RankIC</td><td>P90 三 seed 完成，结论是 low floor 未带来提升</td></tr>
        <tr><td>先验强度不过硬</td><td>P91 prior=0.002/0.001/no-balance sweep</td><td>P91 已完成：0.002 最好但仍低于 P85；no-balance 退化</td></tr>
        <tr><td>行业信息修正表征</td><td>P92 condition-to-hidden adapter vs P85/P89/P91</td><td>P92/P94 三 seed mean=0.130506，超过同 seed P83/P84/P85</td></tr>
        <tr><td>P91 第三 seed 确认</td><td>P93 prior=0.002 seed2026 vs P85/P89/P90</td><td>P93 已完成，macro=0.129432，低于 P85 seed2026</td></tr>
        <tr><td>P92 第三 seed 确认</td><td>P94 condition adapter seed2026 vs P85/P91</td><td>P94 已完成，macro=0.132200，接近 P85 seed2026 且三 seed mean 胜出</td></tr>
        <tr><td>论文可讲</td><td>正结果和负结果都能解释设计选择</td><td>P85-P94 已形成完整故事线，P92 adapter 可作为主卖点</td></tr>
      </tbody>
    </table>
  </section>
</main>
</body>
</html>
"""
    DEMO_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEMO_PATH.write_text(html_text, encoding="utf-8")
    print(DEMO_PATH)


if __name__ == "__main__":
    main()
