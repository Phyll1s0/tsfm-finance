#!/usr/bin/env python3
"""Build a static P36 teacher demo from P30-P35 result files."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = ROOT / "results/scores/p35_tradability_filtered_candidates.csv"
OUT = ROOT / "demo/p36_all_a_research_demo.html"


P30_SCALE = [
    {"scale": "50", "h5": 0.067691, "h20": 0.068398, "h30": 0.057886},
    {"scale": "100", "h5": 0.071898, "h20": 0.067057, "h30": 0.057399},
    {"scale": "300", "h5": 0.084421, "h20": 0.086298, "h30": 0.073827},
    {"scale": "1000", "h5": 0.089603, "h20": 0.102377, "h30": 0.097611},
    {"scale": "3000", "h5": 0.083793, "h20": 0.097279, "h30": 0.092842},
]

MODEL_AUDIT = [
    {"stage": "P31 1000", "h": "h5", "ridge": 0.086720, "hgb": 0.101840, "note": "nonlinear K-line regime works"},
    {"stage": "P31 1000", "h": "h20", "ridge": 0.102838, "hgb": 0.136399, "note": "strongest nonlinear lift"},
    {"stage": "P31 1000", "h": "h30", "ridge": 0.098613, "hgb": 0.122667, "note": "medium-line lift"},
    {"stage": "P31b 3000", "h": "h5", "ridge": 0.081353, "hgb": 0.087006, "note": "scales to 3000 pool"},
    {"stage": "P31b 3000", "h": "h20", "ridge": 0.104306, "hgb": 0.129826, "note": "best production horizon"},
    {"stage": "P31b 3000", "h": "h30", "ridge": 0.097451, "hgb": 0.116184, "note": "stable lift"},
]

FROZEN_AUDIT = [
    {"h": "h5", "ridge": 0.069210, "hgb": 0.071377},
    {"h": "h20", "ridge": 0.067051, "hgb": 0.091826},
    {"h": "h30", "ridge": 0.061728, "hgb": 0.083584},
]

SELECTOR = [
    {"h": "h5", "model": "global_hgb", "neutral": 0.085502, "net": 0.007883, "turnover": 0.920156},
    {"h": "h20", "model": "board_moe_hgb", "neutral": 0.107314, "net": 0.026935, "turnover": 0.635702},
    {"h": "h30", "model": "board_moe_hgb", "neutral": 0.106011, "net": 0.039526, "turnover": 0.604159},
]

REJECTION_REASONS = [
    {"reason": "low_liquidity", "count": 178},
    {"reason": "st_or_delisting_risk", "count": 146},
    {"reason": "low_price", "count": 122},
    {"reason": "stale_latest_date", "count": 6},
]

REJECTED_TOP = [
    {"rank": 12, "symbol": "688022.SS", "name": "ST瀚川", "reason": "ST + low liquidity"},
    {"rank": 18, "symbol": "300352.SZ", "name": "ST信源", "reason": "ST"},
    {"rank": 21, "symbol": "601010.SS", "name": "ST文峰", "reason": "ST + low price"},
]


def read_candidates() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    rows: list[dict[str, str]] = []
    with CANDIDATES.open(newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            rows.append(row)
    filtered = [r for r in rows if r.get("p35_list") == "filtered"]
    balanced = [r for r in rows if r.get("p35_list") == "board_balanced"]
    return filtered, balanced


def fmt_float(value: str | float, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return ""


def fmt_amount(value: str | float) -> str:
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return ""
    if amount >= 100_000_000:
        return f"{amount / 100_000_000:.2f}亿"
    return f"{amount / 10_000:.0f}万"


def compact_row(row: dict[str, str], rank_key: str) -> dict[str, str]:
    return {
        "rank": row.get(rank_key) or row.get("p35_filtered_rank") or row.get("p34_rank") or "",
        "p34Rank": row.get("p34_rank", ""),
        "symbol": row.get("symbol", ""),
        "name": row.get("name", ""),
        "board": row.get("board_group", ""),
        "date": row.get("date", "")[:10],
        "close": fmt_float(row.get("close", ""), 2),
        "amount": fmt_amount(row.get("amount_proxy", "")),
        "pct": f"{float(row.get('p34_percentile', 0)) * 100:.2f}%",
        "h5": row.get("rank_h5", ""),
        "h20": row.get("rank_h20", ""),
        "h30": row.get("rank_h30", ""),
    }


def table_rows(rows: list[dict[str, str]], keys: list[str]) -> str:
    out: list[str] = []
    for row in rows:
        out.append("<tr>" + "".join(f"<td>{html.escape(str(row.get(k, '')))}</td>" for k in keys) + "</tr>")
    return "\n".join(out)


def scale_bars() -> str:
    max_v = max(max(item["h5"], item["h20"], item["h30"]) for item in P30_SCALE)
    parts: list[str] = []
    for item in P30_SCALE:
        parts.append(
            f"""
            <div class="scale-row">
              <b>{item['scale']}</b>
              <span style="--w:{item['h5'] / max_v * 100:.1f}%">{item['h5']:.3f}</span>
              <span style="--w:{item['h20'] / max_v * 100:.1f}%">{item['h20']:.3f}</span>
              <span style="--w:{item['h30'] / max_v * 100:.1f}%">{item['h30']:.3f}</span>
            </div>
            """
        )
    return "\n".join(parts)


def board_counts(rows: list[dict[str, str]]) -> list[dict[str, str | int]]:
    counts: dict[str, int] = {}
    for row in rows:
        board = row["board"]
        counts[board] = counts.get(board, 0) + 1
    return [{"board": k, "count": v} for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]


def render() -> str:
    filtered_raw, balanced_raw = read_candidates()
    filtered = [compact_row(r, "p35_filtered_rank") for r in filtered_raw[:30]]
    balanced = [compact_row(r, "p35_board_balanced_rank") for r in balanced_raw[:30]]
    filtered_board_counts = board_counts(filtered)
    balanced_board_counts = board_counts(balanced)
    payload = {
        "filtered": filtered,
        "balanced": balanced,
        "filteredBoards": filtered_board_counts,
        "balancedBoards": balanced_board_counts,
    }

    scale_table = table_rows(
        [{"scale": r["scale"], "h5": f"{r['h5']:.6f}", "h20": f"{r['h20']:.6f}", "h30": f"{r['h30']:.6f}"} for r in P30_SCALE],
        ["scale", "h5", "h20", "h30"],
    )
    model_table = table_rows(
        [
            {
                "stage": r["stage"],
                "h": r["h"],
                "ridge": f"{r['ridge']:.6f}",
                "hgb": f"{r['hgb']:.6f}",
                "lift": f"{r['hgb'] - r['ridge']:+.6f}",
                "note": r["note"],
            }
            for r in MODEL_AUDIT
        ],
        ["stage", "h", "ridge", "hgb", "lift", "note"],
    )
    frozen_table = table_rows(
        [{"h": r["h"], "ridge": f"{r['ridge']:.6f}", "hgb": f"{r['hgb']:.6f}", "lift": f"{r['hgb'] - r['ridge']:+.6f}"} for r in FROZEN_AUDIT],
        ["h", "ridge", "hgb", "lift"],
    )
    selector_table = table_rows(
        [{"h": r["h"], "model": r["model"], "neutral": f"{r['neutral']:.6f}", "net": f"{r['net']:.6f}", "turnover": f"{r['turnover']:.3f}"} for r in SELECTOR],
        ["h", "model", "neutral", "net", "turnover"],
    )
    reason_table = table_rows(REJECTION_REASONS, ["reason", "count"])
    rejected_table = table_rows(REJECTED_TOP, ["rank", "symbol", "name", "reason"])

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>P36 全 A 金融 TSFM 研究 Demo</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f6f8fb;
      --surface: #ffffff;
      --surface-2: #eef3f7;
      --ink: #14212b;
      --muted: #667582;
      --line: #d6e0e8;
      --blue: #1f5e99;
      --green: #14745a;
      --amber: #9a6414;
      --red: #ad3f4d;
      --violet: #6351a6;
      --shadow: 0 14px 34px rgba(20, 33, 43, 0.08);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      letter-spacing: 0;
    }}
    button {{ font: inherit; }}
    .app {{
      min-height: 100vh;
      display: grid;
      grid-template-columns: 292px minmax(0, 1fr);
    }}
    aside {{
      position: sticky;
      top: 0;
      height: 100vh;
      background: #fff;
      border-right: 1px solid var(--line);
      padding: 22px 18px;
      display: grid;
      align-content: start;
      gap: 16px;
    }}
    .brand {{ display: grid; gap: 8px; padding-bottom: 15px; border-bottom: 1px solid var(--line); }}
    .brand strong {{ font-size: 20px; line-height: 1.2; }}
    .brand span, .muted {{ color: var(--muted); }}
    .brand span {{ font-size: 12px; line-height: 1.55; }}
    .nav {{ display: grid; gap: 8px; }}
    .nav button {{
      min-height: 42px;
      border: 1px solid var(--line);
      background: #fff;
      color: var(--ink);
      text-align: left;
      padding: 0 12px;
      cursor: pointer;
    }}
    .nav button.active {{ border-color: #b7d7cb; background: #eff8f3; color: var(--green); font-weight: 760; }}
    .note {{
      border: 1px solid #e2c98c;
      background: #fffaf0;
      color: #715013;
      padding: 12px;
      font-size: 12px;
      line-height: 1.55;
    }}
    main {{ min-width: 0; padding: 22px; display: grid; gap: 16px; align-content: start; }}
    header {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 18px;
      align-items: start;
    }}
    h1, h2, h3, p {{ margin: 0; }}
    h1 {{ font-size: 28px; line-height: 1.15; }}
    h2 {{ font-size: 18px; line-height: 1.25; }}
    h3 {{ font-size: 14px; line-height: 1.25; }}
    .lead {{ margin-top: 8px; max-width: 880px; color: var(--muted); line-height: 1.55; }}
    .stamp {{
      min-width: 214px;
      border: 1px solid #b7d7cb;
      background: #eff8f3;
      color: #0f6048;
      padding: 10px 12px;
      font-size: 12px;
      line-height: 1.45;
    }}
    .metric-grid {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; }}
    .metric {{
      min-height: 112px;
      border: 1px solid var(--line);
      background: var(--surface);
      box-shadow: var(--shadow);
      padding: 14px;
      display: grid;
      align-content: space-between;
      gap: 9px;
    }}
    .metric .label {{ color: var(--muted); font-size: 12px; }}
    .metric .value {{ font-size: 24px; line-height: 1; font-weight: 820; }}
    .metric .hint {{ color: var(--muted); font-size: 11px; line-height: 1.35; }}
    .panel {{
      border: 1px solid var(--line);
      background: var(--surface);
      box-shadow: var(--shadow);
      padding: 16px;
    }}
    .section {{ display: none; gap: 14px; }}
    .section.active {{ display: grid; }}
    .grid-2 {{ display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 14px; }}
    .grid-3 {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
    th, td {{ padding: 8px 7px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }}
    th {{ color: var(--muted); font-weight: 760; background: #f7fafc; }}
    td:first-child, th:first-child {{ padding-left: 9px; }}
    .subhead {{ display: flex; justify-content: space-between; gap: 12px; align-items: end; margin-bottom: 10px; }}
    .subhead p {{ color: var(--muted); font-size: 12px; line-height: 1.45; }}
    .scale-chart {{ display: grid; gap: 8px; margin-top: 10px; }}
    .scale-row {{
      display: grid;
      grid-template-columns: 58px repeat(3, minmax(0, 1fr));
      gap: 8px;
      align-items: center;
      font-size: 12px;
    }}
    .scale-row span {{
      min-height: 26px;
      border: 1px solid #cbd8e3;
      background: linear-gradient(90deg, #cde7dc var(--w), #f4f7fa var(--w));
      padding: 5px 7px;
      font-variant-numeric: tabular-nums;
    }}
    .tabs {{ display: inline-grid; grid-auto-flow: column; border: 1px solid var(--line); }}
    .tabs button {{
      min-height: 36px;
      border: 0;
      border-right: 1px solid var(--line);
      background: #fff;
      padding: 0 12px;
      cursor: pointer;
      color: var(--muted);
    }}
    .tabs button:last-child {{ border-right: 0; }}
    .tabs button.active {{ background: #e8f1f8; color: var(--blue); font-weight: 760; }}
    .candidate-table-wrap {{ overflow: auto; max-height: 590px; border: 1px solid var(--line); }}
    .candidate-table-wrap table {{ min-width: 980px; }}
    .pill-row {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .pill {{
      border: 1px solid #cbd8e3;
      background: #f6f9fb;
      color: #385166;
      padding: 6px 8px;
      font-size: 12px;
    }}
    .story {{ display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 10px; }}
    .story-step {{
      min-height: 150px;
      border: 1px solid var(--line);
      background: #fbfcfd;
      padding: 12px;
      display: grid;
      gap: 8px;
      align-content: start;
    }}
    .story-step b {{ color: var(--blue); font-size: 12px; }}
    .story-step strong {{ font-size: 14px; line-height: 1.25; }}
    .story-step p {{ color: var(--muted); font-size: 12px; line-height: 1.45; }}
    .bar-list {{ display: grid; gap: 9px; }}
    .bar-row {{ display: grid; grid-template-columns: 112px 1fr 40px; gap: 8px; align-items: center; font-size: 12px; }}
    .bar-track {{ height: 12px; border: 1px solid var(--line); background: #eef3f7; }}
    .bar-fill {{ height: 100%; background: #8bc8ae; }}
    .risk-card {{
      border-left: 3px solid var(--red);
      background: #fff7f8;
      padding: 11px 12px;
      color: #74313a;
      font-size: 12px;
      line-height: 1.5;
    }}
    @media (max-width: 1080px) {{
      .app {{ grid-template-columns: 1fr; }}
      aside {{ position: static; height: auto; }}
      .nav {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      header, .grid-2, .grid-3, .story {{ grid-template-columns: 1fr; }}
      .metric-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
    @media (max-width: 640px) {{
      main {{ padding: 14px; }}
      aside {{ padding: 14px; }}
      .metric-grid {{ grid-template-columns: 1fr; }}
      h1 {{ font-size: 23px; }}
      .nav {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="app">
    <aside>
      <div class="brand">
        <strong>FinLite All-A TSFM</strong>
        <span>从全 A 规模效应到最新候选排序的机器学习大作业展示页</span>
      </div>
      <nav class="nav" aria-label="Demo sections">
        <button class="active" data-section="overview">总览</button>
        <button data-section="benchmark">标准 Benchmark</button>
        <button data-section="candidates">最新候选</button>
        <button data-section="audit">过滤审计</button>
        <button data-section="story">创新主线</button>
      </nav>
      <div class="note">研究演示，不构成投资建议。模型输出是排序信号，不是保证涨跌的交易指令。</div>
    </aside>
    <main>
      <header>
        <div>
          <h1>全 A 金融 TSFM 研究 Demo：排序信号、市场结构和可交易过滤</h1>
          <p class="lead">P36 聚合 P30-P35：先证明扩大股票池带来规模效应，再验证非线性 K线 regime、frozen-tail 稳健性、板块中性化和成本感知部署，最后输出最新研究候选。</p>
        </div>
        <div class="stamp">
          <b>latest scoring</b><br />
          2026-06-03<br />
          SSH / 3000-pool / 2991 scored
        </div>
      </header>

      <section class="metric-grid">
        <div class="metric"><div class="label">全 A 数据规模</div><div class="value">5108</div><div class="hint">成功合并股票，9,898,274 行 OHLCV</div></div>
        <div class="metric"><div class="label">最强 h20 RankIC</div><div class="value">0.1298</div><div class="hint">P31b 3000 HGB direct</div></div>
        <div class="metric"><div class="label">Frozen h20 RankIC</div><div class="value">0.0918</div><div class="hint">尾段审计仍超过 Ridge</div></div>
        <div class="metric"><div class="label">可评分标的</div><div class="value">2991</div><div class="hint">P34 latest scoring</div></div>
        <div class="metric"><div class="label">过滤通过率</div><div class="value">87.8%</div><div class="hint">2627 / 2991 通过 P35</div></div>
      </section>

      <section id="overview" class="section active">
        <div class="grid-2">
          <div class="panel">
            <div class="subhead"><h2>规模效应曲线</h2><p>Ridge baseline，按股票池规模比较 RankIC</p></div>
            <div class="pill-row"><span class="pill">h5</span><span class="pill">h20</span><span class="pill">h30</span></div>
            <div class="scale-chart">{scale_bars()}</div>
          </div>
          <div class="panel">
            <div class="subhead"><h2>部署选择器</h2><p>用板块中性 RankIC 与成本后净收益共同决定模型</p></div>
            <table><thead><tr><th>horizon</th><th>selected model</th><th>neutral RankIC</th><th>net</th><th>turnover</th></tr></thead><tbody>{selector_table}</tbody></table>
          </div>
        </div>
        <div class="panel">
          <div class="subhead"><h2>当前结论</h2><p>老师能带走的知识点</p></div>
          <div class="story">
            <div class="story-step"><b>P30</b><strong>规模不是装饰</strong><p>从个人观察池扩展到全 A，1000/3000 档 RankIC 明显更稳。</p></div>
            <div class="story-step"><b>P31</b><strong>非线性 K线 regime</strong><p>HGB direct 在 h5/h20/h30 超过 Ridge，中线提升最大。</p></div>
            <div class="story-step"><b>P32</b><strong>尾段审计</strong><p>frozen-tail 中 h20/h30 仍保持优势，降低窗口偶然性。</p></div>
            <div class="story-step"><b>P33</b><strong>板块中性化</strong><p>Global HGB 中性化后仍强，说明不是只押板块 beta。</p></div>
            <div class="story-step"><b>P34</b><strong>最新研究排序</strong><p>把 selector 用到 2026-06-03 最新全 A 3000 池。</p></div>
            <div class="story-step"><b>P35</b><strong>可交易过滤</strong><p>剔除 ST、低流动性、低价和滞后日期，让 demo 更严谨。</p></div>
          </div>
        </div>
      </section>

      <section id="benchmark" class="section">
        <div class="grid-2">
          <div class="panel">
            <div class="subhead"><h2>P30 Scale Benchmark</h2><p>同协议 Ridge baseline</p></div>
            <table><thead><tr><th>scale</th><th>h5</th><th>h20</th><th>h30</th></tr></thead><tbody>{scale_table}</tbody></table>
          </div>
          <div class="panel">
            <div class="subhead"><h2>P31/P31b Nonlinear Lift</h2><p>HGB direct vs Ridge</p></div>
            <table><thead><tr><th>stage</th><th>h</th><th>Ridge</th><th>HGB</th><th>lift</th><th>note</th></tr></thead><tbody>{model_table}</tbody></table>
          </div>
        </div>
        <div class="grid-2">
          <div class="panel">
            <div class="subhead"><h2>P32 Frozen-tail Audit</h2><p>测试尾段 RankIC</p></div>
            <table><thead><tr><th>h</th><th>Ridge</th><th>HGB</th><th>lift</th></tr></thead><tbody>{frozen_table}</tbody></table>
          </div>
          <div class="panel">
            <div class="subhead"><h2>P33 Cost-aware Selector</h2><p>预测强度与部署成本一起看</p></div>
            <table><thead><tr><th>h</th><th>selected</th><th>neutral RankIC</th><th>net</th><th>turnover</th></tr></thead><tbody>{selector_table}</tbody></table>
          </div>
        </div>
      </section>

      <section id="candidates" class="section">
        <div class="panel">
          <div class="subhead">
            <div><h2>最新研究候选</h2><p>Filtered Top 保留原始强信号；Board-balanced Top 限制单一板块集中。</p></div>
            <div class="tabs">
              <button class="active" data-list="filtered">Filtered Top</button>
              <button data-list="balanced">Board-balanced</button>
            </div>
          </div>
          <div class="candidate-table-wrap">
            <table id="candidateTable">
              <thead><tr><th>rank</th><th>P34</th><th>symbol</th><th>name</th><th>board</th><th>date</th><th>close</th><th>amount</th><th>percentile</th><th>h5</th><th>h20</th><th>h30</th></tr></thead>
              <tbody></tbody>
            </table>
          </div>
        </div>
      </section>

      <section id="audit" class="section">
        <div class="grid-2">
          <div class="panel">
            <div class="subhead"><h2>P35 Rejection Reasons</h2><p>2991 个 P34 可评分标的中 364 个被剔除</p></div>
            <table><thead><tr><th>reason</th><th>count</th></tr></thead><tbody>{reason_table}</tbody></table>
          </div>
          <div class="panel">
            <div class="subhead"><h2>Original Top 30 Removed</h2><p>高分但不适合作为研究候选的风险标的</p></div>
            <table><thead><tr><th>P34 rank</th><th>symbol</th><th>name</th><th>reason</th></tr></thead><tbody>{rejected_table}</tbody></table>
          </div>
        </div>
        <div class="grid-2">
          <div class="panel">
            <div class="subhead"><h2>Filtered Top Board Mix</h2><p>强信号集中在创业板和科创板</p></div>
            <div id="filteredBars" class="bar-list"></div>
          </div>
          <div class="panel">
            <div class="subhead"><h2>Board-balanced Mix</h2><p>每个 board 最多 6 只</p></div>
            <div id="balancedBars" class="bar-list"></div>
          </div>
        </div>
        <div class="risk-card">P35 说明了一个很重要的金融机器学习事实：模型的高分并不等价于可执行交易。异常交易状态、高波动和流动性不足会污染排序结果，部署层规则本身就是项目创新的一部分。</div>
      </section>

      <section id="story" class="section">
        <div class="panel">
          <div class="subhead"><h2>和 TimesFM / Chronos / Kronos 的异同</h2><p>报告中可以重点讲的三点</p></div>
          <div class="grid-3">
            <div class="story-step"><b>不同 1</b><strong>任务目标不同</strong><p>TimesFM/Chronos 主要做序列未来值预测；我们把目标改成横截面收益排序，用 RankIC、成本后净收益和换手率评价。</p></div>
            <div class="story-step"><b>不同 2</b><strong>数据结构不同</strong><p>Kronos 更强调 K线 token/价格行为建模；我们在有限算力下使用 K线特征、非线性 ranker 和板块专家近似金融结构。</p></div>
            <div class="story-step"><b>不同 3</b><strong>部署审计不同</strong><p>论文通常强调 benchmark 分数；我们额外加入 frozen-tail、board-neutral、cost-aware 和 tradability-aware 审计。</p></div>
          </div>
        </div>
        <div class="panel">
          <div class="subhead"><h2>最终创新点表达</h2><p>一句话版本</p></div>
          <p class="lead">在有限算力下，我们没有从零训练大模型，而是把金融 TSFM 思想改造成“全 A 横截面排序系统”：用规模扩容获得泛化，用非线性 K线 regime 提升排序，用板块中性和成本约束审计泛化，再用可交易过滤把模型输出变成可解释的研究候选。</p>
        </div>
      </section>
    </main>
  </div>
  <script>
    const payload = {json.dumps(payload, ensure_ascii=False)};
    const sections = [...document.querySelectorAll('.section')];
    const navButtons = [...document.querySelectorAll('.nav button')];
    const listButtons = [...document.querySelectorAll('.tabs button')];
    const tableBody = document.querySelector('#candidateTable tbody');

    function setSection(id) {{
      sections.forEach(section => section.classList.toggle('active', section.id === id));
      navButtons.forEach(button => button.classList.toggle('active', button.dataset.section === id));
    }}

    function renderCandidates(kind) {{
      const rows = payload[kind];
      tableBody.innerHTML = rows.map(row => `
        <tr>
          <td>${{row.rank}}</td><td>${{row.p34Rank}}</td><td>${{row.symbol}}</td><td>${{row.name}}</td>
          <td>${{row.board}}</td><td>${{row.date}}</td><td>${{row.close}}</td><td>${{row.amount}}</td>
          <td>${{row.pct}}</td><td>${{row.h5}}</td><td>${{row.h20}}</td><td>${{row.h30}}</td>
        </tr>
      `).join('');
      listButtons.forEach(button => button.classList.toggle('active', button.dataset.list === kind));
    }}

    function renderBars(targetId, rows) {{
      const target = document.getElementById(targetId);
      const max = Math.max(...rows.map(row => row.count), 1);
      target.innerHTML = rows.map(row => `
        <div class="bar-row">
          <span>${{row.board}}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${{row.count / max * 100}}%"></div></div>
          <b>${{row.count}}</b>
        </div>
      `).join('');
    }}

    navButtons.forEach(button => button.addEventListener('click', () => setSection(button.dataset.section)));
    listButtons.forEach(button => button.addEventListener('click', () => renderCandidates(button.dataset.list)));
    renderCandidates('filtered');
    renderBars('filteredBars', payload.filteredBoards);
    renderBars('balancedBars', payload.balancedBoards);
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
