from __future__ import annotations

import argparse
import csv
import html
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a teacher-facing HTML heatmap for P85 industry-aware Transformer-MoE routing."
    )
    parser.add_argument(
        "--audit-csv",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p85_industry_routing_audit.csv"),
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "demo" / "p85_industry_moe_routing_heatmap.html"),
    )
    parser.add_argument("--top-industries", type=int, default=18)
    return parser.parse_args()


def safe_float(value: object) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return math.nan
    return parsed if math.isfinite(parsed) else math.nan


def safe_int(value: object) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def gate_columns(rows: list[dict[str, str]]) -> list[str]:
    columns: set[str] = set()
    for row in rows:
        columns.update(column for column in row if column.startswith("gate_expert_") and column.endswith("_mean"))

    def index(column: str) -> int:
        try:
            return int(column.split("_")[2])
        except (IndexError, ValueError):
            return 10_000

    return sorted(columns, key=index)


def label_run(row: dict[str, str]) -> str:
    parts = [
        f"seed{row.get('seed', '')}",
        str(row.get("variant", "")),
        f"temp={row.get('temperature', '')}",
        f"cdrop={row.get('condition_dropout', '')}",
        f"hgate={row.get('horizon_specific_gate', '')}",
    ]
    return " / ".join(part for part in parts if part)


def candidate_runs(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    candidates: dict[tuple[str, str, str, str, str], dict[str, str]] = {}
    for row in rows:
        if row.get("family") != "P85 condition/gate tuned MoE":
            continue
        if row.get("variant") != "l1" or row.get("temperature") not in {"0p7", "0.7"}:
            continue
        key = (
            row.get("seed", ""),
            row.get("condition_dropout", ""),
            row.get("horizon_specific_gate", ""),
            row.get("horizon", ""),
            row.get("run_id", ""),
        )
        candidates[key] = row
    ordered = list(candidates.values())
    ordered.sort(
        key=lambda row: (
            0 if row.get("condition_dropout") == "0.05" and row.get("horizon_specific_gate") == "1" else 1,
            0 if row.get("seed") == "7" else 1,
            safe_int(row.get("horizon")),
            row.get("seed", ""),
        )
    )
    return ordered


def select_rows(rows: list[dict[str, str]], top_industries: int) -> tuple[str, list[dict[str, str]]]:
    runs = candidate_runs(rows)
    if not runs:
        return "No P85 l1 run found", []
    selected = runs[0]
    run_key = (
        selected.get("run_id", ""),
        selected.get("seed", ""),
        selected.get("condition_dropout", ""),
        selected.get("horizon_specific_gate", ""),
        selected.get("horizon", ""),
    )
    filtered = [
        row
        for row in rows
        if (
            row.get("run_id", ""),
            row.get("seed", ""),
            row.get("condition_dropout", ""),
            row.get("horizon_specific_gate", ""),
            row.get("horizon", ""),
        )
        == run_key
    ]
    filtered.sort(key=lambda row: safe_int(row.get("row_count")), reverse=True)
    return label_run(selected) + f" / h{selected.get('horizon', '')}", filtered[:top_industries]


def color(weight: float, min_weight: float, max_weight: float) -> str:
    if not math.isfinite(weight):
        return "#f8fafc"
    span = max(max_weight - min_weight, 1e-9)
    t = max(0.0, min(1.0, (weight - min_weight) / span))
    # Blue-green scale with enough contrast on white backgrounds.
    r = int(232 - 154 * t)
    g = int(244 - 54 * t)
    b = int(248 - 46 * t)
    return f"rgb({r},{g},{b})"


def format_float(value: object, digits: int = 4) -> str:
    parsed = safe_float(value)
    return "" if not math.isfinite(parsed) else f"{parsed:.{digits}f}"


def build_html(title: str, rows: list[dict[str, str]], gates: list[str]) -> str:
    values = [safe_float(row.get(column)) for row in rows for column in gates]
    finite = [value for value in values if math.isfinite(value)]
    min_weight = min(finite) if finite else 0.0
    max_weight = max(finite) if finite else 1.0

    body_rows: list[str] = []
    for row in rows:
        cells = [
            f"<td class='industry'>{html.escape(row.get('condition_value', ''))}</td>",
            f"<td>{html.escape(row.get('horizon', ''))}</td>",
            f"<td class='num'>{safe_int(row.get('row_count')):,}</td>",
            f"<td class='num'>{format_float(row.get('pooled_spearman'))}</td>",
            f"<td>{html.escape(row.get('dominant_expert', ''))}</td>",
            f"<td class='num'>{format_float(row.get('gate_spread'))}</td>",
        ]
        for column in gates:
            value = safe_float(row.get(column))
            cells.append(
                "<td class='gate num' style='background:{}'>{}</td>".format(
                    color(value, min_weight, max_weight),
                    "" if not math.isfinite(value) else f"{value:.3f}",
                )
            )
        body_rows.append("<tr>" + "".join(cells) + "</tr>")

    gate_headers = "".join(f"<th>{html.escape(column.replace('_mean', '').replace('gate_', ''))}</th>" for column in gates)
    rows_html = "\n".join(body_rows) if body_rows else "<tr><td colspan='12'>No rows</td></tr>"
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>P85 Industry MoE Routing Heatmap</title>
  <style>
    :root {{
      color-scheme: light;
      --ink: #17202a;
      --muted: #52616f;
      --line: #d8dee6;
      --panel: #f8fafc;
      --accent: #137c74;
    }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: var(--ink);
      background: #ffffff;
    }}
    main {{
      max-width: 1180px;
      margin: 0 auto;
      padding: 28px 20px 40px;
    }}
    header {{
      border-bottom: 1px solid var(--line);
      padding-bottom: 16px;
      margin-bottom: 18px;
    }}
    h1 {{
      font-size: 28px;
      line-height: 1.2;
      margin: 0 0 8px;
      letter-spacing: 0;
    }}
    .subtitle {{
      color: var(--muted);
      font-size: 14px;
      line-height: 1.65;
      max-width: 920px;
    }}
    .run {{
      display: inline-block;
      margin-top: 12px;
      padding: 6px 10px;
      border: 1px solid var(--line);
      background: var(--panel);
      border-radius: 6px;
      color: var(--accent);
      font-size: 13px;
      font-weight: 600;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      table-layout: fixed;
      font-size: 12px;
    }}
    th, td {{
      border-bottom: 1px solid var(--line);
      padding: 8px 7px;
      vertical-align: middle;
      overflow-wrap: anywhere;
    }}
    th {{
      position: sticky;
      top: 0;
      background: #eef3f7;
      z-index: 1;
      text-align: left;
      font-weight: 700;
    }}
    .industry {{ width: 210px; font-weight: 650; }}
    .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .gate {{ color: #102027; font-weight: 650; }}
    .note {{
      margin-top: 16px;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.6;
    }}
    @media (max-width: 760px) {{
      main {{ padding: 18px 12px 28px; }}
      table {{ font-size: 11px; }}
      th, td {{ padding: 6px 5px; }}
      .industry {{ width: 150px; }}
    }}
  </style>
</head>
<body>
<main>
  <header>
    <h1>P85 行业感知 Transformer-MoE 路由热力图</h1>
    <div class="subtitle">
      每一行是一个一级行业/主题，每个 expert 列表示该行业样本在测试集上的平均 MoE gate 权重。
      颜色越深代表该专家权重越高。这里展示的是 soft routing，不代表某个行业被硬分配给单一专家。
    </div>
    <div class="run">{html.escape(title)}</div>
  </header>
  <table>
    <thead>
      <tr>
        <th>industry_l1</th>
        <th>h</th>
        <th>rows</th>
        <th>pooled_spearman</th>
        <th>dominant</th>
        <th>spread</th>
        {gate_headers}
      </tr>
    </thead>
    <tbody>
      {rows_html}
    </tbody>
  </table>
  <div class="note">
    pooled_spearman 只是行业内 pooled test rows 的解释统计，不等同于正式 benchmark 使用的 date-mean RankIC。
    正式模型优劣仍以 P85 tuning report 和 same-seed P83/P84 对照为准。
  </div>
</main>
</body>
</html>
"""


def main() -> None:
    args = parse_args()
    rows = read_rows(Path(args.audit_csv))
    gates = gate_columns(rows)
    title, selected_rows = select_rows(rows, args.top_industries)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(build_html(title, selected_rows, gates), encoding="utf-8")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
