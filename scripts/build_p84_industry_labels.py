from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


KEYWORD_INDUSTRIES: list[tuple[str, str, str]] = [
    ("银行", "financials", "bank"),
    ("证券", "financials", "securities"),
    ("保险", "financials", "insurance"),
    ("地产", "real_estate", "real_estate"),
    ("物业", "real_estate", "property"),
    ("半导体", "technology", "semiconductor"),
    ("芯片", "technology", "semiconductor"),
    ("微", "technology", "electronics"),
    ("科技", "technology", "technology"),
    ("软件", "technology", "software"),
    ("信息", "technology", "software"),
    ("通信", "technology", "communication"),
    ("电信", "technology", "communication"),
    ("电子", "technology", "electronics"),
    ("机器人", "technology", "robotics"),
    ("智能", "technology", "intelligent_manufacturing"),
    ("新能源", "new_energy", "new_energy"),
    ("光伏", "new_energy", "solar"),
    ("电池", "new_energy", "battery"),
    ("锂", "new_energy", "lithium"),
    ("能源", "energy", "energy"),
    ("石油", "energy", "oil"),
    ("煤", "energy", "coal"),
    ("有色", "materials", "nonferrous"),
    ("铝", "materials", "nonferrous"),
    ("铜", "materials", "nonferrous"),
    ("钢", "materials", "steel"),
    ("化工", "materials", "chemical"),
    ("医药", "healthcare", "pharma"),
    ("药", "healthcare", "pharma"),
    ("医疗", "healthcare", "medical"),
    ("生物", "healthcare", "biotech"),
    ("食品", "consumer", "food"),
    ("酒", "consumer", "liquor"),
    ("消费", "consumer", "consumer"),
    ("家电", "consumer", "home_appliance"),
    ("汽车", "auto", "auto"),
    ("车", "auto", "auto"),
    ("军工", "defense", "defense"),
    ("航空", "transportation", "aviation"),
    ("机场", "transportation", "airport"),
    ("航运", "transportation", "shipping"),
    ("港", "transportation", "port"),
    ("电力", "utilities", "power"),
    ("水务", "utilities", "water"),
    ("环保", "utilities", "environmental"),
    ("传媒", "media", "media"),
    ("教育", "education", "education"),
    ("农业", "agriculture", "agriculture"),
    ("种业", "agriculture", "seed"),
    ("牧", "agriculture", "animal_husbandry"),
    ("机械", "manufacturing", "machinery"),
    ("装备", "manufacturing", "equipment"),
    ("重工", "manufacturing", "heavy_industry"),
    ("建筑", "construction", "construction"),
    ("建材", "materials", "building_materials"),
]

CSRC_SECTION_NAMES = {
    "A": "agriculture_forestry_livestock_fishery",
    "B": "mining",
    "C": "manufacturing",
    "D": "utilities_power_heat_gas_water",
    "E": "construction",
    "F": "wholesale_retail",
    "G": "transport_storage_post",
    "H": "accommodation_catering",
    "I": "information_technology_services",
    "J": "financials",
    "K": "real_estate",
    "L": "leasing_business_services",
    "M": "research_technical_services",
    "N": "water_environment_public_facilities",
    "O": "resident_services_repairs",
    "P": "education",
    "Q": "healthcare_social_work",
    "R": "culture_sports_entertainment",
    "S": "conglomerate",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build P84 A-share industry labels for industry-aware Transformer-MoE gates."
    )
    parser.add_argument(
        "--manifest",
        default=str(PROJECT_ROOT / "configs" / "baostock_all_a_universe.csv"),
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "configs" / "a_share_industry_labels.csv"),
    )
    parser.add_argument(
        "--source",
        choices=["auto", "baostock", "fallback"],
        default="auto",
        help="auto tries baostock first and falls back to name-keyword labels.",
    )
    parser.add_argument("--min-baostock-coverage", type=float, default=0.5)
    return parser.parse_args()


def normalize_symbol(symbol: str) -> str:
    symbol = str(symbol).strip()
    if not symbol:
        return symbol
    lower = symbol.lower()
    if lower.startswith("sh."):
        return f"{symbol.split('.', 1)[1]}.SS"
    if lower.startswith("sz."):
        return f"{symbol.split('.', 1)[1]}.SZ"
    if lower.startswith("bj."):
        return f"{symbol.split('.', 1)[1]}.BJ"
    return symbol.upper()


def to_baostock_code(symbol: str, fallback: str = "") -> str:
    if fallback:
        return str(fallback)
    symbol = normalize_symbol(symbol)
    code, _, suffix = symbol.partition(".")
    if suffix == "SS":
        return f"sh.{code}"
    if suffix == "SZ":
        return f"sz.{code}"
    if suffix == "BJ":
        return f"bj.{code}"
    return symbol


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"empty manifest: {path}")
    return rows


def infer_name_industry(name: str) -> tuple[str, str]:
    clean = str(name)
    for keyword, industry_l1, industry_l2 in KEYWORD_INDUSTRIES:
        if keyword in clean:
            return industry_l1, industry_l2
    return "unknown_industry", "unknown_industry"


def fallback_rows(manifest_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for row in manifest_rows:
        symbol = normalize_symbol(row.get("symbol", ""))
        name = row.get("name", "") or row.get("symbol_name", "")
        industry_l1, industry_l2 = infer_name_industry(name)
        out.append(
            {
                "symbol": symbol,
                "name": name,
                "industry_l1": industry_l1,
                "industry_l2": industry_l2,
                "industry_l3": industry_l2,
                "industry_source": "fallback_name_keyword",
                "baostock_code": to_baostock_code(symbol, row.get("baostock_code", "")),
            }
        )
    return out


def first_present(row: dict[str, str], names: list[str]) -> str:
    for name in names:
        value = row.get(name)
        if value:
            return str(value)
    return ""


def parse_baostock_industry(industry: str) -> tuple[str, str, str]:
    text = str(industry).strip()
    if not text:
        return "unknown_industry", "unknown_industry", "unknown_industry"
    match = re.match(r"^([A-Z])(\d+)(.+)$", text)
    if not match:
        label = sanitize_label(text)
        return label, label, label
    section, code, name = match.groups()
    l1 = f"{section}_{CSRC_SECTION_NAMES.get(section, 'unknown_section')}"
    l2 = f"{section}{code}_{name}"
    return l1, l2, l2


def query_baostock_industry_table(bs_module: object) -> dict[str, dict[str, str]]:
    result = bs_module.query_stock_industry()
    fields = list(getattr(result, "fields", []))
    table: dict[str, dict[str, str]] = {}
    while result.next():
        current = dict(zip(fields, result.get_row_data(), strict=False))
        code = str(current.get("code", "")).lower()
        if code:
            table[code] = current
    return table


def baostock_rows(manifest_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    try:
        import baostock as bs
    except ImportError as exc:
        raise RuntimeError("baostock is not installed") from exc

    login = bs.login()
    if getattr(login, "error_code", "") not in {"0", 0}:
        raise RuntimeError(f"baostock login failed: {getattr(login, 'error_msg', '')}")

    out: list[dict[str, str]] = []
    try:
        industry_table = query_baostock_industry_table(bs)
        for row in manifest_rows:
            symbol = normalize_symbol(row.get("symbol", ""))
            name = row.get("name", "") or row.get("symbol_name", "")
            code = to_baostock_code(symbol, row.get("baostock_code", ""))
            industry_l1 = ""
            industry_l2 = ""
            industry_l3 = ""
            current = industry_table.get(str(code).lower(), {})
            industry = first_present(current, ["industry", "industryName1", "industry_sw_l1"])
            industry_l1, industry_l2, industry_l3 = parse_baostock_industry(industry)
            if not industry_l1 or industry_l1 == "unknown_industry":
                industry_l1, industry_l2 = infer_name_industry(name)
                industry_l3 = industry_l2
                source = "fallback_name_keyword"
            else:
                source = "baostock_query_stock_industry"
                industry_l2 = industry_l2 or industry_l1
                industry_l3 = industry_l3 or industry_l2
            out.append(
                {
                    "symbol": symbol,
                    "name": name,
                    "industry_l1": sanitize_label(industry_l1),
                    "industry_l2": sanitize_label(industry_l2),
                    "industry_l3": sanitize_label(industry_l3),
                    "industry_source": source,
                    "baostock_code": code,
                }
            )
    finally:
        bs.logout()
    return out


def sanitize_label(value: str) -> str:
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return "unknown_industry"
    return (
        text.replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(",", "_")
        .replace("（", "_")
        .replace("）", "_")
        .replace("(", "_")
        .replace(")", "_")
        .strip("_")
        or "unknown_industry"
    )


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["symbol", "name", "industry_l1", "industry_l2", "industry_l3", "industry_source", "baostock_code"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def coverage(rows: list[dict[str, str]]) -> float:
    if not rows:
        return 0.0
    known = sum(1 for row in rows if row.get("industry_l1") not in {"", "unknown_industry"})
    return known / len(rows)


def main() -> None:
    args = parse_args()
    manifest_rows = read_manifest(Path(args.manifest))
    rows: list[dict[str, str]]
    if args.source in {"auto", "baostock"}:
        try:
            rows = baostock_rows(manifest_rows)
            if args.source == "auto" and coverage(rows) < args.min_baostock_coverage:
                print(
                    f"baostock coverage {coverage(rows):.3f} below threshold; using fallback labels",
                    file=sys.stderr,
                )
                rows = fallback_rows(manifest_rows)
        except Exception as exc:
            if args.source == "baostock":
                raise
            print(f"baostock unavailable ({exc}); using fallback labels", file=sys.stderr)
            rows = fallback_rows(manifest_rows)
    else:
        rows = fallback_rows(manifest_rows)
    for row in rows:
        for key in ["industry_l1", "industry_l2", "industry_l3"]:
            row[key] = sanitize_label(row.get(key, ""))
    write_rows(Path(args.output), rows)
    print(f"wrote {args.output} rows={len(rows)} coverage={coverage(rows):.3f}")


if __name__ == "__main__":
    main()
