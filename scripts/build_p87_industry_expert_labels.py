from __future__ import annotations

import argparse
import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


EXPERT_GROUPS: dict[str, tuple[int, str]] = {
    "C_manufacturing": (0, "manufacturing_core"),
    "I_information_technology_services": (1, "technology_growth"),
    "M_research_technical_services": (1, "technology_growth"),
    "J_financials": (2, "finance_property"),
    "K_real_estate": (2, "finance_property"),
    "B_mining": (3, "infrastructure_resources"),
    "D_utilities_power_heat_gas_water": (3, "infrastructure_resources"),
    "E_construction": (3, "infrastructure_resources"),
    "G_transport_storage_post": (3, "infrastructure_resources"),
    "N_water_environment_public_facilities": (3, "infrastructure_resources"),
    "A_agriculture_forestry_livestock_fishery": (4, "consumer_health_services"),
    "F_wholesale_retail": (4, "consumer_health_services"),
    "H_accommodation_catering": (4, "consumer_health_services"),
    "L_leasing_business_services": (4, "consumer_health_services"),
    "O_resident_services_repairs": (4, "consumer_health_services"),
    "P_education": (4, "consumer_health_services"),
    "Q_healthcare_social_work": (4, "consumer_health_services"),
    "R_culture_sports_entertainment": (4, "consumer_health_services"),
    "S_conglomerate": (4, "consumer_health_services"),
    "china_etf": (5, "cross_market_etf"),
    "china_index": (5, "cross_market_etf"),
    "us_etf": (5, "cross_market_etf"),
    "us_equity": (5, "cross_market_etf"),
    "crypto": (5, "cross_market_etf"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build P87 labels: merge fine industry_l1 labels into six MoE expert prior groups."
    )
    parser.add_argument(
        "--input",
        default=str(PROJECT_ROOT / "configs" / "p84_condition_labels.csv"),
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "configs" / "p87_industry_expert_labels.csv"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = Path(args.input)
    output = Path(args.output)
    rows: list[dict[str, str]] = []
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"empty input: {source}")
        for row in reader:
            industry_l1 = row.get("industry_l1", "unknown_industry") or "unknown_industry"
            expert_id, supergroup = EXPERT_GROUPS.get(industry_l1, (5, "cross_market_etf"))
            row["industry_supergroup"] = supergroup
            row["industry_expert_id"] = str(expert_id)
            row["industry_expert_name"] = f"expert_{expert_id}_{supergroup}"
            rows.append(row)

    fieldnames = list(dict.fromkeys([*(reader.fieldnames or []), "industry_supergroup", "industry_expert_id", "industry_expert_name"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    counts: dict[str, int] = {}
    for row in rows:
        key = row["industry_expert_name"]
        counts[key] = counts.get(key, 0) + 1
    print(f"wrote {output} rows={len(rows)}")
    for key, value in sorted(counts.items()):
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
