from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TSFDataset:
    metadata: dict[str, str]
    attributes: list[tuple[str, str]]
    data: pd.DataFrame


def _parse_value(raw: str) -> float:
    value = raw.strip()
    if value in {"?", "NaN", "nan", ""}:
        return float("nan")
    return float(value)


def _parse_timestamp(raw: str):
    value = raw.strip()
    if value in {"?", ""}:
        return pd.NaT
    return pd.to_datetime(value)


def _frequency_to_pandas(freq: str | None) -> str:
    normalized = (freq or "").strip().lower()
    mapping = {
        "daily": "D",
        "weekly": "W",
        "monthly": "MS",
        "quarterly": "QS",
        "yearly": "YS",
        "hourly": "h",
        "half_hourly": "30min",
        "10_minutes": "10min",
        "4_seconds": "4s",
    }
    return mapping.get(normalized, "D")


def read_tsf(path: str | Path) -> TSFDataset:
    """Read a Monash .tsf file into metadata plus long-format observations."""
    path = Path(path)
    metadata: dict[str, str] = {}
    attributes: list[tuple[str, str]] = []
    rows: list[dict] = []
    in_data = False

    with path.open("r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
                continue

            if not in_data:
                lower = line.lower()
                if lower.startswith("@attribute"):
                    _, name, attr_type = line.split(maxsplit=2)
                    attributes.append((name, attr_type))
                elif lower.startswith("@data"):
                    in_data = True
                elif lower.startswith("@"):
                    key_value = line[1:].split(maxsplit=1)
                    key = key_value[0].lower()
                    value = key_value[1] if len(key_value) > 1 else ""
                    metadata[key] = value
                continue

            parts = line.split(":")
            if len(parts) != len(attributes) + 1:
                raise ValueError(
                    f"Unexpected data row with {len(parts)} fields; "
                    f"expected {len(attributes) + 1}: {line[:120]}"
                )

            attr_values = dict(zip((name for name, _ in attributes), parts[:-1], strict=True))
            values = [_parse_value(value) for value in parts[-1].split(",")]

            series_id = (
                attr_values.get("series_name")
                or attr_values.get("series_id")
                or attr_values.get("item_id")
                or f"series_{len(rows)}"
            )
            start_raw = attr_values.get("start_timestamp") or attr_values.get("start")
            start = _parse_timestamp(start_raw) if start_raw is not None else pd.NaT
            freq = _frequency_to_pandas(metadata.get("frequency"))

            if pd.isna(start):
                timestamps = [pd.NaT] * len(values)
            else:
                timestamps = pd.date_range(start=start, periods=len(values), freq=freq)

            for index, (timestamp, value) in enumerate(zip(timestamps, values, strict=True)):
                row = {
                    "series_id": str(series_id),
                    "step": index,
                    "timestamp": timestamp,
                    "value": value,
                }
                for attr_name, attr_value in attr_values.items():
                    row[f"attr_{attr_name}"] = attr_value
                rows.append(row)

    data = pd.DataFrame(rows)
    if not data.empty:
        data["timestamp"] = pd.to_datetime(data["timestamp"])
        data["value"] = data["value"].replace([np.inf, -np.inf], np.nan)
    return TSFDataset(metadata=metadata, attributes=attributes, data=data)
