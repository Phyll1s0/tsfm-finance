from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_UNIVERSE_PATH = PROJECT_ROOT / "configs" / "stock_universes.csv"


def _split_baskets(value: object) -> set[str]:
    if pd.isna(value):
        return set()
    return {item.strip() for item in str(value).split(";") if item.strip()}


def load_universe_manifest(path: str | Path | None = None) -> pd.DataFrame:
    manifest_path = Path(path) if path is not None else DEFAULT_UNIVERSE_PATH
    manifest = pd.read_csv(manifest_path)
    required = {"symbol", "name", "region", "theme", "baskets"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Universe manifest missing columns: {sorted(missing)}")
    manifest["symbol"] = manifest["symbol"].astype(str)
    manifest["baskets"] = manifest["baskets"].fillna("").astype(str)
    return manifest


def select_symbols_from_manifest(
    path: str | Path | None = None,
    baskets: list[str] | None = None,
    regions: list[str] | None = None,
    themes: list[str] | None = None,
) -> list[str]:
    manifest = load_universe_manifest(path)
    mask = pd.Series(True, index=manifest.index)
    if baskets:
        wanted = set(baskets)
        mask &= manifest["baskets"].map(lambda value: bool(_split_baskets(value) & wanted))
    if regions:
        mask &= manifest["region"].isin(regions)
    if themes:
        mask &= manifest["theme"].isin(themes)

    selected = manifest.loc[mask, "symbol"].drop_duplicates().tolist()
    if not selected:
        filters = {
            "baskets": baskets,
            "regions": regions,
            "themes": themes,
        }
        raise ValueError(f"No symbols selected from universe manifest with filters: {filters}")
    return selected


def merge_symbol_lists(*symbol_lists: list[str] | None) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for symbols in symbol_lists:
        if not symbols:
            continue
        for symbol in symbols:
            if symbol not in seen:
                merged.append(symbol)
                seen.add(symbol)
    return merged
