from __future__ import annotations

import argparse
import copy
import contextlib
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tsfm_finance.data.features import _infer_market_region, _infer_theme_group, build_financial_features, finlite_feature_columns
from tsfm_finance.evaluation.metrics import mae, rmse
from tsfm_finance.models.finlite import (
    FinancialDLinear,
    FinancialMultiScalePatchTSTMoE,
    FinancialPatchTransformer,
    FinancialPatchTST,
    FinancialPatchTSTMoE,
)
from tsfm_finance.utils.torch_backend import format_torch_backend_summary


@dataclass(frozen=True)
class PathMetadata:
    symbol: str
    origin_date: str
    split: str
    group_id: int
    condition_values: tuple[str, ...] = ()


class MultiHorizonSequenceStore:
    def __init__(
        self,
        frame: pd.DataFrame,
        feature_columns: list[str],
        horizons: list[int],
        context_length: int,
        return_bins: int,
        condition_columns: list[str] | None = None,
        condition_dropout_token: str | None = None,
        route_prior_column: str | None = None,
    ) -> None:
        if context_length <= 0:
            raise ValueError("context_length must be positive")
        self.feature_columns = feature_columns
        self.horizons = horizons
        self.context_length = int(context_length)
        self.return_bins = int(return_bins)
        self.condition_columns = list(condition_columns or [])
        self.route_prior_column = str(route_prior_column or "")

        required = {"symbol", "date", "split", *feature_columns}
        required.update(self.condition_columns)
        if self.route_prior_column:
            required.add(self.route_prior_column)
        for horizon in horizons:
            required.update(
                {
                    f"target_return_{horizon}",
                    f"train_target_return_{horizon}",
                    f"target_direction_{horizon}",
                    f"target_realized_vol_{horizon}",
                }
            )
            if return_bins > 1:
                required.add(f"target_bin_{horizon}")
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"sequence frame is missing columns: {sorted(missing)}")

        data = frame.copy()
        data["date"] = pd.to_datetime(data["date"])
        data = data.sort_values(["symbol", "date"]).reset_index(drop=True)
        self._data = data
        self._features = data[feature_columns].to_numpy(dtype=np.float32)
        self._train_targets = data[[f"train_target_return_{horizon}" for horizon in horizons]].to_numpy(
            dtype=np.float32
        )
        self._raw_targets = data[[f"target_return_{horizon}" for horizon in horizons]].to_numpy(dtype=np.float32)
        self._directions = data[[f"target_direction_{horizon}" for horizon in horizons]].to_numpy(dtype=np.float32)
        self._vols = data[[f"target_realized_vol_{horizon}" for horizon in horizons]].to_numpy(dtype=np.float32)
        self._bins = (
            data[[f"target_bin_{horizon}" for horizon in horizons]].to_numpy(dtype=np.int64)
            if return_bins > 1
            else None
        )
        self.condition_maps: dict[str, dict[str, int]] = {}
        self._condition_ids: np.ndarray | None = None
        self._condition_dropout_ids: np.ndarray | None = None
        self._route_prior_ids: np.ndarray | None = None
        self.route_prior_map: dict[str, int] = {}
        if self.condition_columns:
            condition_arrays: list[np.ndarray] = []
            dropout_ids: list[int] = []
            for column in self.condition_columns:
                values = data[column].fillna("__missing__").astype(str)
                categories = sorted(values.unique().tolist())
                mapping = {category: idx for idx, category in enumerate(categories)}
                if condition_dropout_token:
                    mapping.setdefault(condition_dropout_token, len(mapping))
                    dropout_ids.append(mapping[condition_dropout_token])
                self.condition_maps[column] = mapping
                condition_arrays.append(values.map(mapping).to_numpy(dtype=np.int64))
            self._condition_ids = np.stack(condition_arrays, axis=1)
            if condition_dropout_token:
                self._condition_dropout_ids = np.array(dropout_ids, dtype=np.int64)
        if self.route_prior_column:
            raw_prior = data[self.route_prior_column]
            numeric_prior = pd.to_numeric(raw_prior, errors="coerce")
            if bool(numeric_prior.notna().all()):
                route_prior_ids = numeric_prior.astype(int).to_numpy(dtype=np.int64)
            else:
                values = raw_prior.fillna("__missing__").astype(str)
                categories = sorted(values.unique().tolist())
                self.route_prior_map = {category: idx for idx, category in enumerate(categories)}
                route_prior_ids = values.map(self.route_prior_map).to_numpy(dtype=np.int64)
            self._route_prior_ids = route_prior_ids
        self._samples_by_split: dict[str, list[tuple[np.ndarray, int, PathMetadata]]] = {
            "train": [],
            "val": [],
            "test": [],
        }
        date_to_group_id: dict[str, dict[str, int]] = {"train": {}, "val": {}, "test": {}}

        for _, symbol_frame in data.groupby("symbol", sort=False):
            indices = symbol_frame.index.to_numpy()
            for position in range(context_length - 1, len(indices)):
                target_idx = int(indices[position])
                split = str(data.at[target_idx, "split"])
                if split not in self._samples_by_split:
                    continue
                context_indices = indices[position - context_length + 1 : position + 1].astype(int)
                if not self._is_valid_sample(context_indices, target_idx):
                    continue
                origin_date = str(pd.Timestamp(data.at[target_idx, "date"]).date())
                if origin_date not in date_to_group_id[split]:
                    date_to_group_id[split][origin_date] = len(date_to_group_id[split])
                metadata = PathMetadata(
                    symbol=str(data.at[target_idx, "symbol"]),
                    origin_date=origin_date,
                    split=split,
                    group_id=date_to_group_id[split][origin_date],
                    condition_values=tuple(str(data.at[target_idx, column]) for column in self.condition_columns),
                )
                self._samples_by_split[split].append((context_indices, target_idx, metadata))

        for split, samples in self._samples_by_split.items():
            if not samples:
                raise ValueError(f"no valid sequence samples for split={split!r}")

    def _is_valid_sample(self, context_indices: np.ndarray, target_idx: int) -> bool:
        arrays = [
            self._features[context_indices],
            self._train_targets[target_idx],
            self._raw_targets[target_idx],
            self._directions[target_idx],
            self._vols[target_idx],
        ]
        if self._bins is not None:
            arrays.append(self._bins[target_idx])
        return bool(all(np.isfinite(array).all() for array in arrays))

    def samples(self, split: str) -> list[tuple[np.ndarray, int, PathMetadata]]:
        return self._samples_by_split[split]


class MultiHorizonSequenceDataset(Dataset):
    def __init__(self, store: MultiHorizonSequenceStore, split: str) -> None:
        self.store = store
        self.split = split
        self._samples = store.samples(split)

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        context_indices, target_idx, metadata = self._samples[idx]
        item = {
            "x": torch.from_numpy(self.store._features[context_indices]),
            "target_path": torch.from_numpy(self.store._train_targets[target_idx].copy()),
            "raw_target_path": torch.from_numpy(self.store._raw_targets[target_idx].copy()),
            "target_direction_path": torch.from_numpy(self.store._directions[target_idx].copy()),
            "target_volatility_path": torch.from_numpy(self.store._vols[target_idx].copy()),
            "group_id": torch.tensor(metadata.group_id, dtype=torch.long),
        }
        if self.store._bins is not None:
            item["target_bin_path"] = torch.from_numpy(self.store._bins[target_idx].copy())
        if self.store._condition_ids is not None:
            item["condition_ids"] = torch.from_numpy(self.store._condition_ids[target_idx].copy())
        if self.store._condition_dropout_ids is not None:
            item["condition_dropout_ids"] = torch.from_numpy(self.store._condition_dropout_ids.copy())
        if self.store._route_prior_ids is not None:
            item["route_prior_id"] = torch.tensor(
                int(self.store._route_prior_ids[target_idx]),
                dtype=torch.long,
            )
        return item

    def metadata(self) -> list[PathMetadata]:
        return [metadata for _, _, metadata in self._samples]

    def grouped_sample_indices(self) -> list[list[int]]:
        groups: dict[int, list[int]] = {}
        for sample_idx, (_, _, metadata) in enumerate(self._samples):
            groups.setdefault(metadata.group_id, []).append(sample_idx)
        return [groups[group_id] for group_id in sorted(groups)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P51 financial patch Transformer: TimesFM-style patches, Chronos-style CE bins, Kronos-style K-line inputs."
    )
    parser.add_argument(
        "--features",
        default=str(PROJECT_ROOT / "data" / "processed" / "p15_finlite_personal_watchlist_etf_features_h5_h20_h30.csv"),
        help="Precomputed feature CSV. Pass an empty string to build from --ohlcv-data.",
    )
    parser.add_argument("--ohlcv-data", default="", help="OHLCV CSV used when --features is empty or missing.")
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "configs" / "baostock_all_a_universe.csv"))
    parser.add_argument(
        "--industry-labels",
        default="",
        help="Optional CSV with symbol, industry_l1, industry_l2 and industry_l3 columns for MoE condition gates.",
    )
    parser.add_argument("--feature-output", default="", help="Optional path for features built from OHLCV.")
    parser.add_argument("--sample-size", default="300")
    parser.add_argument("--min-history-days", type=int, default=720)
    parser.add_argument("--start-date", default="2016-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 20, 30])
    parser.add_argument(
        "--target-transform",
        choices=["raw", "cross_sectional_demean", "cross_sectional_zscore"],
        default="cross_sectional_zscore",
    )
    parser.add_argument("--context-length", type=int, default=60)
    parser.add_argument("--patch-length", type=int, default=5)
    parser.add_argument("--patch-stride", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--batch-mode", choices=["random", "date"], default="date")
    parser.add_argument("--date-batch-count", type=int, default=4)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--head-hidden", type=int, default=128)
    parser.add_argument(
        "--model-family",
        choices=["patch_transformer", "dlinear", "patchtst", "patchtst_moe", "multi_patchtst_moe"],
        default="patch_transformer",
    )
    parser.add_argument("--moe-experts", type=int, default=4)
    parser.add_argument("--moe-gate-temperature", type=float, default=1.0)
    parser.add_argument("--patch-pooling", choices=["mean", "attention"], default="mean")
    parser.add_argument(
        "--multi-patch-lengths",
        type=int,
        nargs="+",
        default=[],
        help="Patch lengths for multi_patchtst_moe. Defaults to patch-length when empty.",
    )
    parser.add_argument(
        "--multi-patch-strides",
        type=int,
        nargs="+",
        default=[],
        help="Patch strides for multi_patchtst_moe. Defaults to patch-stride when empty.",
    )
    parser.add_argument(
        "--moe-condition-columns",
        nargs="*",
        default=[],
        help="Optional categorical/static columns used by the MoE gate, e.g. board_group theme_group volatility_regime.",
    )
    parser.add_argument("--moe-condition-embedding-dim", type=int, default=8)
    parser.add_argument(
        "--moe-condition-adapter-hidden",
        type=int,
        default=0,
        help="Hidden size for an optional condition-to-hidden residual adapter; 0 disables it.",
    )
    parser.add_argument(
        "--moe-condition-adapter-scale",
        type=float,
        default=0.0,
        help="Scale for the optional condition-to-hidden residual adapter; 0 disables it.",
    )
    parser.add_argument(
        "--moe-balance-weight",
        type=float,
        default=0.0,
        help="Optional batch-level load-balancing penalty for patchtst_moe gates.",
    )
    parser.add_argument(
        "--moe-gate-entropy-floor",
        type=float,
        default=0.0,
        help="Optional normalized entropy floor for MoE gate weights; 0 disables the floor.",
    )
    parser.add_argument(
        "--moe-gate-entropy-floor-weight",
        type=float,
        default=0.0,
        help="Penalty weight for keeping normalized MoE gate entropy above --moe-gate-entropy-floor.",
    )
    parser.add_argument(
        "--moe-condition-dropout",
        type=float,
        default=0.0,
        help="Randomly replace MoE condition ids with a learned dropped-condition token during training only.",
    )
    parser.add_argument(
        "--moe-horizon-specific-gate",
        action="store_true",
        help="Make the MoE router produce separate expert weights for each forecast horizon.",
    )
    parser.add_argument(
        "--moe-route-prior-column",
        default="",
        help="Optional integer/categorical column that gives each sample a preferred MoE expert for weak router supervision.",
    )
    parser.add_argument(
        "--moe-route-prior-weight",
        type=float,
        default=0.0,
        help="Cross-entropy weight that nudges the MoE gate toward --moe-route-prior-column expert ids.",
    )
    parser.add_argument(
        "--moe-route-prior-balance",
        choices=["none", "inverse_sqrt", "inverse", "effective"],
        default="none",
        help="Optional class-balanced weights for route-prior CE; useful when industry expert priors are imbalanced.",
    )
    parser.add_argument(
        "--moe-route-prior-effective-beta",
        type=float,
        default=0.999,
        help="Beta used by effective-number class weights when --moe-route-prior-balance=effective.",
    )
    parser.add_argument("--decomposition-kernel", type=int, default=25)
    parser.add_argument("--direction-weight", type=float, default=0.03)
    parser.add_argument("--volatility-weight", type=float, default=0.01)
    parser.add_argument("--rank-weight", type=float, default=0.03)
    parser.add_argument("--rank-margin", type=float, default=0.0)
    parser.add_argument("--rank-temperature", type=float, default=1.0)
    parser.add_argument("--max-rank-assets-per-group", type=int, default=192)
    parser.add_argument(
        "--rank-tail-weight",
        type=float,
        default=1.0,
        help="Extra pairwise-rank weight for pairs whose lower-return asset is in the bottom tail.",
    )
    parser.add_argument(
        "--rank-tail-quantile",
        type=float,
        default=0.2,
        help="Bottom-tail quantile used by --rank-tail-weight.",
    )
    parser.add_argument("--return-bins", type=int, default=16)
    parser.add_argument("--ce-weight", type=float, default=0.02)
    parser.add_argument("--quantiles", type=float, nargs="+", default=[])
    parser.add_argument("--quantile-weight", type=float, default=0.0)
    parser.add_argument(
        "--quantile-horizon-weights",
        type=float,
        nargs="+",
        default=[],
        help="Optional per-horizon multipliers for native quantile loss, matching --horizons.",
    )
    parser.add_argument(
        "--quantile-level-weights",
        type=float,
        nargs="+",
        default=[],
        help="Optional per-quantile multipliers for native quantile loss, matching --quantiles.",
    )
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--clip-features", type=float, default=8.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--backend-check-only", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--model-name", default="p51_financial_patch_transformer")
    parser.add_argument("--output-prefix", default="")
    parser.add_argument("--init-checkpoint", default="", help="Optional checkpoint path used to initialize model_state.")
    parser.add_argument("--init-non-strict", action="store_true", help="Allow missing/unexpected keys when loading --init-checkpoint.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cuda_name(device: torch.device) -> str:
    if device.type != "cuda" or not torch.cuda.is_available():
        return ""
    return str(torch.cuda.get_device_name(device))


def parse_sample_size(value: str, eligible_count: int) -> int:
    value = str(value).strip().lower()
    if value in {"all", "full"}:
        return eligible_count
    size = int(value)
    if size <= 0:
        raise ValueError(f"sample size must be positive: {value}")
    return min(size, eligible_count)


def summarize_availability(path: Path, start_date: str) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, usecols=["symbol", "date"], chunksize=1_000_000):
        chunk["symbol"] = chunk["symbol"].astype(str)
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
        chunk = chunk[chunk["date"] >= pd.Timestamp(start_date)]
        if chunk.empty:
            continue
        parts.append(
            chunk.groupby("symbol", as_index=False).agg(
                row_count=("date", "count"),
                start_date=("date", "min"),
                end_date=("date", "max"),
            )
        )
    if not parts:
        return pd.DataFrame(columns=["symbol", "row_count", "start_date", "end_date"])
    summary = pd.concat(parts, ignore_index=True)
    return (
        summary.groupby("symbol", as_index=False)
        .agg(row_count=("row_count", "sum"), start_date=("start_date", "min"), end_date=("end_date", "max"))
        .sort_values("symbol")
    )


def load_selected_ohlcv(path: Path, selected_symbols: set[str], start_date: str) -> pd.DataFrame:
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, chunksize=500_000):
        chunk["symbol"] = chunk["symbol"].astype(str)
        chunk = chunk[chunk["symbol"].isin(selected_symbols)].copy()
        if chunk.empty:
            continue
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
        chunk = chunk[chunk["date"] >= pd.Timestamp(start_date)]
        if not chunk.empty:
            chunks.append(chunk)
    if not chunks:
        return pd.DataFrame(columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    return pd.concat(chunks, ignore_index=True)


def build_or_load_features(args: argparse.Namespace) -> pd.DataFrame:
    feature_path = Path(args.features) if args.features else None
    if feature_path is not None and feature_path.exists():
        return pd.read_csv(feature_path)
    if not args.ohlcv_data:
        raise ValueError("feature CSV is missing; pass --ohlcv-data to build features from OHLCV")

    ohlcv_path = Path(args.ohlcv_data)
    availability = summarize_availability(ohlcv_path, args.start_date)
    eligible = availability[availability["row_count"] >= args.min_history_days].copy()
    if eligible.empty:
        raise ValueError("no eligible symbols found for P51 feature building")
    symbols = eligible["symbol"].sort_values().to_numpy()
    rng = np.random.default_rng(args.seed)
    rng.shuffle(symbols)
    sample_size = parse_sample_size(args.sample_size, len(symbols))
    selected = set(symbols[:sample_size])
    ohlcv = load_selected_ohlcv(ohlcv_path, selected, args.start_date)
    features = build_financial_features(
        ohlcv,
        horizons=args.horizons,
        train_end=args.train_end,
        val_end=args.val_end,
    )
    if args.feature_output:
        output = Path(args.feature_output)
        output.parent.mkdir(parents=True, exist_ok=True)
        features.to_csv(output, index=False)
    return features


def normalize_features(data: pd.DataFrame, feature_cols: list[str], clip: float) -> pd.DataFrame:
    train = data[data["split"] == "train"]
    mean = train[feature_cols].mean()
    std = train[feature_cols].std(ddof=0).replace(0, np.nan).fillna(1.0)
    normalized = data.copy()
    normalized[feature_cols] = (normalized[feature_cols] - mean) / std
    normalized[feature_cols] = normalized[feature_cols].clip(lower=-clip, upper=clip)
    return normalized


def add_training_targets(data: pd.DataFrame, horizons: list[int], transform: str) -> pd.DataFrame:
    out = data.copy()
    for horizon in horizons:
        target_col = f"target_return_{horizon}"
        if target_col not in out.columns:
            raise ValueError(f"missing target column: {target_col}")
        if transform == "raw":
            out[f"train_target_return_{horizon}"] = out[target_col]
        else:
            grouped = out.groupby("date")[target_col]
            center = grouped.transform("mean")
            if transform == "cross_sectional_demean":
                out[f"train_target_return_{horizon}"] = out[target_col] - center
            else:
                scale = grouped.transform(lambda values: values.std(ddof=0)).replace(0, np.nan)
                out[f"train_target_return_{horizon}"] = ((out[target_col] - center) / scale).fillna(0.0)
    return out


def add_return_bins(data: pd.DataFrame, horizons: list[int], return_bins: int) -> tuple[pd.DataFrame, dict[int, list[float]]]:
    out = data.copy()
    edges: dict[int, list[float]] = {}
    if return_bins <= 1:
        return out, edges
    quantiles = np.linspace(0.0, 1.0, return_bins + 1)[1:-1]
    train = out[out["split"] == "train"]
    for horizon in horizons:
        col = f"train_target_return_{horizon}"
        values = train[col].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        if len(values) < return_bins * 4:
            raise ValueError(f"not enough train targets to build bins for h{horizon}")
        current_edges = np.unique(np.quantile(values, quantiles)).astype(float)
        edges[horizon] = [float(value) for value in current_edges]
        out[f"target_bin_{horizon}"] = np.digitize(out[col].to_numpy(dtype=float), current_edges).astype(int)
    return out, edges


def infer_board_group(symbol: str) -> str:
    symbol = str(symbol)
    code = symbol.split(".", 1)[0]
    suffix = symbol.split(".", 1)[1] if "." in symbol else ""
    if suffix in {"SS", "SH"}:
        if code.startswith("688"):
            return "sse_star"
        return "sse_main"
    if suffix == "SZ":
        if code.startswith(("300", "301")):
            return "sz_chinext"
        if code.startswith(("002", "003")):
            return "sz_sme"
        return "sz_main"
    if suffix == "BJ":
        return "bse"
    return "other"


def normalize_symbol_for_join(symbol: str) -> str:
    symbol = str(symbol).strip()
    lower = symbol.lower()
    if lower.startswith("sh."):
        return f"{symbol.split('.', 1)[1]}.SS"
    if lower.startswith("sz."):
        return f"{symbol.split('.', 1)[1]}.SZ"
    if lower.startswith("bj."):
        return f"{symbol.split('.', 1)[1]}.BJ"
    return symbol.upper()


def attach_industry_labels(data: pd.DataFrame, industry_labels: str) -> pd.DataFrame:
    if not industry_labels:
        return data
    path = Path(industry_labels)
    if not path.exists():
        print(f"industry_labels missing: {path}; continuing without external industry labels")
        return data
    labels = pd.read_csv(path)
    if "symbol" not in labels.columns:
        raise ValueError(f"industry label file must contain symbol column: {path}")
    label_columns = [
        column
        for column in labels.columns
        if column == "symbol"
        or column.startswith("industry_")
        or column in {"board_group", "theme_group", "market_region"}
    ]
    columns = [column for column in label_columns if column in labels.columns]
    if len(columns) <= 1:
        raise ValueError(f"industry label file has no industry columns: {path}")
    labels = labels[columns].copy()
    labels["symbol_key"] = labels["symbol"].map(normalize_symbol_for_join)
    labels = labels.drop_duplicates("symbol_key", keep="first").drop(columns=["symbol"])
    out = data.copy()
    out["symbol_key"] = out["symbol"].map(normalize_symbol_for_join)
    before_columns = set(out.columns)
    out = out.merge(labels, on="symbol_key", how="left")
    out = out.drop(columns=["symbol_key"])
    added_columns = sorted(set(out.columns) - before_columns)
    for column in ["industry_l1", "industry_l2", "industry_l3", "industry_source"]:
        if column in out.columns:
            out[column] = out[column].fillna("unknown_industry").astype(str)
    if added_columns:
        coverage = float((out.get("industry_l1", pd.Series(index=out.index, dtype=object)) != "unknown_industry").mean())
        print(f"attached industry_labels={path} added={added_columns} industry_l1_coverage={coverage:.3f}")
    return out


def quantile_regime(values: pd.Series, train_mask: pd.Series, labels: tuple[str, str, str]) -> pd.Series:
    train_values = pd.to_numeric(values[train_mask], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(train_values) < 10 or train_values.nunique() < 3:
        return pd.Series(labels[1], index=values.index)
    low, high = train_values.quantile([1 / 3, 2 / 3]).to_numpy(dtype=float)
    numeric = pd.to_numeric(values, errors="coerce")
    return pd.Series(
        np.select([numeric <= low, numeric >= high], [labels[0], labels[2]], default=labels[1]),
        index=values.index,
    )


def prepare_condition_columns(data: pd.DataFrame, requested_columns: list[str]) -> tuple[pd.DataFrame, list[str]]:
    out = data.copy()
    requested = [column for column in requested_columns if column]
    if not requested:
        return out, []
    train_mask = out["split"] == "train"
    if "market_region" in requested and "market_region" not in out.columns:
        out["market_region"] = out["symbol"].map(_infer_market_region)
    if "theme_group" in requested and "theme_group" not in out.columns:
        out["theme_group"] = out["symbol"].map(_infer_theme_group)
    if "board_group" in requested and "board_group" not in out.columns:
        out["board_group"] = out["symbol"].map(infer_board_group)
    for column in ["industry_l1", "industry_l2", "industry_l3"]:
        if column in requested and column not in out.columns:
            out[column] = "unknown_industry"
    if "volatility_regime" in requested and "volatility_regime" not in out.columns:
        source = "realized_vol_20" if "realized_vol_20" in out.columns else "return_std_20"
        out["volatility_regime"] = quantile_regime(out[source], train_mask, ("low_vol", "mid_vol", "high_vol"))
    if "liquidity_regime" in requested and "liquidity_regime" not in out.columns:
        source = "log_volume" if "log_volume" in out.columns else "volume"
        out["liquidity_regime"] = quantile_regime(out[source], train_mask, ("low_liquidity", "mid_liquidity", "high_liquidity"))
    if "trend_regime" in requested and "trend_regime" not in out.columns:
        source = "return_mean_20" if "return_mean_20" in out.columns else "log_return"
        numeric = pd.to_numeric(out[source], errors="coerce")
        out["trend_regime"] = np.select(
            [numeric < 0, numeric > 0],
            ["negative_trend", "positive_trend"],
            default="flat_trend",
        )
    available = [column for column in requested if column in out.columns]
    missing = sorted(set(requested) - set(available))
    if missing:
        raise ValueError(f"requested MoE condition columns are missing and cannot be derived: {missing}")
    for column in available:
        out[column] = out[column].fillna("__missing__").astype(str)
    return out, available


def make_loader(
    dataset: MultiHorizonSequenceDataset,
    args: argparse.Namespace,
    shuffle: bool,
    device: torch.device,
) -> DataLoader:
    if args.batch_mode == "date" and shuffle:
        groups = dataset.grouped_sample_indices()
        rng = random.Random(args.seed)
        rng.shuffle(groups)
        batches: list[list[int]] = []
        for start in range(0, len(groups), args.date_batch_count):
            batch = [sample_idx for group in groups[start : start + args.date_batch_count] for sample_idx in group]
            batches.append(batch)
        return DataLoader(
            dataset,
            batch_sampler=batches,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )


def pairwise_rank_loss_path(
    pred_path: torch.Tensor,
    true_path: torch.Tensor,
    group_id: torch.Tensor,
    margin: float,
    temperature: float,
    max_assets_per_group: int,
    tail_weight: float = 1.0,
    tail_quantile: float = 0.2,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    temperature = max(float(temperature), 1e-6)
    tail_weight = max(float(tail_weight), 1.0)
    tail_quantile = min(max(float(tail_quantile), 0.0), 1.0)
    for horizon_idx in range(pred_path.shape[1]):
        pred_all = pred_path[:, horizon_idx]
        true_all = true_path[:, horizon_idx]
        for current_group in torch.unique(group_id):
            indices = torch.nonzero(group_id == current_group, as_tuple=False).flatten()
            if int(indices.numel()) < 2:
                continue
            if max_assets_per_group > 0 and int(indices.numel()) > max_assets_per_group:
                order = torch.randperm(indices.numel(), device=indices.device)[:max_assets_per_group]
                indices = indices[order]
            pred = pred_all[indices]
            true = true_all[indices]
            true_diff = true.unsqueeze(0) - true.unsqueeze(1)
            pred_diff = pred.unsqueeze(0) - pred.unsqueeze(1)
            pair_mask = true_diff > 0
            if not bool(pair_mask.any()):
                continue
            logits = (pred_diff[pair_mask] - margin) / temperature
            pair_loss = torch.nn.functional.softplus(-logits)
            if tail_weight > 1.0 and tail_quantile > 0.0:
                tail_threshold = torch.quantile(true.detach().float(), tail_quantile).to(dtype=true.dtype)
                loser_is_tail = true.le(tail_threshold).unsqueeze(0).expand_as(pair_mask)
                pair_weights = torch.where(
                    loser_is_tail[pair_mask],
                    pair_loss.new_tensor(tail_weight),
                    pair_loss.new_tensor(1.0),
                )
                losses.append((pair_loss * pair_weights).sum() / pair_weights.sum().clamp_min(1e-6))
            else:
                losses.append(pair_loss.mean())
    if not losses:
        return pred_path.new_tensor(0.0)
    return torch.stack(losses).mean()


def pinball_quantile_loss_path(
    quantile_path: torch.Tensor,
    true_raw_path: torch.Tensor,
    quantiles: torch.Tensor,
    horizon_weights: torch.Tensor | None = None,
    quantile_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    target = true_raw_path.unsqueeze(-1)
    diff = target - quantile_path
    q = quantiles.view(1, 1, -1).to(device=quantile_path.device, dtype=quantile_path.dtype)
    loss = torch.maximum(q * diff, (q - 1.0) * diff)
    weights = loss.new_ones(1, loss.shape[1], loss.shape[2])
    if horizon_weights is not None:
        weights = weights * horizon_weights.view(1, -1, 1).to(device=loss.device, dtype=loss.dtype)
    if quantile_weights is not None:
        weights = weights * quantile_weights.view(1, 1, -1).to(device=loss.device, dtype=loss.dtype)
    normalizer = weights.mean()
    if float(normalizer.detach().cpu()) <= 0:
        return loss.new_tensor(0.0)
    return (loss * weights).mean() / normalizer


def pinball_loss_np(y_true: np.ndarray, q_pred: np.ndarray, quantile: float) -> np.ndarray:
    diff = y_true - q_pred
    return np.maximum(float(quantile) * diff, (float(quantile) - 1.0) * diff)


def weighted_quantile_loss_np(y_true: np.ndarray, q_pred: np.ndarray, quantile: float) -> float:
    denom = float(np.sum(np.abs(y_true)))
    if denom <= 0 or not np.isfinite(denom):
        return float("nan")
    return float(2.0 * np.sum(pinball_loss_np(y_true, q_pred, quantile)) / denom)


def maybe_dropout_condition_ids(
    batch: dict[str, torch.Tensor],
    device: torch.device,
    dropout_prob: float,
) -> torch.Tensor | None:
    condition_ids = batch.get("condition_ids")
    if condition_ids is None:
        return None
    condition_ids = condition_ids.to(device)
    if dropout_prob <= 0:
        return condition_ids
    dropout_ids = batch.get("condition_dropout_ids")
    if dropout_ids is None:
        return condition_ids
    dropout_ids = dropout_ids.to(device)
    if dropout_ids.ndim == 1:
        dropout_targets = dropout_ids.unsqueeze(0).expand_as(condition_ids)
    elif dropout_ids.shape == condition_ids.shape:
        dropout_targets = dropout_ids
    elif dropout_ids.shape[0] == 1:
        dropout_targets = dropout_ids.expand_as(condition_ids)
    else:
        dropout_targets = dropout_ids.reshape(1, -1).expand_as(condition_ids)
    mask = torch.rand(condition_ids.shape, device=device) < float(dropout_prob)
    return torch.where(mask, dropout_targets, condition_ids)


def route_prior_counts_for_dataset(dataset: MultiHorizonSequenceDataset, class_count: int) -> np.ndarray:
    counts = np.zeros(int(class_count), dtype=np.int64)
    route_prior_ids = dataset.store._route_prior_ids
    if route_prior_ids is None:
        return counts
    for _, target_idx, _ in dataset._samples:
        prior_id = int(route_prior_ids[target_idx])
        if 0 <= prior_id < class_count:
            counts[prior_id] += 1
    return counts


def route_prior_class_weights(
    counts: np.ndarray,
    strategy: str,
    beta: float,
) -> torch.Tensor | None:
    strategy = str(strategy or "none")
    if strategy == "none":
        return None
    counts = np.asarray(counts, dtype=np.float64)
    present = counts > 0
    if not bool(present.any()):
        return None
    weights = np.zeros_like(counts, dtype=np.float64)
    if strategy == "inverse_sqrt":
        weights[present] = 1.0 / np.sqrt(counts[present])
    elif strategy == "inverse":
        weights[present] = 1.0 / counts[present]
    elif strategy == "effective":
        if not 0.0 < beta < 1.0:
            raise ValueError("--moe-route-prior-effective-beta must be within (0, 1)")
        weights[present] = (1.0 - beta) / (1.0 - np.power(beta, counts[present]))
    else:
        raise ValueError(f"unknown route-prior balance strategy: {strategy}")
    weights[present] = weights[present] / weights[present].mean()
    return torch.tensor(weights, dtype=torch.float32)


def forward_model(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    condition_ids_override: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    x = batch["x"].to(device)
    condition_ids = condition_ids_override if condition_ids_override is not None else batch.get("condition_ids")
    if condition_ids is not None and hasattr(model, "condition_embeddings"):
        return model(x, condition_ids=condition_ids.to(device))
    return model(x)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    args: argparse.Namespace,
    amp_enabled: bool,
    scaler: torch.amp.GradScaler | None,
) -> float:
    model.train()
    return_loss = nn.HuberLoss()
    direction_loss = nn.BCEWithLogitsLoss()
    volatility_loss = nn.L1Loss()
    losses: list[float] = []

    for batch in loader:
        y_return = batch["target_path"].to(device)
        y_raw_return = batch["raw_target_path"].to(device)
        y_direction = batch["target_direction_path"].to(device)
        y_vol = batch["target_volatility_path"].to(device)
        group_id = batch["group_id"].to(device)
        y_bin = batch.get("target_bin_path")
        if y_bin is not None:
            y_bin = y_bin.to(device)

        optimizer.zero_grad(set_to_none=True)
        autocast_context = (
            torch.amp.autocast(device_type="cuda", dtype=torch.float16)
            if amp_enabled
            else contextlib.nullcontext()
        )
        with autocast_context:
            condition_ids = maybe_dropout_condition_ids(batch, device, args.moe_condition_dropout)
            output = forward_model(model, batch, device, condition_ids_override=condition_ids)
            loss = return_loss(output["return_path"], y_return)
            if args.direction_weight:
                loss = loss + args.direction_weight * direction_loss(output["direction_logit_path"], y_direction)
            if args.volatility_weight:
                loss = loss + args.volatility_weight * volatility_loss(output["volatility_path"], y_vol)
            if args.rank_weight:
                loss = loss + args.rank_weight * pairwise_rank_loss_path(
                    output["return_path"],
                    y_return,
                    group_id,
                    args.rank_margin,
                    args.rank_temperature,
                    args.max_rank_assets_per_group,
                    args.rank_tail_weight,
                    args.rank_tail_quantile,
                )
            if args.moe_balance_weight and "gate_weights" in output:
                mean_gate = output["gate_weights"].mean(dim=0)
                uniform = mean_gate.new_full(mean_gate.shape, 1.0 / mean_gate.numel())
                loss = loss + args.moe_balance_weight * torch.sum((mean_gate - uniform) ** 2)
            if args.moe_gate_entropy_floor_weight and args.moe_gate_entropy_floor and "gate_weights" in output:
                gate_tensor = output.get("gate_weights_path", output["gate_weights"])
                gate_entropy = -(gate_tensor * torch.log(torch.clamp(gate_tensor, min=1e-12))).sum(dim=-1)
                normalized_entropy = gate_entropy / math.log(max(int(args.moe_experts), 2))
                entropy_gap = torch.relu(float(args.moe_gate_entropy_floor) - normalized_entropy)
                loss = loss + args.moe_gate_entropy_floor_weight * torch.mean(entropy_gap**2)
            if args.moe_route_prior_weight and "gate_logits" in output and "route_prior_id" in batch:
                route_prior = batch["route_prior_id"].to(device).long()
                valid_prior = (route_prior >= 0) & (route_prior < int(args.moe_experts))
                if bool(valid_prior.any()):
                    gate_logits = output["gate_logits"]
                    if gate_logits.shape[-1] == int(args.moe_experts) * len(args.horizons):
                        gate_logits = gate_logits.view(-1, len(args.horizons), int(args.moe_experts))
                        valid_logits = gate_logits[valid_prior].reshape(-1, int(args.moe_experts))
                        valid_targets = route_prior[valid_prior].unsqueeze(1).expand(-1, len(args.horizons)).reshape(-1)
                    else:
                        valid_logits = gate_logits[valid_prior]
                        valid_targets = route_prior[valid_prior]
                    route_prior_weight = getattr(args, "moe_route_prior_class_weight", None)
                    if route_prior_weight is not None:
                        route_prior_weight = route_prior_weight.to(device=valid_logits.device, dtype=torch.float32)
                    loss = loss + args.moe_route_prior_weight * torch.nn.functional.cross_entropy(
                        valid_logits.float(),
                        valid_targets,
                        weight=route_prior_weight,
                    )
            if args.ce_weight and y_bin is not None and "bin_logits_path" in output:
                logits = output["bin_logits_path"].reshape(-1, args.return_bins)
                loss = loss + args.ce_weight * torch.nn.functional.cross_entropy(logits, y_bin.reshape(-1))
            if args.quantile_weight and args.quantiles and "quantile_path" in output:
                quantiles = torch.tensor(args.quantiles, device=device, dtype=output["quantile_path"].dtype)
                horizon_weights = (
                    torch.tensor(args.quantile_horizon_weights, device=device, dtype=output["quantile_path"].dtype)
                    if args.quantile_horizon_weights
                    else None
                )
                quantile_weights = (
                    torch.tensor(args.quantile_level_weights, device=device, dtype=output["quantile_path"].dtype)
                    if args.quantile_level_weights
                    else None
                )
                loss = loss + args.quantile_weight * pinball_quantile_loss_path(
                    output["quantile_path"],
                    y_raw_return,
                    quantiles,
                    horizon_weights=horizon_weights,
                    quantile_weights=quantile_weights,
                )
        if scaler is not None:
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, np.ndarray]:
    model.eval()
    pred_paths: list[np.ndarray] = []
    dir_paths: list[np.ndarray] = []
    vol_paths: list[np.ndarray] = []
    quantile_paths: list[np.ndarray] = []
    train_targets: list[np.ndarray] = []
    raw_targets: list[np.ndarray] = []
    directions: list[np.ndarray] = []
    vols: list[np.ndarray] = []
    gate_weights: list[np.ndarray] = []
    gate_weights_path: list[np.ndarray] = []

    for batch in loader:
        output = forward_model(model, batch, device)
        pred_paths.append(output["return_path"].detach().cpu().numpy())
        dir_paths.append(torch.sigmoid(output["direction_logit_path"]).detach().cpu().numpy())
        vol_paths.append(output["volatility_path"].detach().cpu().numpy())
        if "quantile_path" in output:
            quantile_paths.append(output["quantile_path"].detach().cpu().numpy())
        if "gate_weights" in output:
            gate_weights.append(output["gate_weights"].detach().cpu().numpy())
        if "gate_weights_path" in output:
            gate_weights_path.append(output["gate_weights_path"].detach().cpu().numpy())
        train_targets.append(batch["target_path"].numpy())
        raw_targets.append(batch["raw_target_path"].numpy())
        directions.append(batch["target_direction_path"].numpy())
        vols.append(batch["target_volatility_path"].numpy())

    result = {
        "pred_path": np.concatenate(pred_paths),
        "pred_direction_prob_path": np.concatenate(dir_paths),
        "pred_volatility_path": np.concatenate(vol_paths),
        "train_target_path": np.concatenate(train_targets),
        "raw_target_path": np.concatenate(raw_targets),
        "target_direction_path": np.concatenate(directions),
        "target_volatility_path": np.concatenate(vols),
    }
    if quantile_paths:
        result["pred_quantile_path"] = np.sort(np.concatenate(quantile_paths), axis=-1)
    if gate_weights:
        result["gate_weights"] = np.concatenate(gate_weights)
    if gate_weights_path:
        result["gate_weights_path"] = np.concatenate(gate_weights_path)
    return result


def rankic_by_date(
    dataset: MultiHorizonSequenceDataset,
    horizons: list[int],
    raw_targets: np.ndarray,
    pred_path: np.ndarray,
) -> pd.DataFrame:
    metadata = dataset.metadata()
    rows: list[dict] = []
    for horizon_idx, horizon in enumerate(horizons):
        frame = pd.DataFrame(
            {
                "origin_date": [item.origin_date for item in metadata],
                "true_return": raw_targets[:, horizon_idx],
                "pred_score": pred_path[:, horizon_idx],
            }
        )
        for origin_date, group in frame.groupby("origin_date", sort=False):
            group = group.replace([np.inf, -np.inf], np.nan).dropna()
            if len(group) < 2 or group["true_return"].nunique() < 2 or group["pred_score"].nunique() < 2:
                continue
            score = group["true_return"].rank(method="average").corr(
                group["pred_score"].rank(method="average"),
                method="pearson",
            )
            if pd.notna(score):
                rows.append(
                    {
                        "horizon": int(horizon),
                        "origin_date": origin_date,
                        "rankic": float(score),
                        "asset_count": int(len(group)),
                    }
                )
    return pd.DataFrame(rows)


def summarize_split(
    split: str,
    model_name: str,
    dataset: MultiHorizonSequenceDataset,
    horizons: list[int],
    pred: dict[str, np.ndarray],
    quantiles: list[float],
) -> tuple[list[dict], pd.DataFrame]:
    rankic = rankic_by_date(dataset, horizons, pred["raw_target_path"], pred["pred_path"])
    rows: list[dict] = []
    for horizon_idx, horizon in enumerate(horizons):
        y_train = pred["train_target_path"][:, horizon_idx]
        y_raw = pred["raw_target_path"][:, horizon_idx]
        y_pred = pred["pred_path"][:, horizon_idx]
        valid = np.isfinite(y_train) & np.isfinite(y_raw) & np.isfinite(y_pred)
        direction_valid = valid & (y_pred != 0)
        horizon_rankic = rankic[rankic["horizon"] == horizon]["rankic"]
        row = {
            "split": split,
            "model": model_name,
            "horizon": int(horizon),
            "mae_train_target": mae(y_train[valid], y_pred[valid]) if valid.any() else float("nan"),
            "rmse_train_target": rmse(y_train[valid], y_pred[valid]) if valid.any() else float("nan"),
            "directional_accuracy_raw": float((np.sign(y_raw[direction_valid]) == np.sign(y_pred[direction_valid])).mean())
            if direction_valid.any()
            else float("nan"),
            "mean_rankic": float(horizon_rankic.mean()) if not horizon_rankic.empty else float("nan"),
            "rankic_date_count": int(len(horizon_rankic)),
            "sample_count": int(valid.sum()),
            "avg_raw_return": float(np.mean(y_raw[valid])) if valid.any() else float("nan"),
            "avg_pred_score": float(np.mean(y_pred[valid])) if valid.any() else float("nan"),
        }
        gate_weights = pred.get("gate_weights")
        if gate_weights is not None and valid.any():
            gate_valid = gate_weights[valid]
            mean_gate = gate_valid.mean(axis=0)
            entropy = -np.sum(gate_valid * np.log(np.clip(gate_valid, 1e-12, 1.0)), axis=1)
            row["mean_gate_entropy"] = float(np.mean(entropy))
            for expert_idx, weight in enumerate(mean_gate):
                row[f"mean_gate_expert_{expert_idx}"] = float(weight)
        quantile_pred = pred.get("pred_quantile_path")
        if quantiles and quantile_pred is not None and valid.any():
            q_losses = []
            y_valid = y_raw[valid]
            for quantile_idx, quantile in enumerate(quantiles):
                q_pred = quantile_pred[:, horizon_idx, quantile_idx][valid]
                q_wql = weighted_quantile_loss_np(y_valid, q_pred, float(quantile))
                q_pinball = float(np.mean(pinball_loss_np(y_valid, q_pred, float(quantile))))
                row[f"wql_q{float(quantile):.2f}"] = q_wql
                row[f"pinball_q{float(quantile):.2f}"] = q_pinball
                q_losses.append(q_wql)
            row["mean_wql"] = float(np.nanmean(q_losses)) if q_losses else float("nan")
            if 0.1 in quantiles and 0.9 in quantiles:
                q10_idx = quantiles.index(0.1)
                q90_idx = quantiles.index(0.9)
                q10 = quantile_pred[:, horizon_idx, q10_idx][valid]
                q90 = quantile_pred[:, horizon_idx, q90_idx][valid]
                row["coverage_0.1_0.9"] = float(((y_valid >= q10) & (y_valid <= q90)).mean())
                row["mean_interval_width_0.1_0.9"] = float(np.mean(q90 - q10))
        rows.append(row)
    return rows, rankic


def make_direction_rows(
    split: str,
    model_name: str,
    dataset: MultiHorizonSequenceDataset,
    horizons: list[int],
    pred: dict[str, np.ndarray],
    quantiles: list[float],
) -> list[dict]:
    rows: list[dict] = []
    metadata = dataset.metadata()
    for idx, meta in enumerate(metadata):
        for horizon_idx, horizon in enumerate(horizons):
            row = {
                "split": split,
                "symbol": meta.symbol,
                "origin_date": meta.origin_date,
                "model": model_name,
                "horizon": int(horizon),
                "true_return": float(pred["raw_target_path"][idx, horizon_idx]),
                "train_target_return": float(pred["train_target_path"][idx, horizon_idx]),
                "pred_score": float(pred["pred_path"][idx, horizon_idx]),
                "pred_direction_prob": float(pred["pred_direction_prob_path"][idx, horizon_idx]),
                "pred_volatility": float(pred["pred_volatility_path"][idx, horizon_idx]),
            }
            for column, value in zip(dataset.store.condition_columns, meta.condition_values):
                row[column] = value
            if quantiles and "pred_quantile_path" in pred:
                for quantile_idx, quantile in enumerate(quantiles):
                    row[f"pred_q{float(quantile):.2f}"] = float(
                        pred["pred_quantile_path"][idx, horizon_idx, quantile_idx]
                    )
            gate_weights_path = pred.get("gate_weights_path")
            gate_weights = pred.get("gate_weights")
            if gate_weights_path is not None:
                for expert_idx, weight in enumerate(gate_weights_path[idx, horizon_idx]):
                    row[f"gate_expert_{expert_idx}"] = float(weight)
            elif gate_weights is not None:
                for expert_idx, weight in enumerate(gate_weights[idx]):
                    row[f"gate_expert_{expert_idx}"] = float(weight)
            rows.append(row)
    return rows


def write_report(
    path: Path,
    summary: pd.DataFrame,
    args: argparse.Namespace,
    parameter_count: int,
    best_epoch: int,
    best_val_macro_rankic: float,
) -> None:
    test_columns = ["horizon", "mean_rankic", "directional_accuracy_raw", "mae_train_target"]
    if "mean_wql" in summary.columns:
        test_columns.extend(["mean_wql", "coverage_0.1_0.9"])
    if "mean_gate_entropy" in summary.columns:
        test_columns.append("mean_gate_entropy")
    test_columns.append("sample_count")
    test_table = summary[summary["split"] == "test"][test_columns]
    table_lines = ["| " + " | ".join(test_columns) + " |", "|" + "|".join(["---:"] * len(test_columns)) + "|"]
    for row in test_table.to_dict("records"):
        values: list[str] = []
        for col in test_columns:
            value = row[col]
            if col in {"horizon", "sample_count"}:
                values.append(str(int(value)))
            elif pd.isna(value):
                values.append("nan")
            else:
                values.append(f"{float(value):.6f}")
        table_lines.append("| " + " | ".join(values) + " |")
    table = "\n".join(table_lines)
    if getattr(args, "model_family", "patch_transformer") == "dlinear":
        title = "# P60 DLinear Same-protocol Baseline"
        description = (
            "P60 DLinear is a paper-style linear decomposition baseline: moving-average trend/seasonal split, "
            "linear time projection, and the same multi-horizon RankIC protocol as P51."
        )
        family_lines = [
            f"- DLinear decomposition_kernel={args.decomposition_kernel}",
            f"- head_hidden={args.head_hidden}",
        ]
    elif getattr(args, "model_family", "patch_transformer") == "patchtst":
        title = "# P60 PatchTST Same-protocol Baseline"
        description = (
            "P60 PatchTST is a channel-independent patch Transformer baseline: each K-line feature channel is "
            "patched over time, encoded by a shared Transformer, and scored under the same multi-horizon RankIC protocol."
        )
        family_lines = [
            f"- patch: length={args.patch_length}, stride={args.patch_stride}",
            f"- PatchTST encoder: d_model={args.d_model}, layers={args.num_layers}, heads={args.num_heads}",
        ]
    elif getattr(args, "model_family", "patch_transformer") == "patchtst_moe":
        run_id = f"{getattr(args, 'model_name', '')} {getattr(args, 'output_prefix', '')}".lower()
        if "p84" in run_id:
            title = "# P84 Industry-Aware PatchTST Soft-MoE"
            description = (
                "P84 is the industry-aware Transformer-MoE candidate: a P60-initialized shared PatchTST "
                "encoder is followed by condition embeddings, a soft gate and multiple return experts."
            )
        elif "p83" in run_id:
            title = "# P83 P60-Initialized PatchTST Soft-MoE"
            description = (
                "P83 initializes the shared PatchTST encoder from the final P60 checkpoint and trains new "
                "soft-MoE expert heads as a no-industry-control branch for P84."
            )
        elif "p88" in run_id:
            title = "# P88 Balanced Industry-Prior PatchTST Soft-MoE"
            description = (
                "P88 is the class-balanced route-prior audit for P87: the same P60-initialized PatchTST MoE "
                "uses industry expert priors, but route-prior CE can be weighted to reduce expert-class imbalance."
            )
        elif "p87" in run_id:
            title = "# P87 Industry-Prior PatchTST Soft-MoE"
            description = (
                "P87 adds weak route-prior supervision to a P60-initialized PatchTST MoE: industry supergroups "
                "nudge the soft gate toward interpretable expert priors without hard-locking each asset."
            )
        elif "p86" in run_id:
            title = "# P86 Coarse Industry PatchTST Soft-MoE"
            description = (
                "P86 is the selected full-scale MoE audit branch: a P60-initialized shared PatchTST encoder "
                "with coarse industry_l1 condition embeddings and six soft experts."
            )
        elif "p85" in run_id:
            title = "# P85 Tuned Industry PatchTST Soft-MoE"
            description = (
                "P85 is the condition and gate tuning branch for Transformer-MoE, used to compare coarse "
                "industry routing, full metadata routing, condition dropout and horizon-specific gates."
            )
        else:
            title = "# P81 PatchTST Soft-MoE"
            description = (
                "P81 migrates the earlier scale-effect and MoE findings back to the Transformer path: a shared "
                "PatchTST encoder is followed by multiple return experts and a soft gate learned from K-line representations."
            )
        family_lines = [
            f"- patch: length={args.patch_length}, stride={args.patch_stride}",
            f"- PatchTST encoder: d_model={args.d_model}, layers={args.num_layers}, heads={args.num_heads}",
            f"- MoE experts={args.moe_experts}, gate_temperature={args.moe_gate_temperature:g}",
            f"- moe_balance_weight={args.moe_balance_weight:g}",
        ]
    elif getattr(args, "model_family", "patch_transformer") == "multi_patchtst_moe":
        title = "# P82 Multi-scale Conditioned PatchTST Soft-MoE"
        description = (
            "P82 adds more Transformer-side structure: multi-scale patches, optional attention pooling, "
            "and static/regime-conditioned soft MoE gates."
        )
        family_lines = [
            f"- multi_patch_lengths={args.multi_patch_lengths or [args.patch_length]}",
            f"- multi_patch_strides={args.multi_patch_strides or [args.patch_stride]}",
            f"- PatchTST encoder: d_model={args.d_model}, layers={args.num_layers}, heads={args.num_heads}",
            f"- patch_pooling={args.patch_pooling}",
            f"- MoE experts={args.moe_experts}, gate_temperature={args.moe_gate_temperature:g}",
            f"- moe_condition_columns={args.moe_condition_columns or 'none'}",
            f"- moe_balance_weight={args.moe_balance_weight:g}",
        ]
    else:
        title = "# P51 Financial Patch Transformer"
        description = (
            "P51 is the TSFM mainline: patch-based Transformer backbone, multi-horizon return path output, "
            "Chronos-style return-bin auxiliary cross entropy, and Kronos-style OHLCV/K-line inputs."
        )
        family_lines = [
            f"- patch: length={args.patch_length}, stride={args.patch_stride}",
            f"- Transformer: d_model={args.d_model}, layers={args.num_layers}, heads={args.num_heads}",
        ]
    route_prior_class_weight = getattr(args, "moe_route_prior_class_weight", None)
    if route_prior_class_weight is not None:
        route_prior_class_weight_values: list[float] | str = [
            round(float(value), 6) for value in route_prior_class_weight.detach().cpu().tolist()
        ]
    else:
        route_prior_class_weight_values = "none"
    lines = [
        title,
        "",
        description,
        "",
        f"- horizons: {args.horizons}",
        f"- context_length: {args.context_length}",
        *family_lines,
        f"- parameters: {parameter_count}",
        f"- best_epoch: {best_epoch}",
        f"- best_val_macro_rankic: {best_val_macro_rankic:.6f}",
        f"- target_transform: {args.target_transform}",
        f"- init_checkpoint: {args.init_checkpoint or 'none'}",
        f"- rank_tail_weight: {args.rank_tail_weight:g}",
        f"- rank_tail_quantile: {args.rank_tail_quantile:g}",
        f"- quantiles: {args.quantiles or 'none'}",
        f"- quantile_weight: {args.quantile_weight:g}",
        f"- quantile_horizon_weights: {args.quantile_horizon_weights or 'none'}",
        f"- quantile_level_weights: {args.quantile_level_weights or 'none'}",
        f"- moe_experts: {getattr(args, 'moe_experts', 'n/a')}",
        f"- moe_gate_temperature: {getattr(args, 'moe_gate_temperature', 'n/a')}",
        f"- moe_balance_weight: {getattr(args, 'moe_balance_weight', 'n/a')}",
        f"- moe_gate_entropy_floor: {getattr(args, 'moe_gate_entropy_floor', 0):g}",
        f"- moe_gate_entropy_floor_weight: {getattr(args, 'moe_gate_entropy_floor_weight', 0):g}",
        f"- moe_condition_dropout: {getattr(args, 'moe_condition_dropout', 'n/a')}",
        f"- moe_condition_adapter_hidden: {getattr(args, 'moe_condition_adapter_hidden', 0)}",
        f"- moe_condition_adapter_scale: {getattr(args, 'moe_condition_adapter_scale', 0):g}",
        f"- moe_horizon_specific_gate: {getattr(args, 'moe_horizon_specific_gate', False)}",
        f"- moe_route_prior_column: {getattr(args, 'moe_route_prior_column', '') or 'none'}",
        f"- moe_route_prior_weight: {getattr(args, 'moe_route_prior_weight', 0):g}",
        f"- moe_route_prior_balance: {getattr(args, 'moe_route_prior_balance', 'none')}",
        f"- moe_route_prior_counts: {getattr(args, 'moe_route_prior_counts', []) or 'none'}",
        f"- moe_route_prior_class_weight: {route_prior_class_weight_values}",
        f"- patch_pooling: {getattr(args, 'patch_pooling', 'n/a')}",
        f"- moe_condition_columns: {getattr(args, 'moe_condition_columns', []) or 'none'}",
        "",
        "## Test Metrics",
        "",
        table,
        "",
        "Interpretation: HGB/Ridge are now baselines or deployment guardrails. This P51 branch is the paper-aligned TSFM candidate that should be compared against TimesFM/Chronos/Kronos-style baselines under the same RankIC protocol.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def output_prefix(args: argparse.Namespace) -> str:
    if args.output_prefix:
        return args.output_prefix
    horizons = "_".join(f"h{horizon}" for horizon in args.horizons)
    if args.model_family == "dlinear":
        return f"p60_dlinear_{horizons}_ctx{args.context_length}_seed{args.seed}"
    if args.model_family == "patchtst":
        return (
            f"p60_patchtst_{horizons}_ctx{args.context_length}"
            f"_p{args.patch_length}s{args.patch_stride}_dm{args.d_model}_l{args.num_layers}_seed{args.seed}"
        )
    if args.model_family == "patchtst_moe":
        return (
            f"p81_patchtst_moe_{horizons}_ctx{args.context_length}"
            f"_p{args.patch_length}s{args.patch_stride}_dm{args.d_model}_l{args.num_layers}"
            f"_e{args.moe_experts}_seed{args.seed}"
        )
    if args.model_family == "multi_patchtst_moe":
        lengths = "-".join(str(value) for value in (args.multi_patch_lengths or [args.patch_length]))
        strides = "-".join(str(value) for value in (args.multi_patch_strides or [args.patch_stride]))
        conditions = "-".join(args.moe_condition_columns) if args.moe_condition_columns else "nocond"
        return (
            f"p82_multiscale_patchtst_moe_{horizons}_ctx{args.context_length}"
            f"_p{lengths}_s{strides}_dm{args.d_model}_l{args.num_layers}"
            f"_e{args.moe_experts}_{conditions}_seed{args.seed}"
        )
    return (
        f"p51_financial_patch_transformer_{horizons}_ctx{args.context_length}"
        f"_p{args.patch_length}s{args.patch_stride}_dm{args.d_model}_l{args.num_layers}_seed{args.seed}"
    )


def main() -> None:
    args = parse_args()
    args.horizons = [int(horizon) for horizon in args.horizons]
    args.quantiles = sorted(float(quantile) for quantile in args.quantiles)
    args.quantile_horizon_weights = [float(weight) for weight in args.quantile_horizon_weights]
    args.quantile_level_weights = [float(weight) for weight in args.quantile_level_weights]
    args.multi_patch_lengths = [int(value) for value in args.multi_patch_lengths]
    args.multi_patch_strides = [int(value) for value in args.multi_patch_strides]
    args.moe_condition_columns = [str(column) for column in args.moe_condition_columns]
    if args.rank_tail_weight < 1.0:
        raise ValueError("--rank-tail-weight must be >= 1.0")
    if not 0.0 <= args.rank_tail_quantile <= 1.0:
        raise ValueError("--rank-tail-quantile must be within [0, 1]")
    if args.quantile_weight and not args.quantiles:
        raise ValueError("--quantile-weight requires --quantiles")
    if args.quantile_horizon_weights and len(args.quantile_horizon_weights) != len(args.horizons):
        raise ValueError("--quantile-horizon-weights must match --horizons")
    if args.quantile_level_weights and len(args.quantile_level_weights) != len(args.quantiles):
        raise ValueError("--quantile-level-weights must match --quantiles")
    if any(weight < 0 for weight in args.quantile_horizon_weights + args.quantile_level_weights):
        raise ValueError("quantile weights must be non-negative")
    if args.quantile_horizon_weights and not any(weight > 0 for weight in args.quantile_horizon_weights):
        raise ValueError("--quantile-horizon-weights must include at least one positive weight")
    if args.quantile_level_weights and not any(weight > 0 for weight in args.quantile_level_weights):
        raise ValueError("--quantile-level-weights must include at least one positive weight")
    if args.multi_patch_lengths and args.multi_patch_strides and len(args.multi_patch_lengths) != len(args.multi_patch_strides):
        raise ValueError("--multi-patch-lengths and --multi-patch-strides must have the same length")
    if args.multi_patch_lengths and not args.multi_patch_strides:
        args.multi_patch_strides = list(args.multi_patch_lengths)
    if args.multi_patch_strides and not args.multi_patch_lengths:
        args.multi_patch_lengths = list(args.multi_patch_strides)
    if args.moe_experts <= 1 and args.model_family in {"patchtst_moe", "multi_patchtst_moe"}:
        raise ValueError("--moe-experts must be greater than 1 for MoE models")
    if args.moe_condition_embedding_dim <= 0:
        raise ValueError("--moe-condition-embedding-dim must be positive")
    if args.moe_condition_adapter_hidden < 0:
        raise ValueError("--moe-condition-adapter-hidden must be non-negative")
    if args.moe_condition_adapter_scale < 0:
        raise ValueError("--moe-condition-adapter-scale must be non-negative")
    if not 0.0 <= args.moe_condition_dropout < 1.0:
        raise ValueError("--moe-condition-dropout must be within [0, 1)")
    if not 0.0 <= args.moe_gate_entropy_floor <= 1.0:
        raise ValueError("--moe-gate-entropy-floor must be within [0, 1]")
    if args.moe_gate_entropy_floor_weight < 0:
        raise ValueError("--moe-gate-entropy-floor-weight must be non-negative")
    if args.moe_route_prior_weight < 0:
        raise ValueError("--moe-route-prior-weight must be non-negative")
    if not 0.0 < args.moe_route_prior_effective_beta < 1.0:
        raise ValueError("--moe-route-prior-effective-beta must be within (0, 1)")
    args.moe_route_prior_column = str(args.moe_route_prior_column or "")
    set_seed(args.seed)
    device = resolve_device(args.device)
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if amp_enabled else None
    print(format_torch_backend_summary(device))
    if args.backend_check_only:
        return

    data = build_or_load_features(args)
    data = attach_industry_labels(data, args.industry_labels)
    feature_cols = [col for col in finlite_feature_columns() if col in data.columns]
    required_cols = feature_cols + [
        item
        for horizon in args.horizons
        for item in (
            f"target_return_{horizon}",
            f"target_direction_{horizon}",
            f"target_realized_vol_{horizon}",
        )
    ]
    data = data.dropna(subset=required_cols).reset_index(drop=True)
    data = add_training_targets(data, args.horizons, args.target_transform)
    data, bin_edges = add_return_bins(data, args.horizons, args.return_bins)
    data, condition_columns = prepare_condition_columns(data, args.moe_condition_columns)
    if args.moe_route_prior_weight and not args.moe_route_prior_column:
        raise ValueError("--moe-route-prior-weight requires --moe-route-prior-column")
    if args.moe_route_prior_column and args.moe_route_prior_column not in data.columns:
        raise ValueError(f"--moe-route-prior-column missing from data: {args.moe_route_prior_column}")
    data = normalize_features(data, feature_cols, args.clip_features)

    sequence_store = MultiHorizonSequenceStore(
        data,
        feature_cols,
        args.horizons,
        context_length=args.context_length,
        return_bins=args.return_bins,
        condition_columns=condition_columns,
        condition_dropout_token="__condition_dropped__" if args.moe_condition_dropout > 0 else None,
        route_prior_column=args.moe_route_prior_column if args.moe_route_prior_weight > 0 else None,
    )
    train_dataset = MultiHorizonSequenceDataset(sequence_store, split="train")
    val_dataset = MultiHorizonSequenceDataset(sequence_store, split="val")
    test_dataset = MultiHorizonSequenceDataset(sequence_store, split="test")
    route_prior_counts = route_prior_counts_for_dataset(train_dataset, args.moe_experts)
    args.moe_route_prior_counts = route_prior_counts.tolist()
    args.moe_route_prior_class_weight = route_prior_class_weights(
        route_prior_counts,
        args.moe_route_prior_balance,
        args.moe_route_prior_effective_beta,
    )
    if args.moe_route_prior_weight and args.moe_route_prior_balance != "none":
        class_weight_values = (
            args.moe_route_prior_class_weight.detach().cpu().numpy().round(6).tolist()
            if args.moe_route_prior_class_weight is not None
            else []
        )
        print(
            "route_prior_balance="
            f"{args.moe_route_prior_balance} counts={args.moe_route_prior_counts} "
            f"class_weights={class_weight_values}"
        )

    train_loader = make_loader(train_dataset, args, shuffle=True, device=device)
    eval_args = copy.copy(args)
    eval_args.batch_mode = "random"
    val_loader = make_loader(val_dataset, eval_args, shuffle=False, device=device)
    test_loader = make_loader(test_dataset, eval_args, shuffle=False, device=device)

    if args.model_family == "dlinear":
        model = FinancialDLinear(
            input_dim=len(feature_cols),
            context_length=args.context_length,
            horizon_count=len(args.horizons),
            decomposition_kernel=args.decomposition_kernel,
            dropout=args.dropout,
            head_hidden=args.head_hidden,
        ).to(device)
    elif args.model_family == "patchtst":
        model = FinancialPatchTST(
            input_dim=len(feature_cols),
            context_length=args.context_length,
            horizon_count=len(args.horizons),
            patch_length=args.patch_length,
            patch_stride=args.patch_stride,
            d_model=args.d_model,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            dropout=args.dropout,
            head_hidden=args.head_hidden,
            return_bins=args.return_bins,
            quantile_count=len(args.quantiles),
        ).to(device)
    elif args.model_family == "patchtst_moe":
        model = FinancialPatchTSTMoE(
            input_dim=len(feature_cols),
            context_length=args.context_length,
            horizon_count=len(args.horizons),
            patch_length=args.patch_length,
            patch_stride=args.patch_stride,
            d_model=args.d_model,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            dropout=args.dropout,
            head_hidden=args.head_hidden,
            expert_count=args.moe_experts,
            gate_temperature=args.moe_gate_temperature,
            pooling=args.patch_pooling,
            condition_cardinalities=[
                len(sequence_store.condition_maps[column]) for column in condition_columns
            ],
            condition_embedding_dim=args.moe_condition_embedding_dim,
            condition_adapter_hidden=args.moe_condition_adapter_hidden,
            condition_adapter_scale=args.moe_condition_adapter_scale,
            return_bins=args.return_bins,
            quantile_count=len(args.quantiles),
            horizon_specific_gate=args.moe_horizon_specific_gate,
        ).to(device)
    elif args.model_family == "multi_patchtst_moe":
        model = FinancialMultiScalePatchTSTMoE(
            input_dim=len(feature_cols),
            context_length=args.context_length,
            horizon_count=len(args.horizons),
            patch_lengths=args.multi_patch_lengths or [args.patch_length],
            patch_strides=args.multi_patch_strides or [args.patch_stride],
            d_model=args.d_model,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            dropout=args.dropout,
            head_hidden=args.head_hidden,
            expert_count=args.moe_experts,
            gate_temperature=args.moe_gate_temperature,
            pooling=args.patch_pooling,
            condition_cardinalities=[
                len(sequence_store.condition_maps[column]) for column in condition_columns
            ],
            condition_embedding_dim=args.moe_condition_embedding_dim,
            condition_adapter_hidden=args.moe_condition_adapter_hidden,
            condition_adapter_scale=args.moe_condition_adapter_scale,
            return_bins=args.return_bins,
            quantile_count=len(args.quantiles),
            horizon_specific_gate=args.moe_horizon_specific_gate,
        ).to(device)
    else:
        model = FinancialPatchTransformer(
            input_dim=len(feature_cols),
            context_length=args.context_length,
            horizon_count=len(args.horizons),
            patch_length=args.patch_length,
            patch_stride=args.patch_stride,
            d_model=args.d_model,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            dropout=args.dropout,
            head_hidden=args.head_hidden,
            return_bins=args.return_bins,
            quantile_count=len(args.quantiles),
        ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    parameter_count = sum(param.numel() for param in model.parameters())
    if args.init_checkpoint:
        checkpoint_path = Path(args.init_checkpoint)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        state = checkpoint["model_state"] if isinstance(checkpoint, dict) and "model_state" in checkpoint else checkpoint
        load_result = model.load_state_dict(state, strict=not args.init_non_strict)
        print(
            f"loaded init_checkpoint={checkpoint_path} strict={not args.init_non_strict} "
            f"missing_keys={list(load_result.missing_keys)} unexpected_keys={list(load_result.unexpected_keys)}"
        )
    print(
        f"device={device} cuda_available={torch.cuda.is_available()} cuda_name={cuda_name(device)!r} "
        f"amp={amp_enabled} train_samples={len(train_dataset)} val_samples={len(val_dataset)} "
        f"test_samples={len(test_dataset)} input_dim={len(feature_cols)} parameters={parameter_count}"
    )

    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_val_macro_rankic = float("-inf")
    patience_left = args.patience
    train_log: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        print(f"epoch_start={epoch:03d} time={datetime.now().isoformat(timespec='seconds')}", flush=True)
        train_loss = train_one_epoch(model, train_loader, optimizer, device, args, amp_enabled, scaler)
        val_pred = predict(model, val_loader, device)
        val_rows, _ = summarize_split("val", args.model_name, val_dataset, args.horizons, val_pred, args.quantiles)
        val_summary = pd.DataFrame(val_rows)
        val_macro_rankic = float(val_summary["mean_rankic"].mean())
        epoch_seconds = time.perf_counter() - epoch_started
        train_log.append(
            {
                "epoch": int(epoch),
                "train_loss": float(train_loss),
                "val_macro_rankic": val_macro_rankic,
                "epoch_seconds": float(epoch_seconds),
                **{f"val_h{int(row['horizon'])}_rankic": float(row["mean_rankic"]) for row in val_rows},
            }
        )
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.6f} "
            f"val_macro_rankic={val_macro_rankic:.6f} epoch_seconds={epoch_seconds:.1f} "
            f"time={datetime.now().isoformat(timespec='seconds')}",
            flush=True,
        )
        if np.isfinite(val_macro_rankic) and val_macro_rankic > best_val_macro_rankic:
            best_val_macro_rankic = val_macro_rankic
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    model.load_state_dict(best_state)
    split_outputs = {
        "val": (val_dataset, predict(model, val_loader, device)),
        "test": (test_dataset, predict(model, test_loader, device)),
    }
    summary_rows: list[dict] = []
    rankic_rows: list[pd.DataFrame] = []
    direction_rows: list[dict] = []
    for split, (dataset, pred) in split_outputs.items():
        rows, rankic = summarize_split(split, args.model_name, dataset, args.horizons, pred, args.quantiles)
        summary_rows.extend(rows)
        rankic_rows.append(rankic.assign(split=split))
        direction_rows.extend(make_direction_rows(split, args.model_name, dataset, args.horizons, pred, args.quantiles))

    prefix = output_prefix(args)
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    models_dir = PROJECT_ROOT / "results" / "models"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summary_rows)
    rankic_by_date_frame = pd.concat(rankic_rows, ignore_index=True) if rankic_rows else pd.DataFrame()
    rankic_summary = (
        rankic_by_date_frame.groupby(["split", "horizon"], as_index=False)
        .agg(mean_rankic=("rankic", "mean"), std_rankic=("rankic", "std"), date_count=("rankic", "count"))
        if not rankic_by_date_frame.empty
        else pd.DataFrame()
    )

    summary_path = metrics_dir / f"{prefix}_summary.csv"
    rankic_path = metrics_dir / f"{prefix}_rankic_by_date.csv"
    rankic_summary_path = metrics_dir / f"{prefix}_rankic_summary.csv"
    directions_path = metrics_dir / f"{prefix}_directions.csv"
    train_log_path = metrics_dir / f"{prefix}_train_log.csv"
    report_path = metrics_dir / f"{prefix}_report.md"
    model_path = models_dir / f"{prefix}.pt"

    summary.to_csv(summary_path, index=False)
    rankic_by_date_frame.to_csv(rankic_path, index=False)
    rankic_summary.to_csv(rankic_summary_path, index=False)
    pd.DataFrame(direction_rows).to_csv(directions_path, index=False)
    pd.DataFrame(train_log).to_csv(train_log_path, index=False)
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_name": args.model_name,
            "feature_columns": feature_cols,
            "horizons": args.horizons,
            "bin_edges": bin_edges,
            "condition_columns": condition_columns,
            "condition_maps": sequence_store.condition_maps,
            "args": vars(args),
            "parameter_count": parameter_count,
            "best_epoch": best_epoch,
            "best_val_macro_rankic": best_val_macro_rankic,
        },
        model_path,
    )
    write_report(report_path, summary, args, parameter_count, best_epoch, best_val_macro_rankic)

    print(f"wrote {summary_path}")
    print(f"wrote {rankic_summary_path}")
    print(f"wrote {model_path}")


if __name__ == "__main__":
    main()
