from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class SequenceMetadata:
    symbol: str
    origin_date: str
    split: str
    group_id: int


class FinLiteSequenceDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        feature_columns: list[str],
        target_return_column: str,
        target_direction_column: str,
        target_volatility_column: str,
        split: str,
        context_length: int,
    ) -> None:
        if context_length <= 0:
            raise ValueError("context_length must be positive")
        required = {
            "symbol",
            "date",
            "split",
            *feature_columns,
            target_return_column,
            target_direction_column,
            target_volatility_column,
        }
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"sequence frame is missing columns: {sorted(missing)}")

        self.feature_columns = feature_columns
        self.target_return_column = target_return_column
        self.target_direction_column = target_direction_column
        self.target_volatility_column = target_volatility_column
        self.context_length = context_length

        data = frame.copy()
        data["date"] = pd.to_datetime(data["date"])
        data = data.sort_values(["symbol", "date"]).reset_index(drop=True)
        self._data = data
        self._features = data[feature_columns].to_numpy(dtype=np.float32)
        self._target_return = data[target_return_column].to_numpy(dtype=np.float32)
        self._target_direction = data[target_direction_column].to_numpy(dtype=np.float32)
        self._target_volatility = data[target_volatility_column].to_numpy(dtype=np.float32)
        self._samples: list[tuple[np.ndarray, int, SequenceMetadata]] = []
        date_to_group_id: dict[str, int] = {}

        for _, symbol_frame in data.groupby("symbol", sort=False):
            indices = symbol_frame.index.to_numpy()
            for position in range(context_length - 1, len(indices)):
                target_idx = int(indices[position])
                if data.at[target_idx, "split"] != split:
                    continue
                context_indices = indices[position - context_length + 1 : position + 1].astype(int)
                if not self._is_valid_sample(context_indices, target_idx):
                    continue
                origin_date = str(pd.Timestamp(data.at[target_idx, "date"]).date())
                if origin_date not in date_to_group_id:
                    date_to_group_id[origin_date] = len(date_to_group_id)
                metadata = SequenceMetadata(
                    symbol=str(data.at[target_idx, "symbol"]),
                    origin_date=origin_date,
                    split=str(data.at[target_idx, "split"]),
                    group_id=date_to_group_id[origin_date],
                )
                self._samples.append((context_indices, target_idx, metadata))

        if not self._samples:
            raise ValueError(f"no valid sequence samples for split={split!r}")

    def _is_valid_sample(self, context_indices: np.ndarray, target_idx: int) -> bool:
        context = self._features[context_indices]
        targets = np.array(
            [
                self._target_return[target_idx],
                self._target_direction[target_idx],
                self._target_volatility[target_idx],
            ],
            dtype=np.float32,
        )
        return bool(np.isfinite(context).all() and np.isfinite(targets).all())

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        context_indices, target_idx, metadata = self._samples[idx]
        return {
            "x": torch.from_numpy(self._features[context_indices]),
            "target_return": torch.tensor(self._target_return[target_idx], dtype=torch.float32),
            "target_direction": torch.tensor(self._target_direction[target_idx], dtype=torch.float32),
            "target_volatility": torch.tensor(self._target_volatility[target_idx], dtype=torch.float32),
            "group_id": torch.tensor(metadata.group_id, dtype=torch.long),
        }

    def metadata(self) -> list[SequenceMetadata]:
        return [metadata for _, _, metadata in self._samples]

    def target_returns(self) -> np.ndarray:
        return np.array([self._target_return[target_idx] for _, target_idx, _ in self._samples], dtype=np.float32)

    def grouped_sample_indices(self) -> list[list[int]]:
        groups: dict[int, list[int]] = {}
        for sample_idx, (_, _, metadata) in enumerate(self._samples):
            groups.setdefault(metadata.group_id, []).append(sample_idx)
        return [groups[group_id] for group_id in sorted(groups)]
