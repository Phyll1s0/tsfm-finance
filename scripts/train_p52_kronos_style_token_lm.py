from __future__ import annotations

import argparse
import contextlib
import copy
import math
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from tsfm_finance.utils.torch_backend import format_torch_backend_summary


FEATURE_COLUMNS = ["open", "high", "low", "close", "volume", "amount"]
TIME_COLUMNS = ["minute", "hour", "weekday", "day", "month"]


@dataclass(frozen=True)
class TokenSample:
    symbol: str
    start_idx: int
    origin_date: str
    split: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P52 Kronos-style token language model for financial K-line sequences."
    )
    parser.add_argument("--ohlcv-data", default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_personal_watchlist_daily_ohlcv.csv"))
    parser.add_argument("--sample-size", default="all")
    parser.add_argument("--min-history-days", type=int, default=180)
    parser.add_argument("--start-date", default="2016-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--context-length", type=int, default=60)
    parser.add_argument("--prediction-length", type=int, default=30)
    parser.add_argument("--clip", type=float, default=5.0)
    parser.add_argument("--s1-vocab-size", type=int, default=64)
    parser.add_argument("--s2-bins", type=int, default=8)
    parser.add_argument("--d-model", type=int, default=96)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=2.0)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--max-test-samples", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--backend-check-only", action="store_true")
    parser.add_argument("--output-prefix", default="p52_kronos_style_token_lm")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_sample_size(value: str, eligible_count: int) -> int:
    value = str(value).strip().lower()
    if value in {"all", "full"}:
        return eligible_count
    size = int(value)
    if size <= 0:
        raise ValueError(f"sample-size must be positive: {value}")
    return min(size, eligible_count)


def load_ohlcv(path: Path, args: argparse.Namespace) -> pd.DataFrame:
    required = ["symbol", "date", "open", "high", "low", "close", "volume"]
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, chunksize=500_000):
        missing = set(required) - set(chunk.columns)
        if missing:
            raise ValueError(f"OHLCV file is missing columns: {sorted(missing)}")
        chunk = chunk.copy()
        chunk["symbol"] = chunk["symbol"].astype(str)
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
        chunk = chunk[chunk["date"] >= pd.Timestamp(args.start_date)]
        if not chunk.empty:
            parts.append(chunk[required])
    if not parts:
        raise ValueError("no OHLCV rows after start-date filter")
    data = pd.concat(parts, ignore_index=True)
    for column in ["open", "high", "low", "close", "volume"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=["symbol", "date", "open", "high", "low", "close", "volume"])
    counts = data.groupby("symbol")["date"].count()
    eligible = counts[counts >= args.min_history_days].index.sort_values().to_numpy()
    if len(eligible) == 0:
        raise ValueError("no symbols satisfy min-history-days")
    rng = np.random.default_rng(args.seed)
    rng.shuffle(eligible)
    selected = set(eligible[: parse_sample_size(args.sample_size, len(eligible))])
    data = data[data["symbol"].isin(selected)].copy()
    data["amount"] = data["volume"] * data[["open", "high", "low", "close"]].mean(axis=1)
    return data.sort_values(["symbol", "date"]).reset_index(drop=True)


class KronosLiteDataset(Dataset):
    def __init__(self, data: pd.DataFrame, split: str, args: argparse.Namespace) -> None:
        self.split = split
        self.context_length = int(args.context_length)
        self.prediction_length = int(args.prediction_length)
        self.window_length = self.context_length + self.prediction_length + 1
        self.clip = float(args.clip)
        self.s1_vocab_size = int(args.s1_vocab_size)
        self.s2_bins = int(args.s2_bins)
        self.train_end = pd.Timestamp(args.train_end)
        self.val_end = pd.Timestamp(args.val_end)

        self.frames: dict[str, pd.DataFrame] = {}
        self.samples: list[TokenSample] = []
        for symbol, symbol_frame in data.groupby("symbol", sort=False):
            frame = symbol_frame.sort_values("date").reset_index(drop=True).copy()
            if len(frame) < self.window_length:
                continue
            frame["minute"] = frame["date"].dt.minute
            frame["hour"] = frame["date"].dt.hour
            frame["weekday"] = frame["date"].dt.weekday
            frame["day"] = frame["date"].dt.day
            frame["month"] = frame["date"].dt.month
            self.frames[str(symbol)] = frame
            for start_idx in range(0, len(frame) - self.window_length + 1):
                origin_idx = start_idx + self.context_length - 1
                origin_date = pd.Timestamp(frame.at[origin_idx, "date"])
                sample_split = self._date_split(origin_date)
                if sample_split == split:
                    self.samples.append(TokenSample(str(symbol), start_idx, str(origin_date.date()), sample_split))

        cap = {
            "train": int(args.max_train_samples),
            "val": int(args.max_val_samples),
            "test": int(args.max_test_samples),
        }.get(split, 0)
        if cap > 0 and len(self.samples) > cap:
            rng = random.Random(args.seed + {"train": 1, "val": 2, "test": 3}[split])
            rng.shuffle(self.samples)
            self.samples = self.samples[:cap]
        if not self.samples:
            raise ValueError(f"no samples for split={split}")

    def _date_split(self, date: pd.Timestamp) -> str:
        if date <= self.train_end:
            return "train"
        if date <= self.val_end:
            return "val"
        return "test"

    def __len__(self) -> int:
        return len(self.samples)

    def _tokenize(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        close_z = x[:, 3]
        s1 = np.floor((close_z + self.clip) / (2 * self.clip) * self.s1_vocab_size).astype(np.int64)
        s1 = np.clip(s1, 0, self.s1_vocab_size - 1)

        body = x[:, 3] - x[:, 0]
        candle_range = x[:, 1] - x[:, 2]
        volume = x[:, 4]
        packed_features = [body, candle_range, volume]
        packed_bins = []
        for values in packed_features:
            bins = np.floor((values + self.clip) / (2 * self.clip) * self.s2_bins).astype(np.int64)
            packed_bins.append(np.clip(bins, 0, self.s2_bins - 1))
        s2 = packed_bins[0] * (self.s2_bins**2) + packed_bins[1] * self.s2_bins + packed_bins[2]
        return s1.astype(np.int64), s2.astype(np.int64)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        sample = self.samples[idx]
        frame = self.frames[sample.symbol]
        window = frame.iloc[sample.start_idx : sample.start_idx + self.window_length]
        raw = window[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        past = raw[: self.context_length]
        mean = np.nanmean(past, axis=0)
        std = np.nanstd(past, axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        x = np.clip((raw - mean) / (std + 1e-5), -self.clip, self.clip).astype(np.float32)
        s1, s2 = self._tokenize(x)
        stamp = window[TIME_COLUMNS].to_numpy(dtype=np.float32)

        context_idx = self.context_length - 1
        next_idx = self.context_length
        true_h1_return = float(np.log(raw[next_idx, 3]) - np.log(raw[context_idx, 3]))
        current_close_z = float(x[context_idx, 3])
        return {
            "s1": torch.from_numpy(s1),
            "s2": torch.from_numpy(s2),
            "stamp": torch.from_numpy(stamp),
            "current_close_z": torch.tensor(current_close_z, dtype=torch.float32),
            "true_h1_return": torch.tensor(true_h1_return, dtype=torch.float32),
            "origin_date": sample.origin_date,
            "symbol": sample.symbol,
        }


class TemporalEmbedding(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.minute = nn.Embedding(60, d_model)
        self.hour = nn.Embedding(24, d_model)
        self.weekday = nn.Embedding(7, d_model)
        self.day = nn.Embedding(32, d_model)
        self.month = nn.Embedding(13, d_model)

    def forward(self, stamp: torch.Tensor) -> torch.Tensor:
        stamp = stamp.long()
        return (
            self.minute(stamp[:, :, 0].clamp(0, 59))
            + self.hour(stamp[:, :, 1].clamp(0, 23))
            + self.weekday(stamp[:, :, 2].clamp(0, 6))
            + self.day(stamp[:, :, 3].clamp(0, 31))
            + self.month(stamp[:, :, 4].clamp(0, 12))
        )


class KronosStyleTokenLM(nn.Module):
    def __init__(
        self,
        s1_vocab_size: int,
        s2_vocab_size: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d-model must be divisible by num-heads")
        self.s1_vocab_size = int(s1_vocab_size)
        self.s2_vocab_size = int(s2_vocab_size)
        self.d_model = int(d_model)
        self.s1_embedding = nn.Embedding(s1_vocab_size, d_model)
        self.s2_embedding = nn.Embedding(s2_vocab_size, d_model)
        self.fusion = nn.Linear(d_model * 2, d_model)
        self.time_embedding = TemporalEmbedding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.s1_head = nn.Linear(d_model, s1_vocab_size)
        self.s2_dependency = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.s2_head = nn.Linear(d_model, s2_vocab_size)

    def forward(self, s1_ids: torch.Tensor, s2_ids: torch.Tensor, stamp: torch.Tensor, s1_targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        emb = torch.cat([self.s1_embedding(s1_ids), self.s2_embedding(s2_ids)], dim=-1)
        x = self.fusion(emb) * math.sqrt(self.d_model)
        x = x + self.time_embedding(stamp)
        seq_len = x.shape[1]
        causal_mask = torch.full((seq_len, seq_len), float("-inf"), device=x.device)
        causal_mask = torch.triu(causal_mask, diagonal=1)
        hidden = self.norm(self.transformer(x, mask=causal_mask))
        s1_logits = self.s1_head(hidden)
        if s1_targets is None:
            s1_cond = self.s1_embedding(s1_logits.argmax(dim=-1))
        else:
            s1_cond = self.s1_embedding(s1_targets)
        s2_hidden = self.s2_dependency(torch.cat([hidden, s1_cond], dim=-1))
        s2_logits = self.s2_head(s2_hidden)
        return s1_logits, s2_logits

    def compute_loss(self, s1_logits: torch.Tensor, s2_logits: torch.Tensor, s1_targets: torch.Tensor, s2_targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s1_loss = F.cross_entropy(s1_logits.reshape(-1, self.s1_vocab_size), s1_targets.reshape(-1))
        s2_loss = F.cross_entropy(s2_logits.reshape(-1, self.s2_vocab_size), s2_targets.reshape(-1))
        return (s1_loss + s2_loss) / 2, s1_loss, s2_loss


def make_loader(dataset: Dataset, args: argparse.Namespace, shuffle: bool, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )


def s1_bin_centers(vocab_size: int, clip: float, device: torch.device) -> torch.Tensor:
    edges = torch.linspace(-clip, clip, vocab_size + 1, device=device)
    return (edges[:-1] + edges[1:]) / 2


def train_one_epoch(
    model: KronosStyleTokenLM,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    device: torch.device,
    args: argparse.Namespace,
    scaler: torch.amp.GradScaler | None,
) -> dict[str, float]:
    model.train()
    losses: list[float] = []
    s1_losses: list[float] = []
    s2_losses: list[float] = []
    for batch in loader:
        s1 = batch["s1"].to(device)
        s2 = batch["s2"].to(device)
        stamp = batch["stamp"].to(device)
        token_in = (s1[:, :-1], s2[:, :-1], stamp[:, :-1, :])
        token_out = (s1[:, 1:], s2[:, 1:])
        optimizer.zero_grad(set_to_none=True)
        autocast = torch.amp.autocast(device_type="cuda", dtype=torch.float16) if scaler is not None else contextlib.nullcontext()
        with autocast:
            logits = model(*token_in, s1_targets=token_out[0])
            loss, s1_loss, s2_loss = model.compute_loss(logits[0], logits[1], token_out[0], token_out[1])
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        losses.append(float(loss.detach().cpu()))
        s1_losses.append(float(s1_loss.detach().cpu()))
        s2_losses.append(float(s2_loss.detach().cpu()))
    return {"loss": float(np.mean(losses)), "s1_loss": float(np.mean(s1_losses)), "s2_loss": float(np.mean(s2_losses))}


@torch.no_grad()
def evaluate(
    model: KronosStyleTokenLM,
    loader: DataLoader,
    split: str,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[dict[str, float | int | str], pd.DataFrame]:
    model.eval()
    losses: list[float] = []
    s1_losses: list[float] = []
    s2_losses: list[float] = []
    rows: list[dict[str, float | str | int]] = []
    centers = s1_bin_centers(args.s1_vocab_size, args.clip, device)
    rank_position = args.context_length - 1
    for batch in loader:
        s1 = batch["s1"].to(device)
        s2 = batch["s2"].to(device)
        stamp = batch["stamp"].to(device)
        token_in = (s1[:, :-1], s2[:, :-1], stamp[:, :-1, :])
        token_out = (s1[:, 1:], s2[:, 1:])
        logits = model(*token_in, s1_targets=token_out[0])
        loss, s1_loss, s2_loss = model.compute_loss(logits[0], logits[1], token_out[0], token_out[1])
        losses.append(float(loss.cpu()))
        s1_losses.append(float(s1_loss.cpu()))
        s2_losses.append(float(s2_loss.cpu()))
        probs = torch.softmax(logits[0][:, rank_position, :], dim=-1)
        expected_next_close_z = (probs * centers).sum(dim=-1)
        score = expected_next_close_z - batch["current_close_z"].to(device)
        true_h1_return = batch["true_h1_return"].to(device)
        for idx, origin_date in enumerate(batch["origin_date"]):
            rows.append(
                {
                    "split": split,
                    "origin_date": str(origin_date),
                    "symbol": str(batch["symbol"][idx]),
                    "pred_score": float(score[idx].cpu()),
                    "true_h1_return": float(true_h1_return[idx].cpu()),
                }
            )
    pred_frame = pd.DataFrame(rows)
    rankic_rows: list[dict[str, float | str | int]] = []
    for origin_date, group in pred_frame.groupby("origin_date", sort=False):
        group = group.replace([np.inf, -np.inf], np.nan).dropna(subset=["pred_score", "true_h1_return"])
        if len(group) < 2 or group["pred_score"].nunique() < 2 or group["true_h1_return"].nunique() < 2:
            continue
        rankic = group["pred_score"].rank(method="average").corr(
            group["true_h1_return"].rank(method="average"),
            method="pearson",
        )
        if pd.notna(rankic):
            rankic_rows.append(
                {
                    "split": split,
                    "origin_date": origin_date,
                    "rankic": float(rankic),
                    "asset_count": int(len(group)),
                }
            )
    rankic_frame = pd.DataFrame(rankic_rows)
    direction_valid = pred_frame["pred_score"].notna() & pred_frame["true_h1_return"].notna()
    direction_acc = (
        float((np.sign(pred_frame.loc[direction_valid, "pred_score"]) == np.sign(pred_frame.loc[direction_valid, "true_h1_return"])).mean())
        if direction_valid.any()
        else float("nan")
    )
    summary = {
        "split": split,
        "loss": float(np.mean(losses)),
        "s1_loss": float(np.mean(s1_losses)),
        "s2_loss": float(np.mean(s2_losses)),
        "perplexity": float(np.exp(np.mean(losses))),
        "h1_rankic_mean": float(rankic_frame["rankic"].mean()) if not rankic_frame.empty else float("nan"),
        "h1_rankic_date_count": int(len(rankic_frame)),
        "h1_directional_accuracy": direction_acc,
        "sample_count": int(len(pred_frame)),
    }
    return summary, rankic_frame


def write_report(path: Path, args: argparse.Namespace, summary: pd.DataFrame, parameter_count: int, best_epoch: int) -> None:
    lines = [
        "# P52 Kronos-Style Token LM",
        "",
        "P52 is a course-scale Kronos-style experiment: sliding-window K-line normalization, deterministic hierarchical K-line tokens, causal next-token cross entropy, and a lightweight h1 RankIC probe.",
        "",
        "It does not claim to reproduce the official Kronos learned BSQ tokenizer. It is a controlled step toward the same language-model training protocol.",
        "",
        f"- context_length: {args.context_length}",
        f"- prediction_length: {args.prediction_length}",
        f"- s1_vocab_size: {args.s1_vocab_size}",
        f"- s2_vocab_size: {args.s2_bins ** 3}",
        f"- Transformer: d_model={args.d_model}, layers={args.num_layers}, heads={args.num_heads}",
        f"- parameters: {parameter_count}",
        f"- best_epoch: {best_epoch}",
        "",
        "| split | loss | ppl | h1 RankIC | h1 dates | h1 dir acc | samples |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.to_dict("records"):
        lines.append(
            "| {split} | {loss:.6f} | {perplexity:.4f} | {h1_rankic_mean:.6f} | {h1_rankic_date_count} | {h1_directional_accuracy:.4f} | {sample_count} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "Kronos ideas borrowed:",
            "- Normalize each sample window using past context only.",
            "- Convert continuous OHLCV K-lines into hierarchical tokens.",
            "- Train a causal Transformer with next-token cross entropy.",
            "- Keep h1 RankIC only as a probe, not as the main final h30 benchmark.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if amp_enabled else None
    print(format_torch_backend_summary(device))
    if args.backend_check_only:
        return

    data = load_ohlcv(Path(args.ohlcv_data), args)
    train_dataset = KronosLiteDataset(data, "train", args)
    val_dataset = KronosLiteDataset(data, "val", args)
    test_dataset = KronosLiteDataset(data, "test", args)
    train_loader = make_loader(train_dataset, args, shuffle=True, device=device)
    val_loader = make_loader(val_dataset, args, shuffle=False, device=device)
    test_loader = make_loader(test_dataset, args, shuffle=False, device=device)

    s2_vocab_size = args.s2_bins**3
    model = KronosStyleTokenLM(
        s1_vocab_size=args.s1_vocab_size,
        s2_vocab_size=s2_vocab_size,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=max(1, len(train_loader)),
        pct_start=0.03,
        div_factor=10,
    )
    parameter_count = sum(param.numel() for param in model.parameters())
    print(
        f"device={device} amp={amp_enabled} symbols={data['symbol'].nunique()} "
        f"train_samples={len(train_dataset)} val_samples={len(val_dataset)} test_samples={len(test_dataset)} "
        f"parameters={parameter_count}"
    )

    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")
    best_epoch = 0
    train_log: list[dict[str, float | int]] = []
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, scheduler, device, args, scaler)
        val_summary, _ = evaluate(model, val_loader, "val", device, args)
        row = {
            "epoch": int(epoch),
            "train_loss": train_metrics["loss"],
            "train_s1_loss": train_metrics["s1_loss"],
            "train_s2_loss": train_metrics["s2_loss"],
            "val_loss": float(val_summary["loss"]),
            "val_h1_rankic_mean": float(val_summary["h1_rankic_mean"]),
        }
        train_log.append(row)
        print(
            f"epoch={epoch:03d} train_loss={row['train_loss']:.6f} "
            f"val_loss={row['val_loss']:.6f} val_h1_rankic={row['val_h1_rankic_mean']:.6f}"
        )
        if float(val_summary["loss"]) < best_val_loss:
            best_val_loss = float(val_summary["loss"])
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    val_summary, val_rankic = evaluate(model, val_loader, "val", device, args)
    test_summary, test_rankic = evaluate(model, test_loader, "test", device, args)
    summary = pd.DataFrame([val_summary, test_summary])
    rankic = pd.concat([val_rankic, test_rankic], ignore_index=True) if not val_rankic.empty or not test_rankic.empty else pd.DataFrame()

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    models_dir = PROJECT_ROOT / "results" / "models"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    summary_path = metrics_dir / f"{prefix}_summary.csv"
    rankic_path = metrics_dir / f"{prefix}_rankic_by_date.csv"
    log_path = metrics_dir / f"{prefix}_train_log.csv"
    report_path = metrics_dir / f"{prefix}_report.md"
    model_path = models_dir / f"{prefix}.pt"
    summary.to_csv(summary_path, index=False)
    rankic.to_csv(rankic_path, index=False)
    pd.DataFrame(train_log).to_csv(log_path, index=False)
    torch.save(
        {
            "model_state": model.state_dict(),
            "args": vars(args),
            "parameter_count": parameter_count,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
        },
        model_path,
    )
    write_report(report_path, args, summary, parameter_count, best_epoch)
    print(f"wrote {summary_path}")
    print(f"wrote {rankic_path}")
    print(f"wrote {report_path}")
    print(f"wrote {model_path}")


if __name__ == "__main__":
    main()
