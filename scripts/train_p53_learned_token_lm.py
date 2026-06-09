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
from torch.utils.data import DataLoader, Dataset

from tsfm_finance.utils.torch_backend import format_torch_backend_summary

from train_p52_kronos_style_token_lm import KronosStyleTokenLM, TIME_COLUMNS, load_ohlcv
from train_p53_learned_kline_tokenizer import FEATURE_COLUMNS, LearnedKlineTokenizer


@dataclass(frozen=True)
class LearnedTokenSample:
    symbol: str
    start_idx: int
    origin_date: str
    split: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P53 Kronos-style LM trained on learned K-line tokenizer outputs."
    )
    parser.add_argument("--ohlcv-data", default=str(PROJECT_ROOT / "data" / "processed" / "baostock_all_a_daily_ohlcv.csv"))
    parser.add_argument("--tokenizer-checkpoint", required=True)
    parser.add_argument("--sample-size", default="300")
    parser.add_argument("--min-history-days", type=int, default=720)
    parser.add_argument("--start-date", default="2016-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--context-length", type=int, default=60)
    parser.add_argument("--prediction-length", type=int, default=30)
    parser.add_argument("--clip", type=float, default=5.0)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=2.0)
    parser.add_argument("--max-train-samples", type=int, default=120000)
    parser.add_argument("--max-val-samples", type=int, default=30000)
    parser.add_argument("--max-test-samples", type=int, default=30000)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--backend-check-only", action="store_true")
    parser.add_argument("--output-prefix", default="p53_learned_token_lm")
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


class LearnedTokenLMDataset(Dataset):
    def __init__(self, data: pd.DataFrame, split: str, args: argparse.Namespace) -> None:
        self.split = split
        self.context_length = int(args.context_length)
        self.prediction_length = int(args.prediction_length)
        self.window_length = self.context_length + self.prediction_length + 1
        self.clip = float(args.clip)
        self.train_end = pd.Timestamp(args.train_end)
        self.val_end = pd.Timestamp(args.val_end)
        self.frames: dict[str, pd.DataFrame] = {}
        self.samples: list[LearnedTokenSample] = []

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
                    self.samples.append(
                        LearnedTokenSample(str(symbol), start_idx, str(origin_date.date()), sample_split)
                    )

        cap = {
            "train": int(args.max_train_samples),
            "val": int(args.max_val_samples),
            "test": int(args.max_test_samples),
        }.get(split, 0)
        if cap > 0 and len(self.samples) > cap:
            rng = random.Random(args.seed + {"train": 21, "val": 22, "test": 23}[split])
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
        stamp = window[TIME_COLUMNS].to_numpy(dtype=np.float32)
        context_idx = self.context_length - 1
        next_idx = self.context_length
        true_h1_return = float(np.log(raw[next_idx, 3]) - np.log(raw[context_idx, 3]))
        current_close_z = float(x[context_idx, 3])
        return {
            "x": torch.from_numpy(x),
            "stamp": torch.from_numpy(stamp),
            "current_close_z": torch.tensor(current_close_z, dtype=torch.float32),
            "true_h1_return": torch.tensor(true_h1_return, dtype=torch.float32),
            "origin_date": sample.origin_date,
            "symbol": sample.symbol,
        }


def make_loader(dataset: Dataset, args: argparse.Namespace, shuffle: bool, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )


def load_learned_tokenizer(path: Path, device: torch.device) -> tuple[LearnedKlineTokenizer, dict]:
    checkpoint = torch.load(path, map_location=device)
    token_args = checkpoint["args"]
    state = checkpoint["model_state"]
    if any(key.startswith("tokenizer.") for key in state):
        state = {
            key.removeprefix("tokenizer."): value
            for key, value in state.items()
            if key.startswith("tokenizer.")
        }
    model = LearnedKlineTokenizer(
        input_dim=len(FEATURE_COLUMNS),
        s1_vocab_size=int(token_args["s1_vocab_size"]),
        s2_vocab_size=int(token_args["s2_vocab_size"]),
        d_model=int(token_args["d_model"]),
        dropout=float(token_args.get("dropout", 0.0)),
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, token_args


@torch.no_grad()
def tokenize_batch(tokenizer: LearnedKlineTokenizer, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = tokenizer(x, temperature=0.35, hard=True)
    return out["s1_ids"].long(), out["s2_ids"].long()


@torch.no_grad()
def decode_token_ids(tokenizer: LearnedKlineTokenizer, s1_ids: torch.Tensor, s2_ids: torch.Tensor) -> torch.Tensor:
    s1_z = tokenizer.s1_embedding[s1_ids]
    s2_z = tokenizer.s2_embedding[s2_ids]
    return tokenizer.decoder(torch.cat([s1_z, s2_z], dim=-1))


def train_one_epoch(
    lm: KronosStyleTokenLM,
    tokenizer: LearnedKlineTokenizer,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    device: torch.device,
    args: argparse.Namespace,
    scaler: torch.amp.GradScaler | None,
) -> dict[str, float]:
    lm.train()
    losses: list[float] = []
    s1_losses: list[float] = []
    s2_losses: list[float] = []
    for batch in loader:
        x = batch["x"].to(device)
        stamp = batch["stamp"].to(device)
        with torch.no_grad():
            s1, s2 = tokenize_batch(tokenizer, x)
        token_in = (s1[:, :-1], s2[:, :-1], stamp[:, :-1, :])
        token_out = (s1[:, 1:], s2[:, 1:])
        optimizer.zero_grad(set_to_none=True)
        autocast = torch.amp.autocast(device_type="cuda", dtype=torch.float16) if scaler is not None else contextlib.nullcontext()
        with autocast:
            logits = lm(*token_in, s1_targets=token_out[0])
            loss, s1_loss, s2_loss = lm.compute_loss(logits[0], logits[1], token_out[0], token_out[1])
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(lm.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(lm.parameters(), args.grad_clip)
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        losses.append(float(loss.detach().cpu()))
        s1_losses.append(float(s1_loss.detach().cpu()))
        s2_losses.append(float(s2_loss.detach().cpu()))
    return {"loss": float(np.mean(losses)), "s1_loss": float(np.mean(s1_losses)), "s2_loss": float(np.mean(s2_losses))}


@torch.no_grad()
def evaluate(
    lm: KronosStyleTokenLM,
    tokenizer: LearnedKlineTokenizer,
    loader: DataLoader,
    split: str,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[dict[str, float | int | str], pd.DataFrame]:
    lm.eval()
    losses: list[float] = []
    s1_losses: list[float] = []
    s2_losses: list[float] = []
    rows: list[dict[str, float | str | int]] = []
    rank_position = args.context_length - 1
    for batch in loader:
        x = batch["x"].to(device)
        stamp = batch["stamp"].to(device)
        s1, s2 = tokenize_batch(tokenizer, x)
        token_in = (s1[:, :-1], s2[:, :-1], stamp[:, :-1, :])
        token_out = (s1[:, 1:], s2[:, 1:])
        teacher_logits = lm(*token_in, s1_targets=token_out[0])
        loss, s1_loss, s2_loss = lm.compute_loss(teacher_logits[0], teacher_logits[1], token_out[0], token_out[1])
        free_logits = lm(*token_in, s1_targets=None)
        pred_s1 = free_logits[0][:, rank_position, :].argmax(dim=-1)
        pred_s2 = free_logits[1][:, rank_position, :].argmax(dim=-1)
        pred_recon = decode_token_ids(tokenizer, pred_s1, pred_s2)
        pred_next_close_z = pred_recon[:, 3]
        score = pred_next_close_z - batch["current_close_z"].to(device)
        true_h1_return = batch["true_h1_return"].to(device)
        losses.append(float(loss.cpu()))
        s1_losses.append(float(s1_loss.cpu()))
        s2_losses.append(float(s2_loss.cpu()))
        for idx, origin_date in enumerate(batch["origin_date"]):
            rows.append(
                {
                    "split": split,
                    "origin_date": str(origin_date),
                    "symbol": str(batch["symbol"][idx]),
                    "pred_score": float(score[idx].cpu()),
                    "true_h1_return": float(true_h1_return[idx].cpu()),
                    "pred_s1": int(pred_s1[idx].cpu()),
                    "pred_s2": int(pred_s2[idx].cpu()),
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
        "pred_s1_used_codes": int(pred_frame["pred_s1"].nunique()) if not pred_frame.empty else 0,
        "pred_s2_used_codes": int(pred_frame["pred_s2"].nunique()) if not pred_frame.empty else 0,
    }
    return summary, rankic_frame


def write_report(path: Path, args: argparse.Namespace, summary: pd.DataFrame, parameter_count: int, best_epoch: int, token_args: dict) -> None:
    lines = [
        "# P53 Learned-Token Kronos-Style LM",
        "",
        "This experiment freezes the P53 learned K-line tokenizer and trains the same lightweight causal Transformer protocol used in P52. It tests whether learned discrete K-line states improve the token-LM probe over deterministic hand-made bins.",
        "",
        f"- tokenizer_checkpoint: {args.tokenizer_checkpoint}",
        f"- tokenizer s1/s2 vocab: {token_args['s1_vocab_size']} / {token_args['s2_vocab_size']}",
        f"- LM Transformer: d_model={args.d_model}, layers={args.num_layers}, heads={args.num_heads}",
        f"- parameters: {parameter_count}",
        f"- best_epoch: {best_epoch}",
        "",
        "| split | loss | ppl | h1 RankIC | h1 dates | h1 dir acc | pred s1 used | pred s2 used | samples |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.to_dict("records"):
        lines.append(
            "| {split} | {loss:.6f} | {perplexity:.4f} | {h1_rankic_mean:.6f} | {h1_rankic_date_count} | {h1_directional_accuracy:.4f} | {pred_s1_used_codes} | {pred_s2_used_codes} | {sample_count} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "Important caveat:",
            "- The h1 score is decoded from predicted learned tokens, so it is more faithful than ordinal-bin decoding but still only a probe.",
            "- The decisive comparison will be the same autoregressive h1/h5/h20/h30 probe against P52 deterministic tokens.",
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
    train_dataset = LearnedTokenLMDataset(data, "train", args)
    val_dataset = LearnedTokenLMDataset(data, "val", args)
    test_dataset = LearnedTokenLMDataset(data, "test", args)
    train_loader = make_loader(train_dataset, args, shuffle=True, device=device)
    val_loader = make_loader(val_dataset, args, shuffle=False, device=device)
    test_loader = make_loader(test_dataset, args, shuffle=False, device=device)

    tokenizer, token_args = load_learned_tokenizer(Path(args.tokenizer_checkpoint), device)
    lm = KronosStyleTokenLM(
        s1_vocab_size=int(token_args["s1_vocab_size"]),
        s2_vocab_size=int(token_args["s2_vocab_size"]),
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(lm.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=max(1, len(train_loader)),
        pct_start=0.03,
        div_factor=10,
    )
    parameter_count = sum(param.numel() for param in lm.parameters())
    print(
        f"device={device} amp={amp_enabled} symbols={data['symbol'].nunique()} "
        f"train_samples={len(train_dataset)} val_samples={len(val_dataset)} test_samples={len(test_dataset)} "
        f"lm_parameters={parameter_count}"
    )

    best_state = copy.deepcopy(lm.state_dict())
    best_val_loss = float("inf")
    best_epoch = 0
    train_log: list[dict[str, float | int]] = []
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(lm, tokenizer, train_loader, optimizer, scheduler, device, args, scaler)
        val_summary, _ = evaluate(lm, tokenizer, val_loader, "val", device, args)
        row = {
            "epoch": int(epoch),
            "train_loss": train_metrics["loss"],
            "train_s1_loss": train_metrics["s1_loss"],
            "train_s2_loss": train_metrics["s2_loss"],
            "val_loss": float(val_summary["loss"]),
            "val_h1_rankic_mean": float(val_summary["h1_rankic_mean"]),
            "val_pred_s1_used_codes": int(val_summary["pred_s1_used_codes"]),
            "val_pred_s2_used_codes": int(val_summary["pred_s2_used_codes"]),
        }
        train_log.append(row)
        print(
            f"epoch={epoch:03d} train_loss={row['train_loss']:.6f} "
            f"val_loss={row['val_loss']:.6f} val_h1_rankic={row['val_h1_rankic_mean']:.6f} "
            f"pred_s1_used={row['val_pred_s1_used_codes']} pred_s2_used={row['val_pred_s2_used_codes']}"
        )
        if float(val_summary["loss"]) < best_val_loss:
            best_val_loss = float(val_summary["loss"])
            best_epoch = epoch
            best_state = copy.deepcopy(lm.state_dict())

    lm.load_state_dict(best_state)
    val_summary, val_rankic = evaluate(lm, tokenizer, val_loader, "val", device, args)
    test_summary, test_rankic = evaluate(lm, tokenizer, test_loader, "test", device, args)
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
            "model_state": lm.state_dict(),
            "args": vars(args),
            "tokenizer_args": token_args,
            "parameter_count": parameter_count,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
        },
        model_path,
    )
    write_report(report_path, args, summary, parameter_count, best_epoch, token_args)
    print(f"wrote {summary_path}")
    print(f"wrote {rankic_path}")
    print(f"wrote {log_path}")
    print(f"wrote {report_path}")
    print(f"wrote {model_path}")


if __name__ == "__main__":
    main()
