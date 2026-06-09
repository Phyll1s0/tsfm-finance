from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd
import torch

SCRIPT_ROOT = PROJECT_ROOT / "scripts"
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from train_p52_kronos_style_token_lm import KronosStyleTokenLM, load_ohlcv, resolve_device  # noqa: E402
from train_p53_learned_kline_tokenizer import FEATURE_COLUMNS, LearnedKlineTokenizer  # noqa: E402
from train_p53_learned_token_lm import LearnedTokenLMDataset, decode_token_ids, tokenize_batch  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Autoregressive h-probe scoring for P53 learned-token LM.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer-checkpoint", default="", help="Override tokenizer checkpoint path saved in the LM checkpoint.")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 5, 20, 30])
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-samples", type=int, default=0, help="Optional cap for quick scoring. 0 means full split.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-prefix", default="")
    return parser.parse_args()


def batch_items(dataset: LearnedTokenLMDataset, start: int, end: int) -> dict[str, object]:
    items = [dataset[idx] for idx in range(start, end)]
    tensor_keys = ["x", "stamp", "current_close_z"]
    batch: dict[str, object] = {
        key: torch.stack([item[key] for item in items])  # type: ignore[index]
        for key in tensor_keys
    }
    batch["origin_date"] = [str(item["origin_date"]) for item in items]
    batch["symbol"] = [str(item["symbol"]) for item in items]
    return batch


def true_returns_for_batch(dataset: LearnedTokenLMDataset, start: int, end: int, horizons: list[int]) -> dict[int, list[float]]:
    out = {horizon: [] for horizon in horizons}
    for idx in range(start, end):
        sample = dataset.samples[idx]
        frame = dataset.frames[sample.symbol]
        raw = frame.iloc[sample.start_idx : sample.start_idx + dataset.window_length][["close"]].to_numpy(dtype=float).reshape(-1)
        context_idx = dataset.context_length - 1
        current_close = raw[context_idx]
        for horizon in horizons:
            future_idx = context_idx + horizon
            if future_idx >= len(raw) or current_close <= 0 or raw[future_idx] <= 0:
                out[horizon].append(float("nan"))
            else:
                out[horizon].append(float(np.log(raw[future_idx]) - np.log(current_close)))
    return out


def load_tokenizer(path: Path, device: torch.device) -> tuple[LearnedKlineTokenizer, dict[str, object]]:
    checkpoint = torch.load(path, map_location=device)
    token_args = dict(checkpoint["args"])
    state = checkpoint["model_state"]
    if any(key.startswith("tokenizer.") for key in state):
        state = {
            key.removeprefix("tokenizer."): value
            for key, value in state.items()
            if key.startswith("tokenizer.")
        }
    tokenizer = LearnedKlineTokenizer(
        input_dim=len(FEATURE_COLUMNS),
        s1_vocab_size=int(token_args["s1_vocab_size"]),
        s2_vocab_size=int(token_args["s2_vocab_size"]),
        d_model=int(token_args["d_model"]),
        dropout=float(token_args.get("dropout", 0.0)),
    ).to(device)
    tokenizer.load_state_dict(state)
    tokenizer.eval()
    for param in tokenizer.parameters():
        param.requires_grad_(False)
    return tokenizer, token_args


@torch.no_grad()
def autoregressive_scores(
    lm: KronosStyleTokenLM,
    tokenizer: LearnedKlineTokenizer,
    batch: dict[str, object],
    horizons: list[int],
    device: torch.device,
    context_length: int,
) -> dict[int, np.ndarray]:
    x = batch["x"].to(device)  # type: ignore[union-attr]
    stamp = batch["stamp"].to(device)  # type: ignore[union-attr]
    current_close_z = batch["current_close_z"].to(device)  # type: ignore[union-attr]
    s1, s2 = tokenize_batch(tokenizer, x)

    max_horizon = max(horizons)
    gen_s1 = s1[:, :context_length]
    gen_s2 = s2[:, :context_length]
    context_len = gen_s1.shape[1]

    scores: dict[int, torch.Tensor] = {}
    for step in range(1, max_horizon + 1):
        current_stamp = stamp[:, : context_len + step - 1, :]
        s1_logits, s2_logits = lm(gen_s1, gen_s2, current_stamp)
        next_s1 = s1_logits[:, -1, :].argmax(dim=-1)
        next_s2 = s2_logits[:, -1, :].argmax(dim=-1)
        decoded = decode_token_ids(tokenizer, next_s1, next_s2)
        gen_s1 = torch.cat([gen_s1, next_s1[:, None]], dim=1)
        gen_s2 = torch.cat([gen_s2, next_s2[:, None]], dim=1)
        if step in horizons:
            scores[step] = decoded[:, 3] - current_close_z
    return {horizon: tensor.detach().cpu().numpy() for horizon, tensor in scores.items()}


def infer_context_length(checkpoint_args: dict[str, object]) -> int:
    value = checkpoint_args.get("context_length")
    if value is None:
        raise ValueError("checkpoint args missing context_length")
    return int(value)


def rankic_by_date(rows: list[dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    out: list[dict[str, object]] = []
    for horizon, horizon_frame in frame.groupby("horizon", sort=True):
        for origin_date, group in horizon_frame.groupby("origin_date", sort=False):
            group = group.replace([np.inf, -np.inf], np.nan).dropna(subset=["pred_score", "true_return"])
            if len(group) < 2 or group["pred_score"].nunique() < 2 or group["true_return"].nunique() < 2:
                continue
            rankic = group["pred_score"].rank(method="average").corr(
                group["true_return"].rank(method="average"),
                method="pearson",
            )
            if pd.notna(rankic):
                out.append(
                    {
                        "horizon": int(horizon),
                        "origin_date": origin_date,
                        "rankic": float(rankic),
                        "asset_count": int(len(group)),
                    }
                )
    return pd.DataFrame(out)


def write_report(path: Path, summary: pd.DataFrame, args: argparse.Namespace, checkpoint_args: dict[str, object]) -> None:
    lines = [
        "# P53 Learned-Token Autoregressive Probe Report",
        "",
        "This report scores the P53 learned-token LM by autoregressively generating future learned s1/s2 K-line tokens from historical context, then decoding the generated token into a close-z score.",
        "",
        f"- checkpoint: `{args.checkpoint}`",
        f"- split: {args.split}",
        f"- horizons: {args.horizons}",
        f"- context_length: {checkpoint_args.get('context_length')}",
        f"- sample_size: {checkpoint_args.get('sample_size')}",
        "",
        "| horizon | mean RankIC | dates | positive rate | mean asset count |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in summary.to_dict("records"):
        lines.append(
            "| {horizon} | {mean_rankic:.6f} | {date_count} | {positive_rate:.4f} | {mean_asset_count:.2f} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "Interpretation: this is the direct P53 counterpart to the P52 autoregressive probe. It should be compared to P52 deterministic-token h1/h5/h20/h30 under the same all-A 300 split.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_args = dict(checkpoint["args"])
    checkpoint_args["max_train_samples"] = 0
    checkpoint_args["max_val_samples"] = args.max_samples if args.split == "val" else 0
    checkpoint_args["max_test_samples"] = args.max_samples if args.split == "test" else 0
    checkpoint_args["device"] = args.device
    checkpoint_args = argparse.Namespace(**checkpoint_args)
    checkpoint_args.context_length = infer_context_length(vars(checkpoint_args))
    checkpoint_args.prediction_length = max(max(args.horizons), int(checkpoint_args.prediction_length))

    device = resolve_device(args.device)
    tokenizer_path = Path(args.tokenizer_checkpoint or checkpoint["args"]["tokenizer_checkpoint"])
    data = load_ohlcv(Path(checkpoint_args.ohlcv_data), checkpoint_args)
    dataset = LearnedTokenLMDataset(data, args.split, checkpoint_args)
    tokenizer, token_args = load_tokenizer(tokenizer_path, device)
    lm = KronosStyleTokenLM(
        s1_vocab_size=int(token_args["s1_vocab_size"]),
        s2_vocab_size=int(token_args["s2_vocab_size"]),
        d_model=int(checkpoint_args.d_model),
        num_layers=int(checkpoint_args.num_layers),
        num_heads=int(checkpoint_args.num_heads),
        dropout=float(checkpoint_args.dropout),
    ).to(device)
    lm.load_state_dict(checkpoint["model_state"])
    lm.eval()

    rows: list[dict[str, object]] = []
    for start in range(0, len(dataset), args.batch_size):
        end = min(start + args.batch_size, len(dataset))
        batch = batch_items(dataset, start, end)
        pred_scores = autoregressive_scores(lm, tokenizer, batch, args.horizons, device, int(checkpoint_args.context_length))
        true_returns = true_returns_for_batch(dataset, start, end, args.horizons)
        for local_idx, symbol in enumerate(batch["symbol"]):  # type: ignore[index]
            origin_date = batch["origin_date"][local_idx]  # type: ignore[index]
            for horizon in args.horizons:
                rows.append(
                    {
                        "split": args.split,
                        "symbol": symbol,
                        "origin_date": origin_date,
                        "horizon": int(horizon),
                        "pred_score": float(pred_scores[horizon][local_idx]),
                        "true_return": float(true_returns[horizon][local_idx]),
                    }
                )

    pred_frame = pd.DataFrame(rows)
    rankic = rankic_by_date(rows)
    summary = (
        rankic.groupby("horizon", as_index=False)
        .agg(
            mean_rankic=("rankic", "mean"),
            std_rankic=("rankic", "std"),
            date_count=("rankic", "count"),
            positive_rate=("rankic", lambda values: float((values > 0).mean())),
            mean_asset_count=("asset_count", "mean"),
        )
        if not rankic.empty
        else pd.DataFrame(columns=["horizon", "mean_rankic", "std_rankic", "date_count", "positive_rate", "mean_asset_count"])
    )

    prefix = args.output_prefix or f"{checkpoint_path.stem}_{args.split}_autoregressive_probe"
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    pred_path = metrics_dir / f"{prefix}_predictions.csv"
    rankic_path = metrics_dir / f"{prefix}_rankic_by_date.csv"
    summary_path = metrics_dir / f"{prefix}_summary.csv"
    report_path = metrics_dir / f"{prefix}_report.md"
    pred_frame.to_csv(pred_path, index=False)
    rankic.to_csv(rankic_path, index=False)
    summary.to_csv(summary_path, index=False)
    write_report(report_path, summary, args, vars(checkpoint_args))
    print(f"wrote {pred_path}")
    print(f"wrote {rankic_path}")
    print(f"wrote {summary_path}")
    print(f"wrote {report_path}")
    if not summary.empty:
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
