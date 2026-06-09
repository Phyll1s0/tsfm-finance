from __future__ import annotations

import argparse
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

SRC_ROOT = PROJECT_ROOT / "src"
SCRIPT_ROOT = PROJECT_ROOT / "scripts"
for path in [SRC_ROOT, SCRIPT_ROOT]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from evaluate_p17_kline_token_language import add_kline_token_language_features  # noqa: E402
from train_mid_horizon_residual_adaptation import RETURN_VOL_FEATURES, load_manifest, safe_markdown_table  # noqa: E402
from train_p9_hierarchical_theme_adapter import (  # noqa: E402
    add_hierarchical_targets,
    add_target_end_dates,
    attach_theme_buckets,
    direction_frame,
    evaluation_rows,
    fit_ridge,
    horizon_frame,
    retention_summary,
    score_metric,
    summarize_rows,
)
from train_regime_gated_residual_adapter import filter_universe  # noqa: E402
from tsfm_finance.data.features import build_financial_features, finlite_feature_columns  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "P20 constrained token gate: use Kronos-style K-line token features only as a bounded gate "
            "between conservative and aggressive continuous K-line models."
        )
    )
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_personal_watchlist_daily_ohlcv_latest.csv"),
    )
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "configs" / "stock_universes.csv"))
    parser.add_argument("--universe", default="personal_watchlist_etf")
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 20, 30])
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--token-windows", type=int, nargs="+", default=[5, 10, 20, 40, 60])
    parser.add_argument("--base-alphas", type=float, nargs="+", default=[10.0, 100.0, 1000.0, 10000.0])
    parser.add_argument("--expert-alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0])
    parser.add_argument("--max-gates", type=float, nargs="+", default=[0.0, 0.05, 0.10, 0.20, 0.35])
    parser.add_argument("--gate-c", type=float, default=1.0)
    parser.add_argument("--min-assets", type=int, default=8)
    parser.add_argument("--min-theme-assets", type=int, default=2)
    parser.add_argument("--min-themes", type=int, default=4)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--selection-metric", choices=["raw_asset", "theme_neutral_asset", "balanced"], default="balanced")
    parser.add_argument("--output-prefix", default="p20_constrained_token_gate")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


@dataclass
class GateBundle:
    model: object | None
    constant_prob: float
    feature_cols: list[str]

    def predict_prob(self, frame: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            return np.full(len(frame), self.constant_prob, dtype=float)
        return self.model.predict_proba(frame[self.feature_cols])[:, 1].astype(float)


def selection_score(summary: pd.DataFrame, model: str, mode: str) -> float:
    if mode == "balanced":
        raw = score_metric(summary, model, "raw_asset")
        neutral = score_metric(summary, model, "theme_neutral_asset")
        values = [value for value in [raw, neutral] if pd.notna(value)]
        return float(np.mean(values)) if values else float("nan")
    return score_metric(summary, model, mode)


def select_alpha(
    train: pd.DataFrame,
    val: pd.DataFrame,
    cols: list[str],
    target_col: str,
    alphas: list[float],
    model_name: str,
    horizon: int,
    protocol: str,
    args: argparse.Namespace,
) -> tuple[float, float]:
    best_alpha = float(alphas[0])
    best_score = float("-inf")
    for alpha in alphas:
        model = fit_ridge(train, cols, target_col, float(alpha))
        pred = model.predict(val[cols])
        dirs = direction_frame(val, pred, f"{model_name}_val", horizon, protocol)
        rows = evaluation_rows(dirs, args.min_assets, args.min_theme_assets, args.min_themes, args.long_short_fraction)
        summary = summarize_rows(rows)
        score = selection_score(summary, f"{model_name}_val", args.selection_metric)
        if pd.notna(score) and score > best_score:
            best_alpha = float(alpha)
            best_score = float(score)
    return best_alpha, best_score


def fit_gate(
    frame: pd.DataFrame,
    token_cols: list[str],
    true_values: np.ndarray,
    base_pred: np.ndarray,
    expert_pred: np.ndarray,
    c_value: float,
) -> tuple[GateBundle, dict[str, float]]:
    help_label = (np.abs(true_values - expert_pred) < np.abs(true_values - base_pred)).astype(int)
    help_rate = float(help_label.mean()) if len(help_label) else 0.0
    audit = {
        "gate_help_rate": help_rate,
        "gate_positive_class_count": int(help_label.sum()),
        "gate_negative_class_count": int(len(help_label) - help_label.sum()),
        "gate_feature_count": len(token_cols),
    }
    if len(np.unique(help_label)) < 2:
        return GateBundle(model=None, constant_prob=help_rate, feature_cols=token_cols), audit
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=float(c_value), max_iter=2000, class_weight="balanced", random_state=7),
    )
    model.fit(frame[token_cols], help_label)
    return GateBundle(model=model, constant_prob=help_rate, feature_cols=token_cols), audit


def gated_prediction(
    frame: pd.DataFrame,
    gate: GateBundle,
    base_pred: np.ndarray,
    expert_pred: np.ndarray,
    max_gate: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gate_prob = gate.predict_prob(frame)
    gate_value = np.clip(float(max_gate) * gate_prob, 0.0, float(max_gate))
    residual = expert_pred - base_pred
    pred = base_pred + gate_value * residual
    return pred.astype(float), gate_value.astype(float), residual.astype(float)


def risk_gated_prediction(
    frame: pd.DataFrame,
    gate: GateBundle,
    base_pred: np.ndarray,
    expert_pred: np.ndarray,
    max_gate: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    help_prob = gate.predict_prob(frame)
    risk_prob = 1.0 - help_prob
    gate_value = np.clip(float(max_gate) * risk_prob, 0.0, float(max_gate))
    residual = expert_pred - base_pred
    pred = expert_pred - gate_value * residual
    return pred.astype(float), gate_value.astype(float), residual.astype(float)


def evaluate_pred(
    frame: pd.DataFrame,
    pred: np.ndarray,
    model_name: str,
    horizon: int,
    protocol: str,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dirs = direction_frame(frame, pred, model_name, horizon, protocol)
    rows = evaluation_rows(dirs, args.min_assets, args.min_theme_assets, args.min_themes, args.long_short_fraction)
    summary = summarize_rows(rows)
    return dirs, summary


def choose_max_gate(
    val: pd.DataFrame,
    gate: GateBundle,
    base_pred: np.ndarray,
    expert_pred: np.ndarray,
    max_gates: list[float],
    horizon: int,
    protocol: str,
    args: argparse.Namespace,
) -> tuple[float, float]:
    best_gate = float(max_gates[0])
    best_score = float("-inf")
    for max_gate in max_gates:
        pred, _, _ = gated_prediction(val, gate, base_pred, expert_pred, float(max_gate))
        _, summary = evaluate_pred(val, pred, f"h{horizon}_{protocol}_p20_token_gate_val", horizon, protocol, args)
        score = selection_score(summary, f"h{horizon}_{protocol}_p20_token_gate_val", args.selection_metric)
        if pd.notna(score) and score > best_score:
            best_gate = float(max_gate)
            best_score = float(score)
    return best_gate, best_score


def choose_risk_max_gate(
    val: pd.DataFrame,
    gate: GateBundle,
    base_pred: np.ndarray,
    expert_pred: np.ndarray,
    max_gates: list[float],
    horizon: int,
    protocol: str,
    args: argparse.Namespace,
) -> tuple[float, float]:
    best_gate = float(max_gates[0])
    best_score = float("-inf")
    for max_gate in max_gates:
        pred, _, _ = risk_gated_prediction(val, gate, base_pred, expert_pred, float(max_gate))
        _, summary = evaluate_pred(val, pred, f"h{horizon}_{protocol}_p20_token_risk_gate_val", horizon, protocol, args)
        score = selection_score(summary, f"h{horizon}_{protocol}_p20_token_risk_gate_val", args.selection_metric)
        if pd.notna(score) and score > best_score:
            best_gate = float(max_gate)
            best_score = float(score)
    return best_gate, best_score


def add_gate_columns(
    dirs: pd.DataFrame,
    gate_value: np.ndarray | None = None,
    residual: np.ndarray | None = None,
    base_pred: np.ndarray | None = None,
    expert_pred: np.ndarray | None = None,
) -> pd.DataFrame:
    out = dirs.copy()
    out["p20_gate_value"] = np.asarray(gate_value, dtype=float) if gate_value is not None else np.nan
    out["p20_candidate_residual"] = np.asarray(residual, dtype=float) if residual is not None else np.nan
    out["p20_base_pred"] = np.asarray(base_pred, dtype=float) if base_pred is not None else np.nan
    out["p20_expert_pred"] = np.asarray(expert_pred, dtype=float) if expert_pred is not None else np.nan
    if gate_value is not None:
        out["residual_active"] = out["p20_gate_value"] > 1e-9
    return out


def evaluate_horizon(
    features: pd.DataFrame,
    horizon: int,
    protocol: str,
    base_cols: list[str],
    token_cols: list[str],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, list[dict]]:
    frame = horizon_frame(features, horizon, sorted(set(base_cols + token_cols)), protocol, args.train_end, args.val_end)
    needed = ["asset_train_target"] + base_cols + token_cols
    frame = frame.dropna(subset=needed).copy()
    train = frame[frame["split"] == "train"].copy()
    val = frame[frame["split"] == "val"].copy()
    train_val = frame[frame["split"].isin(["train", "val"])].copy()
    test = frame[frame["split"] == "test"].copy()

    model_prefix = f"h{horizon}_{protocol}"
    base_alpha, base_val_score = select_alpha(
        train, val, base_cols, "asset_train_target", args.base_alphas, f"{model_prefix}_p20_base_conservative", horizon, protocol, args
    )
    expert_alpha, expert_val_score = select_alpha(
        train, val, base_cols, "asset_train_target", args.expert_alphas, f"{model_prefix}_p20_aggressive_continuous", horizon, protocol, args
    )

    train_base_model = fit_ridge(train, base_cols, "asset_train_target", base_alpha)
    train_expert_model = fit_ridge(train, base_cols, "asset_train_target", expert_alpha)
    val_base_pred = train_base_model.predict(val[base_cols])
    val_expert_pred = train_expert_model.predict(val[base_cols])
    train_base_pred = train_base_model.predict(train[base_cols])
    train_expert_pred = train_expert_model.predict(train[base_cols])
    gate, gate_audit = fit_gate(
        train,
        token_cols,
        train["asset_train_target"].to_numpy(dtype=float),
        train_base_pred,
        train_expert_pred,
        args.gate_c,
    )
    max_gate, gate_val_score = choose_max_gate(
        val, gate, val_base_pred, val_expert_pred, [float(item) for item in args.max_gates], horizon, protocol, args
    )
    risk_max_gate, risk_gate_val_score = choose_risk_max_gate(
        val, gate, val_base_pred, val_expert_pred, [float(item) for item in args.max_gates], horizon, protocol, args
    )

    final_base = fit_ridge(train_val, base_cols, "asset_train_target", base_alpha)
    final_expert = fit_ridge(train_val, base_cols, "asset_train_target", expert_alpha)
    train_val_base_pred = final_base.predict(train_val[base_cols])
    train_val_expert_pred = final_expert.predict(train_val[base_cols])
    final_gate, final_gate_audit = fit_gate(
        train_val,
        token_cols,
        train_val["asset_train_target"].to_numpy(dtype=float),
        train_val_base_pred,
        train_val_expert_pred,
        args.gate_c,
    )
    test_base_pred = final_base.predict(test[base_cols])
    test_expert_pred = final_expert.predict(test[base_cols])
    test_gate_pred, test_gate_value, test_residual = gated_prediction(
        test, final_gate, test_base_pred, test_expert_pred, max_gate
    )
    test_risk_pred, test_risk_gate_value, test_risk_residual = risk_gated_prediction(
        test, final_gate, test_base_pred, test_expert_pred, risk_max_gate
    )
    test_blend_pred = test_base_pred + max_gate * (test_expert_pred - test_base_pred)

    directions: list[pd.DataFrame] = []
    configs: list[dict] = []
    candidates = [
        ("p20_base_conservative", test_base_pred, None, None),
        ("p20_aggressive_continuous", test_expert_pred, None, None),
        ("p20_unconditional_bounded_blend", test_blend_pred, np.full(len(test), max_gate), test_expert_pred - test_base_pred),
        ("p20_constrained_token_gate", test_gate_pred, test_gate_value, test_residual),
        ("p20_token_risk_gate", test_risk_pred, test_risk_gate_value, test_risk_residual),
    ]
    for stem, pred, gate_values, residual in candidates:
        model_name = f"{model_prefix}_{stem}"
        dirs, _ = evaluate_pred(test, pred, model_name, horizon, protocol, args)
        directions.append(add_gate_columns(dirs, gate_values, residual, test_base_pred, test_expert_pred))

    gate_mean = float(np.mean(test_gate_value)) if len(test_gate_value) else float("nan")
    gate_std = float(np.std(test_gate_value)) if len(test_gate_value) else float("nan")
    risk_gate_mean = float(np.mean(test_risk_gate_value)) if len(test_risk_gate_value) else float("nan")
    risk_gate_std = float(np.std(test_risk_gate_value)) if len(test_risk_gate_value) else float("nan")
    residual_abs = float(np.mean(np.abs(test_residual))) if len(test_residual) else float("nan")
    for stem in [
        "p20_base_conservative",
        "p20_aggressive_continuous",
        "p20_unconditional_bounded_blend",
        "p20_constrained_token_gate",
        "p20_token_risk_gate",
    ]:
        is_gate = "gate" in stem
        is_risk_gate = stem == "p20_token_risk_gate"
        configs.append(
            {
                "horizon": horizon,
                "protocol": protocol,
                "model": f"{model_prefix}_{stem}",
                "base_alpha": base_alpha,
                "expert_alpha": expert_alpha,
                "base_val_score": base_val_score,
                "expert_val_score": expert_val_score,
                "selected_max_gate": risk_max_gate if is_risk_gate else (max_gate if is_gate or "blend" in stem else np.nan),
                "gate_val_score": risk_gate_val_score if is_risk_gate else (gate_val_score if is_gate else np.nan),
                "gate_help_rate_train": gate_audit["gate_help_rate"],
                "gate_help_rate_train_val": final_gate_audit["gate_help_rate"],
                "gate_mean_test": risk_gate_mean if is_risk_gate else (gate_mean if is_gate else np.nan),
                "gate_std_test": risk_gate_std if is_risk_gate else (gate_std if is_gate else np.nan),
                "candidate_residual_abs_test": residual_abs if is_gate or "blend" in stem else np.nan,
                "base_feature_count": len(base_cols),
                "token_gate_feature_count": len(token_cols) if is_gate else 0,
                "token_direct_return_features": 0,
                "symbol_or_name_features": 0,
                "leakage_risk": "low_no_symbol_onehot_token_gate_only" if is_gate else "none",
            }
        )
    return pd.concat(directions, ignore_index=True), configs


def main() -> None:
    args = parse_args()
    horizons = [int(item) for item in args.horizons]
    raw = pd.read_csv(args.data)
    raw["date"] = pd.to_datetime(raw["date"])
    raw["symbol"] = raw["symbol"].astype(str)
    for column in ["open", "high", "low", "close", "volume"]:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    raw = raw.dropna(subset=["open", "high", "low", "close"]).copy()
    manifest = load_manifest(Path(args.manifest))
    raw = filter_universe(raw, manifest, args.universe)
    if raw.empty:
        raise SystemExit(f"No OHLCV rows after universe filter: {args.universe}")

    features = build_financial_features(
        raw,
        horizons=horizons,
        market_symbols=sorted(raw["symbol"].unique()),
        train_end=args.train_end,
        val_end=args.val_end,
    )
    features = attach_theme_buckets(features, manifest)
    features, token_cols = add_kline_token_language_features(features, [int(item) for item in args.token_windows])
    features = add_target_end_dates(features, horizons)
    features = add_hierarchical_targets(features, horizons)

    baseline_cols = [column for column in RETURN_VOL_FEATURES if column in features.columns]
    kline_cols = [column for column in finlite_feature_columns() if column in features.columns]
    base_cols = sorted(set(baseline_cols + kline_cols))
    token_cols = sorted([column for column in token_cols if column in features.columns])

    all_directions: list[pd.DataFrame] = []
    all_configs: list[dict] = []
    split_rows: list[dict] = []
    for protocol in ["purged_embargo"]:
        for horizon in horizons:
            if not args.quiet:
                print(f"[P20] universe={args.universe} protocol={protocol} horizon={horizon}", flush=True)
            frame = horizon_frame(features, horizon, sorted(set(base_cols + token_cols)), protocol, args.train_end, args.val_end)
            frame = frame.dropna(subset=["asset_train_target"] + base_cols + token_cols).copy()
            split_rows.append(
                {
                    "universe": args.universe,
                    "horizon": horizon,
                    "protocol": protocol,
                    "train_rows": int((frame["split"] == "train").sum()),
                    "val_rows": int((frame["split"] == "val").sum()),
                    "test_rows": int((frame["split"] == "test").sum()),
                    "test_dates": int(frame.loc[frame["split"] == "test", "date"].nunique()),
                    "assets": int(frame["symbol"].nunique()),
                    "base_features": len(base_cols),
                    "token_gate_features": len(token_cols),
                }
            )
            directions, configs = evaluate_horizon(features, horizon, protocol, base_cols, token_cols, args)
            all_directions.append(directions)
            all_configs.extend(configs)

    directions_df = pd.concat(all_directions, ignore_index=True)
    rows = evaluation_rows(directions_df, args.min_assets, args.min_theme_assets, args.min_themes, args.long_short_fraction)
    summary = summarize_rows(rows)
    retention = retention_summary(summary)
    configs = pd.DataFrame(all_configs)
    split_summary = pd.DataFrame(split_rows)
    focus = retention[
        (retention["protocol"] == "purged_embargo")
        & retention["model"].str.contains("p20_", regex=True)
    ].copy()
    focus = focus[
        [
            "protocol",
            "horizon",
            "model",
            "raw_asset",
            "theme_neutral_asset",
            "neutral_retention",
            "theme_selection",
        ]
    ].sort_values(["horizon", "raw_asset"], ascending=[True, False])

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.output_prefix}_{args.universe}"
    directions_path = metrics_dir / f"{prefix}_directions.csv"
    rows_path = metrics_dir / f"{prefix}_window_rankic.csv"
    summary_path = metrics_dir / f"{prefix}_summary.csv"
    retention_path = metrics_dir / f"{prefix}_retention.csv"
    configs_path = metrics_dir / f"{prefix}_configs.csv"
    split_path = metrics_dir / f"{prefix}_split_summary.csv"
    report_path = metrics_dir / f"{prefix}_report.md"
    directions_df.to_csv(directions_path, index=False)
    rows.to_csv(rows_path, index=False)
    summary.to_csv(summary_path, index=False)
    retention.to_csv(retention_path, index=False)
    configs.to_csv(configs_path, index=False)
    split_summary.to_csv(split_path, index=False)

    report_lines = [
        "# P20 Constrained Token Gate",
        "",
        "生成日期：2026-06-03",
        "",
        "## Idea",
        "",
        "Kronos-style K-line token features are not allowed to directly predict returns.",
        "They only decide a bounded gate between two continuous K-line models:",
        "",
        "```text",
        "pred = conservative_continuous + gate(token_language) * max_gate * (aggressive_continuous - conservative_continuous)",
        "```",
        "",
        "This is a deliberate guardrail after P17 showed token-only/direct-token models fail on h20/h30.",
        "",
        "## Split Summary",
        "",
        safe_markdown_table(split_summary),
        "",
        "## Purged / Embargo Focus",
        "",
        safe_markdown_table(focus),
        "",
        "## Gate Audit",
        "",
        safe_markdown_table(configs),
        "",
        "Interpretation: research ranking output only, not investment advice.",
        "",
        f"Saved directions: `{directions_path.relative_to(PROJECT_ROOT)}`",
        f"Saved window RankIC: `{rows_path.relative_to(PROJECT_ROOT)}`",
        f"Saved summary: `{summary_path.relative_to(PROJECT_ROOT)}`",
        f"Saved retention: `{retention_path.relative_to(PROJECT_ROOT)}`",
        f"Saved configs: `{configs_path.relative_to(PROJECT_ROOT)}`",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(safe_markdown_table(focus))
    print(f"\nSaved report: {report_path}")


if __name__ == "__main__":
    main()
