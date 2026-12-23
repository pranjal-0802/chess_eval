"""Evaluation metrics, slice analysis, ECE calibration, bootstrap CIs, and plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import log_loss

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_config(config_path: Path = Path("configs/config.yaml")) -> dict[str, Any]:
    """Load YAML project config."""
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def expected_score(probs: np.ndarray) -> np.ndarray:
    """Compute White's expected score: P(White) + 0.5 * P(Draw) from [P(B), P(D), P(W)]."""
    return probs[:, 2] + 0.5 * probs[:, 1]


def expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Compute ECE of predicted expected score vs observed score across equal-width bins."""
    pred = expected_score(probs)
    actual = y_true.astype(np.float64) / 2.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(pred, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        if mask.sum() > 0:
            ece += (mask.sum() / n) * abs(float(pred[mask].mean() - actual[mask].mean()))
    return float(ece)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Compute 3-class log loss, Brier score on expected score, and ECE."""
    probs_clipped = np.clip(probs, 1e-15, 1.0 - 1e-15)
    probs_clipped = probs_clipped / probs_clipped.sum(axis=1, keepdims=True)
    ll = float(log_loss(y_true, probs_clipped, labels=[0, 1, 2]))

    actual_score = y_true.astype(np.float64) / 2.0
    pred_score = expected_score(probs_clipped)
    brier = float(np.mean((pred_score - actual_score) ** 2))
    ece = expected_calibration_error(y_true, probs_clipped)
    return {"log_loss": ll, "brier_score": brier, "ece": ece, "n_rows": len(y_true)}


def slice_metrics(
    df: pd.DataFrame,
    probs: np.ndarray,
    *,
    time_slices_sec: list[float] | None = None,
    elo_bands: list[float] | None = None,
) -> pd.DataFrame:
    """Compute metrics overall and across configured time, Elo, and increment slices."""
    t_bounds = sorted(time_slices_sec) if time_slices_sec else [10.0, 30.0, 60.0]
    e_bounds = sorted(elo_bands) if elo_bands else [1200.0, 1600.0, 2000.0]

    y_true = df["result"].to_numpy()
    min_clk = np.minimum(df["white_clk"].to_numpy(), df["black_clk"].to_numpy())
    avg_elo = df["avg_elo"].to_numpy()
    inc = df["increment"].to_numpy()

    slices: list[tuple[str, np.ndarray]] = [("all", np.ones(len(df), dtype=bool))]

    prev_t = None
    for bound in t_bounds:
        label = f"clk_<{int(bound)}s" if prev_t is None else f"clk_{int(prev_t)}_{int(bound)}s"
        mask = (min_clk < bound) if prev_t is None else ((min_clk >= prev_t) & (min_clk < bound))
        slices.append((label, mask))
        prev_t = bound
    slices.append((f"clk_>{int(prev_t)}s", min_clk >= prev_t))

    prev_e = None
    for bound in e_bounds:
        label = f"elo_<{int(bound)}" if prev_e is None else f"elo_{int(prev_e)}_{int(bound)}"
        mask = (avg_elo < bound) if prev_e is None else ((avg_elo >= prev_e) & (avg_elo < bound))
        slices.append((label, mask))
        prev_e = bound
    slices.append((f"elo_>{int(prev_e)}", avg_elo >= prev_e))

    slices.append(("no_increment", inc == 0.0))
    slices.append(("with_increment", inc > 0.0))

    rows = []
    for name, mask in slices:
        if mask.sum() == 0:
            continue
        m = compute_metrics(y_true[mask], probs[mask])
        m["slice"] = name
        rows.append(m)
    return pd.DataFrame(rows)[["slice", "n_rows", "log_loss", "brier_score", "ece"]]


def game_bootstrap_delta(
    df: pd.DataFrame,
    probs_model: np.ndarray,
    probs_baseline: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap by game_id to estimate 95% CI on log_loss(model) - log_loss(baseline)."""
    rng = np.random.default_rng(seed)
    y_true = df["result"].to_numpy()

    p_m = np.clip(probs_model, 1e-15, 1.0)
    p_m = p_m / p_m.sum(axis=1, keepdims=True)
    p_b = np.clip(probs_baseline, 1e-15, 1.0)
    p_b = p_b / p_b.sum(axis=1, keepdims=True)

    row_idx = np.arange(len(df))
    loss_m = -np.log(p_m[row_idx, y_true])
    loss_b = -np.log(p_b[row_idx, y_true])
    diff_per_row = loss_m - loss_b

    game_df = pd.DataFrame({"game_id": df["game_id"].to_numpy(), "diff": diff_per_row})
    grouped = game_df.groupby("game_id", sort=False)["diff"].agg(["sum", "count"])
    sums = grouped["sum"].to_numpy()
    counts = grouped["count"].to_numpy()
    n_games = len(sums)

    deltas = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n_games, size=n_games)
        deltas[i] = sums[idx].sum() / counts[idx].sum()

    return {
        "delta_mean": float(deltas.mean()),
        "ci_low_95": float(np.percentile(deltas, 2.5)),
        "ci_high_95": float(np.percentile(deltas, 97.5)),
        "n_games": int(n_games),
        "n_boot": int(n_boot),
    }


def save_reliability_plot(
    df: pd.DataFrame,
    probs_dict: dict[str, np.ndarray],
    out_path: Path,
    *,
    max_min_clk: float | None = None,
    title: str = "Expected Score Reliability",
    n_bins: int = 10,
) -> None:
    """Plot calibration curve of expected_score vs actual_score."""
    mask = np.ones(len(df), dtype=bool)
    if max_min_clk is not None:
        min_clk = np.minimum(df["white_clk"].to_numpy(), df["black_clk"].to_numpy())
        mask = min_clk < max_min_clk

    if mask.sum() == 0:
        return

    actual = df["result"].to_numpy()[mask].astype(np.float64) / 2.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")

    for name, probs in probs_dict.items():
        pred = expected_score(probs)[mask]
        bin_ids = np.clip(np.digitize(pred, bins) - 1, 0, n_bins - 1)
        xs, ys = [], []
        for b in range(n_bins):
            b_mask = bin_ids == b
            if b_mask.sum() >= 20:
                xs.append(pred[b_mask].mean())
                ys.append(actual[b_mask].mean())
        ax.plot(xs, ys, marker="o", label=name)

    ax.set_xlabel("Predicted expected score")
    ax.set_ylabel("Observed score")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
