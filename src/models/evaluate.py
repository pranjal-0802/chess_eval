"""Evaluation metrics, slice analysis, game-level bootstrap CIs, and calibration plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def expected_score(probs: np.ndarray) -> np.ndarray:
    """Compute White's expected score: P(White) + 0.5 * P(Draw) from [P(B), P(D), P(W)]."""
    return probs[:, 2] + 0.5 * probs[:, 1]


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Compute 3-class log loss and Brier score on expected score."""
    probs_clipped = np.clip(probs, 1e-15, 1.0 - 1e-15)
    probs_clipped = probs_clipped / probs_clipped.sum(axis=1, keepdims=True)
    ll = float(log_loss(y_true, probs_clipped, labels=[0, 1, 2]))

    actual_score = y_true.astype(np.float64) / 2.0
    pred_score = expected_score(probs_clipped)
    brier = float(np.mean((pred_score - actual_score) ** 2))
    return {"log_loss": ll, "brier_score": brier, "n_rows": int(len(y_true))}


def slice_metrics(df: pd.DataFrame, probs: np.ndarray) -> pd.DataFrame:
    """Compute metrics overall and across time, Elo, and increment slices."""
    y_true = df["result"].to_numpy()
    min_clk = np.minimum(df["white_clk"].to_numpy(), df["black_clk"].to_numpy())
    avg_elo = df["avg_elo"].to_numpy()
    inc = df["increment"].to_numpy()

    slices: list[tuple[str, np.ndarray]] = [
        ("all", np.ones(len(df), dtype=bool)),
        ("clk_<10s", min_clk < 10.0),
        ("clk_10_30s", (min_clk >= 10.0) & (min_clk < 30.0)),
        ("clk_30_60s", (min_clk >= 30.0) & (min_clk < 60.0)),
        ("clk_>60s", min_clk >= 60.0),
        ("elo_<1200", avg_elo < 1200.0),
        ("elo_1200_1600", (avg_elo >= 1200.0) & (avg_elo < 1600.0)),
        ("elo_1600_2000", (avg_elo >= 1600.0) & (avg_elo < 2000.0)),
        ("elo_>2000", avg_elo >= 2000.0),
        ("no_increment", inc == 0.0),
        ("with_increment", inc > 0.0),
    ]

    rows = []
    for name, mask in slices:
        if mask.sum() == 0:
            continue
        m = compute_metrics(y_true[mask], probs[mask])
        m["slice"] = name
        rows.append(m)
    return pd.DataFrame(rows)[["slice", "n_rows", "log_loss", "brier_score"]]


def game_bootstrap_delta(
    df: pd.DataFrame,
    probs_model: np.ndarray,
    probs_baseline: np.ndarray,
    *,
    n_boot: int = 500,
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
