"""Sanity checks: bidirectional clock monotonicity and color-swap symmetry."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from models.evaluate import expected_score


def check_clock_monotonicity(
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    df: pd.DataFrame,
    *,
    delta_sec: float = 20.0,
    max_rows: int | None = None,
    tol: float = 1e-4,
    min_pass_rate: float = 0.99,
) -> dict[str, Any]:
    """Check that adding time to White doesn't lower score AND adding to Black doesn't raise it."""
    sample = df.copy() if max_rows is None else df.head(max_rows).copy()
    base_score = expected_score(predict_fn(sample))

    # Perturb White clock (+delta_sec): expected score must not decrease
    white_plus = sample.copy()
    white_plus["white_clk"] = white_plus["white_clk"] + delta_sec
    white_plus["white_time_share"] = white_plus["white_clk"] / np.maximum(
        1.0, white_plus["base_time"]
    )
    white_plus["log_time_ratio"] = np.log(
        (white_plus["white_clk"] + 1.0) / (white_plus["black_clk"] + 1.0)
    )
    w_diff = expected_score(predict_fn(white_plus)) - base_score

    # Perturb Black clock (+delta_sec): expected score for White must not increase
    black_plus = sample.copy()
    black_plus["black_clk"] = black_plus["black_clk"] + delta_sec
    black_plus["black_time_share"] = black_plus["black_clk"] / np.maximum(
        1.0, black_plus["base_time"]
    )
    black_plus["log_time_ratio"] = np.log(
        (black_plus["white_clk"] + 1.0) / (black_plus["black_clk"] + 1.0)
    )
    b_diff = base_score - expected_score(predict_fn(black_plus))

    w_pass = float((w_diff >= -tol).mean())
    b_pass = float((b_diff >= -tol).mean())
    return {
        "n_rows": len(sample),
        "delta_sec": float(delta_sec),
        "white_mean_score_gain": float(w_diff.mean()),
        "white_pass_rate": w_pass,
        "white_max_violation": float(max(0.0, -w_diff.min())),
        "black_mean_score_drop": float(b_diff.mean()),
        "black_pass_rate": b_pass,
        "black_max_violation": float(max(0.0, -b_diff.min())),
        "passed": bool(w_pass >= min_pass_rate and b_pass >= min_pass_rate),
    }


def check_color_symmetry(
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    df: pd.DataFrame,
    *,
    max_rows: int | None = None,
    max_mean_asymmetry: float = 0.08,
) -> dict[str, Any]:
    """Swap White/Black features and check how closely predictions mirror."""
    sample = df.copy() if max_rows is None else df.head(max_rows).copy()
    orig_score = expected_score(predict_fn(sample))

    swapped = sample.copy()
    swapped["eval_cp"] = -swapped["eval_cp"]
    swapped["mate_distance_inv"] = -swapped["mate_distance_inv"]
    swapped["side_to_move"] = 1 - swapped["side_to_move"]
    swapped["material_white"], swapped["material_black"] = (
        sample["material_black"].copy(),
        sample["material_white"].copy(),
    )
    swapped["material_diff"] = -swapped["material_diff"]
    swapped["white_elo"], swapped["black_elo"] = (
        sample["black_elo"].copy(),
        sample["white_elo"].copy(),
    )
    swapped["elo_diff"] = -swapped["elo_diff"]
    swapped["white_clk"], swapped["black_clk"] = (
        sample["black_clk"].copy(),
        sample["white_clk"].copy(),
    )
    swapped["white_time_share"], swapped["black_time_share"] = (
        sample["black_time_share"].copy(),
        sample["white_time_share"].copy(),
    )
    swapped["log_time_ratio"] = -swapped["log_time_ratio"]

    swap_score = expected_score(predict_fn(swapped))
    score_asymmetry = np.abs(orig_score - (1.0 - swap_score))
    mean_asym = float(score_asymmetry.mean())
    return {
        "n_rows": len(sample),
        "mean_abs_score_asymmetry": mean_asym,
        "p95_abs_score_asymmetry": float(np.percentile(score_asymmetry, 95)),
        "passed": bool(mean_asym <= max_mean_asymmetry),
    }
