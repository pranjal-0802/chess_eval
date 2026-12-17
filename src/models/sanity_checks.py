"""Sanity checks: clock monotonicity and color-swap symmetry."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from models.evaluate import expected_score


def check_clock_monotonicity(
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    df: pd.DataFrame,
    *,
    delta_sec: float = 20.0,
    max_rows: int = 5000,
    tol: float = 1e-4,
) -> dict[str, float]:
    """Check that adding time to White's clock does not lower White's expected score."""
    sample = df.head(max_rows).copy()
    base_probs = predict_fn(sample)
    base_score = expected_score(base_probs)

    perturbed = sample.copy()
    perturbed["white_clk"] = perturbed["white_clk"] + delta_sec
    perturbed["white_time_share"] = perturbed["white_clk"] / np.maximum(1.0, perturbed["base_time"])
    perturbed["log_time_ratio"] = np.log(
        (perturbed["white_clk"] + 1.0) / (perturbed["black_clk"] + 1.0)
    )

    new_probs = predict_fn(perturbed)
    new_score = expected_score(new_probs)
    diff = new_score - base_score

    return {
        "delta_sec": float(delta_sec),
        "mean_score_gain": float(diff.mean()),
        "monotonicity_pass_rate": float((diff >= -tol).mean()),
        "max_violation": float(max(0.0, -diff.min())),
    }


def check_color_symmetry(
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    df: pd.DataFrame,
    *,
    max_rows: int = 5000,
) -> dict[str, float]:
    """Swap White/Black features and check how closely predictions mirror."""
    sample = df.head(max_rows).copy()
    orig_probs = predict_fn(sample)
    orig_score = expected_score(orig_probs)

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

    swap_probs = predict_fn(swapped)
    swap_score = expected_score(swap_probs)

    # Expected: orig P(W) ~ swap P(B), orig score ~ 1 - swap score
    score_asymmetry = np.abs(orig_score - (1.0 - swap_score))
    return {
        "mean_abs_score_asymmetry": float(score_asymmetry.mean()),
        "p95_abs_score_asymmetry": float(np.percentile(score_asymmetry, 95)),
    }
