"""Unit tests for evaluation metrics, sanity checks, baselines, and LightGBM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data.features import FEATURE_COLUMNS_ALL
from models.baselines import train_and_evaluate_baselines
from models.evaluate import compute_metrics, expected_score, game_bootstrap_delta, slice_metrics
from models.train_lgbm import train_and_evaluate_lgbm


def _make_synthetic_df(n_games: int = 120, plies_per_game: int = 4, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_games * plies_per_game
    game_ids = np.repeat([f"g_{i}" for i in range(n_games)], plies_per_game)

    eval_cp = rng.normal(0, 250, size=n).clip(-1500, 1500)
    white_clk = rng.uniform(2.0, 180.0, size=n)
    black_clk = rng.uniform(2.0, 180.0, size=n)
    log_time_ratio = np.log((white_clk + 1.0) / (black_clk + 1.0))

    # Latent advantage combines eval + clock
    logit = 0.004 * eval_cp + 0.6 * log_time_ratio
    p_white = 1.0 / (1.0 + np.exp(-logit))
    u = rng.uniform(size=n)
    result = np.where(u < p_white * 0.85, 2, np.where(u < p_white * 0.85 + 0.15, 1, 0))

    return pd.DataFrame(
        {
            "game_id": game_ids,
            "month": "2024-09",
            "result": result,
            "ply": rng.integers(10, 80, size=n),
            "move_number": rng.integers(5, 40, size=n),
            "side_to_move": rng.integers(0, 2, size=n),
            "eval_cp": eval_cp,
            "is_mate": np.zeros(n, dtype=int),
            "mate_distance_inv": np.zeros(n, dtype=float),
            "material_white": rng.integers(10, 39, size=n),
            "material_black": rng.integers(10, 39, size=n),
            "material_diff": rng.integers(-5, 6, size=n),
            "total_material": rng.integers(20, 78, size=n),
            "white_clk": white_clk,
            "black_clk": black_clk,
            "white_time_share": white_clk / 180.0,
            "black_time_share": black_clk / 180.0,
            "log_time_ratio": log_time_ratio,
            "base_time": np.full(n, 180.0),
            "increment": rng.choice([0.0, 2.0], size=n),
            "white_elo": rng.integers(1100, 2200, size=n),
            "black_elo": rng.integers(1100, 2200, size=n),
            "elo_diff": rng.integers(-200, 201, size=n),
            "avg_elo": rng.uniform(1150, 2150, size=n),
        }
    )


def test_metrics_and_bootstrap() -> None:
    df = _make_synthetic_df(n_games=50, plies_per_game=4)
    probs_good = np.tile([0.2, 0.2, 0.6], (len(df), 1))
    probs_bad = np.tile([0.4, 0.3, 0.3], (len(df), 1))

    assert expected_score(probs_good)[0] == np.float64(0.7)
    m = compute_metrics(df["result"].to_numpy(), probs_good)
    assert m["log_loss"] > 0 and m["brier_score"] >= 0

    slices = slice_metrics(df, probs_good)
    assert "all" in slices["slice"].values

    ci = game_bootstrap_delta(df, probs_good, probs_bad, n_boot=50)
    assert ci["ci_low_95"] <= ci["delta_mean"] <= ci["ci_high_95"]


def test_baselines_and_lgbm_end_to_end(tmp_path: Path) -> None:
    train_df = _make_synthetic_df(n_games=500, seed=1)
    val_df = _make_synthetic_df(n_games=200, seed=2)
    test_df = _make_synthetic_df(n_games=200, seed=3)

    assert len(FEATURE_COLUMNS_ALL) == 21

    base_res = train_and_evaluate_baselines(
        train_df,
        val_df,
        test_df,
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
    )
    assert base_res["M1"]["test_log_loss"] < base_res["B0"]["test_log_loss"]

    lgbm_res = train_and_evaluate_lgbm(
        train_df,
        val_df,
        test_df,
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
    )
    assert lgbm_res["M2"]["test_log_loss"] < lgbm_res["M2_noclock"]["test_log_loss"]
    assert (tmp_path / "reports" / "reliability_all.png").exists()
