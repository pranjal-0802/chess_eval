"""Unit tests for evaluation metrics, bidirectional sanity checks, and model pipelines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data.features import FEATURE_COLUMNS_ALL
from models.baselines import train_and_evaluate_baselines
from models.evaluate import (
    compute_metrics,
    expected_calibration_error,
    expected_score,
    game_bootstrap_delta,
    slice_metrics,
)
from models.monotone_model import MonotoneScoreDrawLGBM
from models.sanity_checks import check_clock_monotonicity
from models.train_lgbm import train_and_evaluate_lgbm


def _make_synthetic_df(
    n_games: int = 120,
    plies_per_game: int = 4,
    seed: int = 42,
    *,
    clock_effect: float = 0.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_games * plies_per_game
    game_ids = np.repeat([f"g_{i}" for i in range(n_games)], plies_per_game)

    eval_cp = rng.normal(0, 250, size=n).clip(-1500, 1500)
    white_clk = rng.uniform(2.0, 180.0, size=n)
    black_clk = rng.uniform(2.0, 180.0, size=n)
    log_time_ratio = np.log((white_clk + 1.0) / (black_clk + 1.0))

    logit = 0.004 * eval_cp + clock_effect * log_time_ratio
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


def test_metrics_ece_and_bootstrap() -> None:
    df = _make_synthetic_df(n_games=50, plies_per_game=4)
    probs_good = np.tile([0.2, 0.2, 0.6], (len(df), 1))
    probs_bad = np.tile([0.4, 0.3, 0.3], (len(df), 1))

    assert expected_score(probs_good)[0] == np.float64(0.7)
    m = compute_metrics(df["result"].to_numpy(), probs_good)
    assert m["log_loss"] > 0 and m["brier_score"] >= 0
    assert 0.0 <= expected_calibration_error(df["result"].to_numpy(), probs_good) <= 1.0

    slices = slice_metrics(df, probs_good, time_slices_sec=[10, 30, 60], elo_bands=[1200, 1600])
    assert "all" in slices["slice"].values
    assert "elo_1200_1600" in slices["slice"].values

    ci = game_bootstrap_delta(df, probs_good, probs_bad, n_boot=50)
    assert ci["ci_low_95"] <= ci["delta_mean"] <= ci["ci_high_95"]
    assert ci["n_boot"] == 50


def test_monotone_model_null_signal_and_bidirectional_monotonicity() -> None:
    # Under clock_effect=0.0 (null), model should still be strictly monotonic and not beat noclock significantly
    train_df = _make_synthetic_df(n_games=200, seed=1, clock_effect=0.0)
    val_df = _make_synthetic_df(n_games=80, seed=2, clock_effect=0.0)
    test_df = _make_synthetic_df(n_games=80, seed=3, clock_effect=0.0)

    model = MonotoneScoreDrawLGBM(FEATURE_COLUMNS_ALL, seed=42, n_jobs=1).fit(
        train_df, train_df["result"].to_numpy(), val_df, val_df["result"].to_numpy()
    )
    probs = model.predict_proba(test_df)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert (probs > 0.0).all()

    mono = check_clock_monotonicity(model.predict_proba, test_df)
    assert mono["passed"] is True
    assert mono["white_pass_rate"] == 1.0
    assert mono["black_pass_rate"] == 1.0


def test_pipelines_produce_valid_artifacts(tmp_path: Path) -> None:
    train_df = _make_synthetic_df(n_games=200, seed=1, clock_effect=0.0)
    val_df = _make_synthetic_df(n_games=80, seed=2, clock_effect=0.0)
    test_df = _make_synthetic_df(n_games=80, seed=3, clock_effect=0.0)

    base_res = train_and_evaluate_baselines(
        train_df,
        val_df,
        test_df,
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
    )
    assert set(base_res.keys()) == {"B0", "B1", "M1"}
    assert (tmp_path / "models" / "b0.joblib").exists()

    lgbm_res = train_and_evaluate_lgbm(
        train_df,
        val_df,
        test_df,
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
    )
    assert set(lgbm_res.keys()) == {"M2_noclock", "M2"}
    assert (tmp_path / "reports" / "reliability_all.png").exists()
