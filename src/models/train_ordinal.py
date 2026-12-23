"""Monotone Score+Draw LightGBM model for guaranteed clock & eval monotonicity.

Decomposes 3-class outcome {0: Black, 1: Draw, 2: White} into:
  - s = E[score] = P(White) + 0.5 * P(Draw), trained with LightGBM `cross_entropy`
    objective and strict monotonicity constraints on eval, clocks, and Elo diff.
  - p_draw = P(Draw), trained with unconstrained binary log loss (since draw
    probability peaks near eval=0 rather than increasing monotonically with eval).

Exact valid 3-class probabilities are reconstructed with:
  - P(Draw)  = clip(p_draw, eps, 2 * min(s, 1 - s) * (1 - eps))
  - P(White) = s - 0.5 * P(Draw)
  - P(Black) = 1 - s - 0.5 * P(Draw)

By construction:
  1. P(W) + P(D) + P(B) = 1 with all probabilities strictly positive (no draw-clip blowups).
  2. expected_score = P(W) + 0.5 * P(D) = s, strictly monotonic in white_clk, black_clk, eval_cp.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from data.features import FEATURE_COLUMNS_ALL
from models.evaluate import (
    compute_metrics,
    game_bootstrap_delta,
    save_reliability_plot,
    slice_metrics,
)
from models.sanity_checks import check_clock_monotonicity, check_color_symmetry

_MONOTONE_MAP = {
    "eval_cp": 1,
    "is_mate": 0,
    "mate_distance_inv": 1,
    "side_to_move": 0,
    "ply": 0,
    "move_number": 0,
    "material_white": 0,
    "material_black": 0,
    "material_diff": 0,
    "total_material": 0,
    "white_elo": 0,
    "black_elo": 0,
    "elo_diff": 1,
    "avg_elo": 0,
    "white_clk": 1,
    "black_clk": -1,
    "white_time_share": 1,
    "black_time_share": -1,
    "log_time_ratio": 1,
    "base_time": 0,
    "increment": 0,
}

MONOTONE_CONSTRAINTS = [_MONOTONE_MAP[col] for col in FEATURE_COLUMNS_ALL]


class MonotoneScoreDrawLGBM:
    """Monotone expected-score + unconstrained draw-probability LightGBM model."""

    def __init__(self, *, seed: int = 42, n_jobs: int = 4) -> None:
        self.seed = seed
        self.n_jobs = n_jobs
        self.score_model = lgb.LGBMRegressor(
            objective="cross_entropy",
            n_estimators=2000,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=60,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=1.0,
            monotone_constraints=MONOTONE_CONSTRAINTS,
            random_state=seed,
            n_jobs=n_jobs,
            verbose=-1,
        )
        self.draw_model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=2000,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=80,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=1.0,
            random_state=seed + 100,
            n_jobs=n_jobs,
            verbose=-1,
        )

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
    ) -> MonotoneScoreDrawLGBM:
        s_train = y_train.astype(np.float64) / 2.0
        s_val = y_val.astype(np.float64) / 2.0
        d_train = (y_train == 1).astype(int)
        d_val = (y_val == 1).astype(int)

        self.score_model.fit(
            X_train,
            s_train,
            eval_set=[(X_val, s_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        self.draw_model.fit(
            X_train,
            d_train,
            eval_set=[(X_val, d_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        s = np.clip(self.score_model.predict(X), 1e-4, 1.0 - 1e-4)
        p_draw_raw = self.draw_model.predict_proba(X)[:, 1]

        # Clamp P(Draw) strictly inside feasible triangle [0, 2 * min(s, 1-s)]
        max_draw = 2.0 * np.minimum(s, 1.0 - s) * 0.995
        p_draw = np.clip(p_draw_raw, 1e-5, np.maximum(1e-5, max_draw))
        p_white = np.clip(s - 0.5 * p_draw, 1e-6, 1.0)
        p_black = np.clip(1.0 - s - 0.5 * p_draw, 1e-6, 1.0)

        probs = np.column_stack([p_black, p_draw, p_white])
        return probs / probs.sum(axis=1, keepdims=True)


# Backwards alias if imported as MonotoneOrdinalLGBM
MonotoneOrdinalLGBM = MonotoneScoreDrawLGBM


def train_and_evaluate_monotone(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    models_dir: Path,
    reports_dir: Path,
    seed: int = 42,
    n_jobs: int = 4,
) -> dict[str, dict[str, float]]:
    """Train monotone Score+Draw LightGBM and compare against M2."""
    y_train = train_df["result"].to_numpy()
    y_val = val_df["result"].to_numpy()
    y_test = test_df["result"].to_numpy()

    X_train = train_df[FEATURE_COLUMNS_ALL]
    X_val = val_df[FEATURE_COLUMNS_ALL]
    X_test = test_df[FEATURE_COLUMNS_ALL]

    model = MonotoneScoreDrawLGBM(seed=seed, n_jobs=n_jobs)
    model.fit(X_train, y_train, X_val, y_val)

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, models_dir / "m2_monotone.joblib")

    p_val = model.predict_proba(X_val)
    p_test = model.predict_proba(X_test)

    results = {
        "M2_monotone": {
            "val_log_loss": compute_metrics(y_val, p_val)["log_loss"],
            "val_brier": compute_metrics(y_val, p_val)["brier_score"],
            "test_log_loss": compute_metrics(y_test, p_test)["log_loss"],
            "test_brier": compute_metrics(y_test, p_test)["brier_score"],
            "best_iter_score": int(model.score_model.best_iteration_ or 0),
            "best_iter_draw": int(model.draw_model.best_iteration_ or 0),
        }
    }

    print("\n=== Monotone Score+Draw LightGBM (M2_monotone) ===")
    summary_df = pd.DataFrame([{"model": k, **v} for k, v in results.items()])
    print(summary_df.to_string(index=False))

    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(reports_dir / "m2_monotone_summary.csv", index=False)

    slices = slice_metrics(test_df, p_test)
    slices.to_csv(reports_dir / "m2_monotone_test_slices.csv", index=False)
    print("\n=== M2_monotone Test Slices ===")
    print(slices.to_string(index=False))

    mono = check_clock_monotonicity(
        lambda d: model.predict_proba(d[FEATURE_COLUMNS_ALL]), test_df
    )
    sym = check_color_symmetry(
        lambda d: model.predict_proba(d[FEATURE_COLUMNS_ALL]), test_df
    )
    print(f"\nM2_monotone sanity checks: monotonicity={mono}, symmetry={sym}")

    m2_path = models_dir / "m2.joblib"
    if m2_path.exists():
        m2 = joblib.load(m2_path)
        p_test_m2 = m2.predict_proba(X_test)
        ci = game_bootstrap_delta(test_df, p_test, p_test_m2, n_boot=500, seed=seed)
        print(f"M2_monotone vs M2 test log-loss delta (game bootstrap): {ci}")
        save_reliability_plot(
            test_df,
            {"M2 (unconstrained)": p_test_m2, "M2_monotone (Score+Draw)": p_test},
            reports_dir / "reliability_monotone_compare_all.png",
            title="Calibration: M2 vs M2_monotone (All)",
        )
        save_reliability_plot(
            test_df,
            {"M2 (unconstrained)": p_test_m2, "M2_monotone (Score+Draw)": p_test},
            reports_dir / "reliability_monotone_compare_under_30s.png",
            max_min_clk=30.0,
            title="Calibration: M2 vs M2_monotone (<30s)",
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train monotone Score+Draw LightGBM.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--n-jobs", type=int, default=4)
    args = parser.parse_args()

    train_df = pd.read_parquet(args.data_dir / "train.parquet")
    val_df = pd.read_parquet(args.data_dir / "val.parquet")
    test_df = pd.read_parquet(args.data_dir / "test.parquet")

    train_and_evaluate_monotone(
        train_df,
        val_df,
        test_df,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        n_jobs=args.n_jobs,
    )


if __name__ == "__main__":
    main()
