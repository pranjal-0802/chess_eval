"""Importable monotone Score+Draw LightGBM model class.

Kept in a dedicated module so pickled instances always serialize as
`models.monotone_model.MonotoneScoreDrawLGBM` instead of `__main__.*`,
ensuring `joblib.load()` works reliably from FastAPI and scripts alike.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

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


def monotone_constraints_for(feature_columns: list[str]) -> list[int]:
    """Return LightGBM monotone_constraints aligned to the given feature list."""
    return [_MONOTONE_MAP[col] for col in feature_columns]


class MonotoneScoreDrawLGBM:
    """Monotone expected-score + unconstrained draw-probability LightGBM model.

    Decomposes 3-class outcome {0: Black, 1: Draw, 2: White} into:
      - s = E[score] = P(White) + 0.5 * P(Draw), trained with LightGBM `cross_entropy`
        objective and strict monotonicity constraints on eval, Elo diff, and (if present) clocks.
      - p_draw = P(Draw), trained with unconstrained binary log loss (since draw rate
        peaks near eval=0 rather than increasing monotonically with eval).
    """

    def __init__(
        self,
        feature_columns: list[str],
        *,
        seed: int = 42,
        n_jobs: int = 4,
    ) -> None:
        self.feature_columns = list(feature_columns)
        self.seed = seed
        self.n_jobs = n_jobs
        self.score_temperature: float = 1.0
        constraints = monotone_constraints_for(self.feature_columns)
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
            monotone_constraints=constraints,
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
        cols = self.feature_columns
        s_train = y_train.astype(np.float64) / 2.0
        s_val = y_val.astype(np.float64) / 2.0
        d_train = (y_train == 1).astype(int)
        d_val = (y_val == 1).astype(int)

        self.score_model.fit(
            X_train[cols],
            s_train,
            eval_set=[(X_val[cols], s_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        self.draw_model.fit(
            X_train[cols],
            d_train,
            eval_set=[(X_val[cols], d_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        return self

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        """Predict expected score E[score] in (0, 1)."""
        raw = np.clip(self.score_model.predict(X[self.feature_columns]), 1e-4, 1.0 - 1e-4)
        if self.score_temperature != 1.0:
            logit = np.log(raw / (1.0 - raw))
            raw = 1.0 / (1.0 + np.exp(-logit / self.score_temperature))
        return np.clip(raw, 1e-4, 1.0 - 1e-4)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict valid 3-class probabilities [P(Black), P(Draw), P(White)]."""
        s = self.predict_score(X)
        p_draw_raw = self.draw_model.predict_proba(X[self.feature_columns])[:, 1]

        max_draw = 2.0 * np.minimum(s, 1.0 - s) * 0.995
        p_draw = np.clip(p_draw_raw, 1e-5, np.maximum(1e-5, max_draw))
        p_white = np.clip(s - 0.5 * p_draw, 1e-6, 1.0)
        p_black = np.clip(1.0 - s - 0.5 * p_draw, 1e-6, 1.0)

        probs = np.column_stack([p_black, p_draw, p_white])
        return probs / probs.sum(axis=1, keepdims=True)
