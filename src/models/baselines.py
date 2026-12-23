"""Baseline models: B0 (eval-only), B1 (no-clock LR), M1 (clock-aware LR)."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data.features import FEATURE_COLUMNS_ALL, FEATURE_COLUMNS_NOCLOCK
from models.evaluate import compute_metrics, game_bootstrap_delta, load_config, slice_metrics
from models.sanity_checks import check_clock_monotonicity, check_color_symmetry

B0_COLUMNS = ["eval_cp", "is_mate", "mate_distance_inv"]


def prepare_m1_matrix(df: pd.DataFrame) -> np.ndarray:
    """Build feature matrix for M1 (linear + clock + low-time/eval interactions)."""
    base = df[FEATURE_COLUMNS_ALL].to_numpy(dtype=np.float64)
    w_low30 = (df["white_clk"].to_numpy() < 30.0).astype(np.float64)[:, None]
    b_low30 = (df["black_clk"].to_numpy() < 30.0).astype(np.float64)[:, None]
    eval_x_ratio = (df["eval_cp"].to_numpy() * df["log_time_ratio"].to_numpy())[:, None]
    return np.hstack([base, w_low30, b_low30, eval_x_ratio])


def _fit_logreg(X: np.ndarray, y: np.ndarray) -> Pipeline:
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    pipe.fit(X, y)
    return pipe


def train_and_evaluate_baselines(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    models_dir: Path,
    reports_dir: Path,
) -> dict[str, dict[str, float]]:
    """Train B0, B1, M1 on train_df and evaluate on val_df and test_df."""
    y_train = train_df["result"].to_numpy()
    y_val = val_df["result"].to_numpy()
    y_test = test_df["result"].to_numpy()

    b0 = _fit_logreg(train_df[B0_COLUMNS].to_numpy(dtype=np.float64), y_train)
    b1 = _fit_logreg(train_df[FEATURE_COLUMNS_NOCLOCK].to_numpy(dtype=np.float64), y_train)
    m1 = _fit_logreg(prepare_m1_matrix(train_df), y_train)

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(b0, models_dir / "b0.joblib")
    joblib.dump(b1, models_dir / "b1.joblib")
    joblib.dump(m1, models_dir / "m1.joblib")

    preds_val = {
        "B0": b0.predict_proba(val_df[B0_COLUMNS].to_numpy(dtype=np.float64)),
        "B1": b1.predict_proba(val_df[FEATURE_COLUMNS_NOCLOCK].to_numpy(dtype=np.float64)),
        "M1": m1.predict_proba(prepare_m1_matrix(val_df)),
    }
    preds_test = {
        "B0": b0.predict_proba(test_df[B0_COLUMNS].to_numpy(dtype=np.float64)),
        "B1": b1.predict_proba(test_df[FEATURE_COLUMNS_NOCLOCK].to_numpy(dtype=np.float64)),
        "M1": m1.predict_proba(prepare_m1_matrix(test_df)),
    }

    summary_rows = []
    results: dict[str, dict[str, float]] = {}
    for name in ("B0", "B1", "M1"):
        vm = compute_metrics(y_val, preds_val[name])
        tm = compute_metrics(y_test, preds_test[name])
        results[name] = {
            "val_log_loss": vm["log_loss"],
            "val_brier": vm["brier_score"],
            "test_log_loss": tm["log_loss"],
            "test_brier": tm["brier_score"],
        }
        summary_rows.append({"model": name, **results[name]})

    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(reports_dir / "baselines_summary.csv", index=False)
    print("\n=== Baselines Summary ===")
    print(summary_df.to_string(index=False))

    cfg_path = Path("configs/config.yaml")
    eval_cfg = load_config(cfg_path).get("evaluation", {}) if cfg_path.exists() else {}
    t_slices = eval_cfg.get("time_slices_sec", [10, 30, 60])
    e_bands = eval_cfg.get("elo_bands", [1200, 1600, 2000])
    n_boot = int(eval_cfg.get("bootstrap_resamples", 1000))

    m1_slices = slice_metrics(
        test_df, preds_test["M1"], time_slices_sec=t_slices, elo_bands=e_bands
    )
    m1_slices.to_csv(reports_dir / "m1_test_slices.csv", index=False)

    ci = game_bootstrap_delta(test_df, preds_test["M1"], preds_test["B1"], n_boot=n_boot)
    print(f"\nM1 vs B1 test log-loss delta (game bootstrap): {ci}")

    mono = check_clock_monotonicity(lambda d: m1.predict_proba(prepare_m1_matrix(d)), test_df)
    sym = check_color_symmetry(lambda d: m1.predict_proba(prepare_m1_matrix(d)), test_df)
    print(f"M1 sanity checks: monotonicity={mono}, symmetry={sym}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate B0, B1, M1 baselines.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    train_df = pd.read_parquet(args.data_dir / "train.parquet")
    val_df = pd.read_parquet(args.data_dir / "val.parquet")
    test_df = pd.read_parquet(args.data_dir / "test.parquet")

    train_and_evaluate_baselines(
        train_df,
        val_df,
        test_df,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
    )


if __name__ == "__main__":
    main()
