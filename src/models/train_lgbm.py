"""Train and evaluate LightGBM M2 (all features) and M2_noclock (ablation)."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd

from data.features import FEATURE_COLUMNS_ALL, FEATURE_COLUMNS_NOCLOCK
from models.evaluate import (
    compute_metrics,
    game_bootstrap_delta,
    save_reliability_plot,
    slice_metrics,
)
from models.sanity_checks import check_clock_monotonicity, check_color_symmetry


def _build_lgbm(seed: int = 42, n_jobs: int = 4) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=n_jobs,
        verbose=-1,
    )


def train_and_evaluate_lgbm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    models_dir: Path,
    reports_dir: Path,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Train M2 and M2_noclock, compare with game-level bootstrap, and save plots."""
    y_train = train_df["result"].to_numpy()
    y_val = val_df["result"].to_numpy()
    y_test = test_df["result"].to_numpy()

    m2_noclock = _build_lgbm(seed=seed)
    m2_noclock.fit(
        train_df[FEATURE_COLUMNS_NOCLOCK],
        y_train,
        eval_set=[(val_df[FEATURE_COLUMNS_NOCLOCK], y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    m2 = _build_lgbm(seed=seed)
    m2.fit(
        train_df[FEATURE_COLUMNS_ALL],
        y_train,
        eval_set=[(val_df[FEATURE_COLUMNS_ALL], y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(m2_noclock, models_dir / "m2_noclock.joblib")
    joblib.dump(m2, models_dir / "m2.joblib")

    p_val_nc = m2_noclock.predict_proba(val_df[FEATURE_COLUMNS_NOCLOCK])
    p_val_all = m2.predict_proba(val_df[FEATURE_COLUMNS_ALL])
    p_test_nc = m2_noclock.predict_proba(test_df[FEATURE_COLUMNS_NOCLOCK])
    p_test_all = m2.predict_proba(test_df[FEATURE_COLUMNS_ALL])

    results = {
        "M2_noclock": {
            "val_log_loss": compute_metrics(y_val, p_val_nc)["log_loss"],
            "val_brier": compute_metrics(y_val, p_val_nc)["brier_score"],
            "test_log_loss": compute_metrics(y_test, p_test_nc)["log_loss"],
            "test_brier": compute_metrics(y_test, p_test_nc)["brier_score"],
            "best_iteration": int(m2_noclock.best_iteration_ or m2_noclock.n_estimators),
        },
        "M2": {
            "val_log_loss": compute_metrics(y_val, p_val_all)["log_loss"],
            "val_brier": compute_metrics(y_val, p_val_all)["brier_score"],
            "test_log_loss": compute_metrics(y_test, p_test_all)["log_loss"],
            "test_brier": compute_metrics(y_test, p_test_all)["brier_score"],
            "best_iteration": int(m2.best_iteration_ or m2.n_estimators),
        },
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_df = pd.DataFrame([{"model": k, **v} for k, v in results.items()])
    summary_df.to_csv(reports_dir / "lgbm_summary.csv", index=False)
    print("\n=== LightGBM M2 vs M2_noclock ===")
    print(summary_df.to_string(index=False))

    slices_nc = slice_metrics(test_df, p_test_nc).rename(
        columns={"log_loss": "noclock_ll", "brier_score": "noclock_brier"}
    )
    slices_all = slice_metrics(test_df, p_test_all).rename(
        columns={"log_loss": "m2_ll", "brier_score": "m2_brier"}
    )
    merged_slices = slices_nc.merge(slices_all[["slice", "m2_ll", "m2_brier"]], on="slice")
    merged_slices["ll_improvement"] = merged_slices["noclock_ll"] - merged_slices["m2_ll"]
    merged_slices.to_csv(reports_dir / "m2_vs_noclock_slices.csv", index=False)
    print("\n=== Test Slices: M2 vs M2_noclock ===")
    print(merged_slices.to_string(index=False))

    ci_all = game_bootstrap_delta(test_df, p_test_all, p_test_nc, n_boot=500, seed=seed)
    print(f"\nM2 vs M2_noclock overall log-loss delta (game bootstrap): {ci_all}")

    low_time_mask = (test_df[["white_clk", "black_clk"]].min(axis=1) < 30.0).to_numpy()
    if low_time_mask.sum() > 0:
        ci_low = game_bootstrap_delta(
            test_df.loc[low_time_mask],
            p_test_all[low_time_mask],
            p_test_nc[low_time_mask],
            n_boot=500,
            seed=seed,
        )
        print(f"M2 vs M2_noclock <30s log-loss delta (game bootstrap): {ci_low}")

    save_reliability_plot(
        test_df,
        {"M2_noclock": p_test_nc, "M2": p_test_all},
        reports_dir / "reliability_all.png",
        title="Calibration (All Test Positions)",
    )
    save_reliability_plot(
        test_df,
        {"M2_noclock": p_test_nc, "M2": p_test_all},
        reports_dir / "reliability_under_30s.png",
        max_min_clk=30.0,
        title="Calibration (<30s Slice)",
    )

    mono = check_clock_monotonicity(
        lambda d: m2.predict_proba(d[FEATURE_COLUMNS_ALL]), test_df
    )
    sym = check_color_symmetry(
        lambda d: m2.predict_proba(d[FEATURE_COLUMNS_ALL]), test_df
    )
    print(f"\nM2 sanity checks: monotonicity={mono}, symmetry={sym}")

    fi = pd.DataFrame(
        {"feature": FEATURE_COLUMNS_ALL, "importance": m2.feature_importances_}
    ).sort_values("importance", ascending=False)
    fi.to_csv(reports_dir / "m2_feature_importance.csv", index=False)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate M2 and M2_noclock.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    train_df = pd.read_parquet(args.data_dir / "train.parquet")
    val_df = pd.read_parquet(args.data_dir / "val.parquet")
    test_df = pd.read_parquet(args.data_dir / "test.parquet")

    train_and_evaluate_lgbm(
        train_df,
        val_df,
        test_df,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
    )


if __name__ == "__main__":
    main()
