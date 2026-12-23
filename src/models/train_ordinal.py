"""Train & ablate the shipped monotone Score+Draw LightGBM model (with vs without clock)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from data.features import FEATURE_COLUMNS_ALL, FEATURE_COLUMNS_NOCLOCK
from models.evaluate import (
    compute_metrics,
    game_bootstrap_delta,
    load_config,
    save_reliability_plot,
    slice_metrics,
)
from models.monotone_model import MonotoneScoreDrawLGBM
from models.sanity_checks import check_clock_monotonicity, check_color_symmetry


def _fit_score_temperature(
    model: MonotoneScoreDrawLGBM,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> float:
    """Tune temperature on validation expected-score log loss; keep 1.0 if no gain."""
    model.score_temperature = 1.0
    base_ll = compute_metrics(y_val, model.predict_proba(X_val))["log_loss"]

    def obj(temp: float) -> float:
        model.score_temperature = float(temp)
        return compute_metrics(y_val, model.predict_proba(X_val))["log_loss"]

    res = minimize_scalar(obj, bounds=(0.5, 2.0), method="bounded")
    if res.success and float(res.fun) < base_ll - 1e-5:
        model.score_temperature = float(res.x)
    else:
        model.score_temperature = 1.0
    return model.score_temperature


def train_and_evaluate_monotone_ablation(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    models_dir: Path,
    reports_dir: Path,
    config_path: Path = Path("configs/config.yaml"),
    seed: int = 42,
    n_jobs: int = 4,
    strict_sanity: bool = False,
) -> dict[str, dict]:
    """Train M2_monotone (clock) and M2_monotone_noclock (no clock) and compare rigorously."""
    cfg = load_config(config_path) if config_path.exists() else {}
    eval_cfg = cfg.get("evaluation", {})
    time_slices = eval_cfg.get("time_slices_sec", [10, 30, 60])
    elo_bands = eval_cfg.get("elo_bands", [1200, 1600, 2000])
    n_boot = int(eval_cfg.get("bootstrap_resamples", 1000))

    y_train = train_df["result"].to_numpy()
    y_val = val_df["result"].to_numpy()
    y_test = test_df["result"].to_numpy()

    model_noclock = MonotoneScoreDrawLGBM(FEATURE_COLUMNS_NOCLOCK, seed=seed, n_jobs=n_jobs)
    model_noclock.fit(train_df, y_train, val_df, y_val)
    temp_nc = _fit_score_temperature(model_noclock, val_df, y_val)

    model_clock = MonotoneScoreDrawLGBM(FEATURE_COLUMNS_ALL, seed=seed, n_jobs=n_jobs)
    model_clock.fit(train_df, y_train, val_df, y_val)
    temp_clk = _fit_score_temperature(model_clock, val_df, y_val)

    # Assert module name is importable (never __main__)
    assert type(model_clock).__module__ == "models.monotone_model"
    assert type(model_noclock).__module__ == "models.monotone_model"

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_noclock, models_dir / "m2_monotone_noclock.joblib")
    joblib.dump(model_clock, models_dir / "m2_monotone.joblib")

    p_val_nc = model_noclock.predict_proba(val_df)
    p_val_clk = model_clock.predict_proba(val_df)
    p_test_nc = model_noclock.predict_proba(test_df)
    p_test_clk = model_clock.predict_proba(test_df)

    vm_nc = compute_metrics(y_val, p_val_nc)
    tm_nc = compute_metrics(y_test, p_test_nc)
    vm_clk = compute_metrics(y_val, p_val_clk)
    tm_clk = compute_metrics(y_test, p_test_clk)

    summary_rows = [
        {
            "model": "M2_monotone_noclock",
            "val_log_loss": vm_nc["log_loss"],
            "val_brier": vm_nc["brier_score"],
            "val_ece": vm_nc["ece"],
            "test_log_loss": tm_nc["log_loss"],
            "test_brier": tm_nc["brier_score"],
            "test_ece": tm_nc["ece"],
            "temperature": temp_nc,
            "best_iter_score": int(model_noclock.score_model.best_iteration_ or 0),
            "best_iter_draw": int(model_noclock.draw_model.best_iteration_ or 0),
        },
        {
            "model": "M2_monotone",
            "val_log_loss": vm_clk["log_loss"],
            "val_brier": vm_clk["brier_score"],
            "val_ece": vm_clk["ece"],
            "test_log_loss": tm_clk["log_loss"],
            "test_brier": tm_clk["brier_score"],
            "test_ece": tm_clk["ece"],
            "temperature": temp_clk,
            "best_iter_score": int(model_clock.score_model.best_iteration_ or 0),
            "best_iter_draw": int(model_clock.draw_model.best_iteration_ or 0),
        },
    ]

    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(reports_dir / "m2_monotone_ablation.csv", index=False)
    print("\n=== Shipped Model Ablation: M2_monotone vs M2_monotone_noclock ===")
    print(summary_df.to_string(index=False))

    slices_nc = slice_metrics(
        test_df, p_test_nc, time_slices_sec=time_slices, elo_bands=elo_bands
    ).rename(
        columns={"log_loss": "noclock_ll", "brier_score": "noclock_brier", "ece": "noclock_ece"}
    )
    slices_clk = slice_metrics(
        test_df, p_test_clk, time_slices_sec=time_slices, elo_bands=elo_bands
    ).rename(
        columns={"log_loss": "clock_ll", "brier_score": "clock_brier", "ece": "clock_ece"}
    )
    merged = slices_nc.merge(
        slices_clk[["slice", "clock_ll", "clock_brier", "clock_ece"]], on="slice"
    )
    merged["ll_improvement"] = merged["noclock_ll"] - merged["clock_ll"]
    merged.to_csv(reports_dir / "m2_monotone_vs_noclock_slices.csv", index=False)
    print("\n=== Test Slices: M2_monotone vs M2_monotone_noclock ===")
    print(merged.to_string(index=False))

    ci_all = game_bootstrap_delta(test_df, p_test_clk, p_test_nc, n_boot=n_boot, seed=seed)
    low30_mask = (np.minimum(test_df["white_clk"], test_df["black_clk"]) < 30.0).to_numpy()
    ci_low30 = (
        game_bootstrap_delta(
            test_df.loc[low30_mask],
            p_test_clk[low30_mask],
            p_test_nc[low30_mask],
            n_boot=n_boot,
            seed=seed,
        )
        if low30_mask.sum() > 0
        else None
    )
    low10_mask = (np.minimum(test_df["white_clk"], test_df["black_clk"]) < 10.0).to_numpy()
    ci_low10 = (
        game_bootstrap_delta(
            test_df.loc[low10_mask],
            p_test_clk[low10_mask],
            p_test_nc[low10_mask],
            n_boot=n_boot,
            seed=seed,
        )
        if low10_mask.sum() > 0
        else None
    )

    mono = check_clock_monotonicity(model_clock.predict_proba, test_df)
    sym = check_color_symmetry(model_clock.predict_proba, test_df)

    diagnostics = {
        "bootstrap_all": ci_all,
        "bootstrap_under_30s": ci_low30,
        "bootstrap_under_10s": ci_low10,
        "monotonicity": mono,
        "symmetry": sym,
    }
    (reports_dir / "m2_monotone_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2), encoding="utf-8"
    )
    print(f"\nDiagnostics:\n{json.dumps(diagnostics, indent=2)}")

    save_reliability_plot(
        test_df,
        {"No-clock (M2_monotone_noclock)": p_test_nc, "Clock-aware (M2_monotone)": p_test_clk},
        reports_dir / "reliability_monotone_all.png",
        title="Calibration: Clock-Aware vs No-Clock (All Test Positions)",
    )
    save_reliability_plot(
        test_df,
        {"No-clock (M2_monotone_noclock)": p_test_nc, "Clock-aware (M2_monotone)": p_test_clk},
        reports_dir / "reliability_monotone_under_30s.png",
        max_min_clk=30.0,
        title="Calibration: Clock-Aware vs No-Clock (<30s Slice)",
    )

    if strict_sanity and (not mono["passed"] or not sym["passed"]):
        raise RuntimeError(f"Sanity checks failed: monotonicity={mono}, symmetry={sym}")

    return {"M2_monotone_noclock": tm_nc, "M2_monotone": tm_clk, "diagnostics": diagnostics}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train M2_monotone and M2_monotone_noclock.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--strict-sanity", action="store_true")
    args = parser.parse_args()

    train_df = pd.read_parquet(args.data_dir / "train.parquet")
    val_df = pd.read_parquet(args.data_dir / "val.parquet")
    test_df = pd.read_parquet(args.data_dir / "test.parquet")

    train_and_evaluate_monotone_ablation(
        train_df,
        val_df,
        test_df,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        config_path=args.config,
        n_jobs=args.n_jobs,
        strict_sanity=args.strict_sanity,
    )


if __name__ == "__main__":
    main()
