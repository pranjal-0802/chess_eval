"""Evaluate learning curve: log loss vs number of training games."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from data.features import FEATURE_COLUMNS_ALL
from models.evaluate import compute_metrics
from models.monotone_model import MonotoneScoreDrawLGBM

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot M2_ordinal learning curve by game count.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("reports/learning_curve.png"))
    parser.add_argument("--n-jobs", type=int, default=4)
    args = parser.parse_args()

    train_df = pd.read_parquet(args.data_dir / "train.parquet")
    val_df = pd.read_parquet(args.data_dir / "val.parquet")
    test_df = pd.read_parquet(args.data_dir / "test.parquet")

    game_ids = np.array(train_df["game_id"].unique(), dtype=object)
    rng = np.random.default_rng(42)
    rng.shuffle(game_ids)

    fractions = [0.15, 0.30, 0.50, 0.75, 1.0]
    counts = sorted({max(1000, int(len(game_ids) * f)) for f in fractions})

    rows = []
    X_val = val_df[FEATURE_COLUMNS_ALL]
    y_val = val_df["result"].to_numpy()
    X_test = test_df[FEATURE_COLUMNS_ALL]
    y_test = test_df["result"].to_numpy()

    for n_games in counts:
        subset_ids = set(game_ids[:n_games])
        sub = train_df[train_df["game_id"].isin(subset_ids)]
        model = MonotoneScoreDrawLGBM(FEATURE_COLUMNS_ALL, seed=42, n_jobs=args.n_jobs)
        model.fit(sub[FEATURE_COLUMNS_ALL], sub["result"].to_numpy(), X_val, y_val)
        p_test = model.predict_proba(X_test)
        m = compute_metrics(y_test, p_test)
        rows.append(
            {
                "n_games": n_games,
                "n_rows": len(sub),
                "test_log_loss": m["log_loss"],
                "test_brier": m["brier_score"],
            }
        )
        print(f"n_games={n_games:,} ({len(sub):,} rows) -> test_ll={m['log_loss']:.5f}, brier={m['brier_score']:.5f}")

    lc_df = pd.DataFrame(rows)
    lc_df.to_csv(args.out.with_suffix(".csv"), index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(lc_df["n_games"], lc_df["test_log_loss"], marker="o", linewidth=2)
    ax.set_xlabel("Training games")
    ax.set_ylabel("Test 3-class log loss")
    ax.set_title("M2_ordinal Learning Curve")
    ax.grid(alpha=0.3)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
