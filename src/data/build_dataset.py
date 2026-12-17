"""Build train, val, and test Parquet datasets from Lichess monthly .pgn.zst dumps."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd
import yaml

from data.features import extract_game_rows
from data.stream_pgn import stream_filtered_games


def build_split(
    pgn_paths: list[Path],
    *,
    month_labels: list[str],
    output_path: Path,
    target_games: int,
    samples_per_game: int,
    min_plies: int,
    eval_clip_cp: int,
    mate_eval_cp: int,
    seed: int,
) -> Path:
    """Stream PGN files and write sampled position rows to a Parquet file."""
    rng = random.Random(seed)
    rows: list[dict] = []
    games_kept = 0

    for pgn_path, month in zip(pgn_paths, month_labels, strict=True):
        remaining = target_games - games_kept if target_games > 0 else None
        for game in stream_filtered_games(pgn_path, require_eval=True, max_games=remaining):
            game_rows = extract_game_rows(
                game,
                month=month,
                samples_per_game=samples_per_game,
                min_plies=min_plies,
                eval_clip_cp=eval_clip_cp,
                mate_eval_cp=mate_eval_cp,
                rng=rng,
            )
            if not game_rows:
                continue
            rows.extend(game_rows)
            games_kept += 1
            if games_kept % 10_000 == 0:
                print(f"[{output_path.stem}] kept {games_kept:,} games ({len(rows):,} rows)")
            if target_games > 0 and games_kept >= target_games:
                break

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    print(f"Saved {len(df):,} rows from {games_kept:,} games -> {output_path}")
    return output_path


def _resolve_pgn_path(raw_dir: Path, month: str) -> Path:
    zst = raw_dir / f"lichess_db_standard_rated_{month}.pgn.zst"
    if zst.exists():
        return zst
    pgn = raw_dir / f"lichess_db_standard_rated_{month}.pgn"
    if pgn.exists():
        return pgn
    raise FileNotFoundError(f"No PGN or PGN.ZST found for month {month} in {raw_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build train/val/test Parquet splits.")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_cfg = cfg["data"]
    feat_cfg = cfg["features"]

    train_months = data_cfg["train_months"]
    build_split(
        [_resolve_pgn_path(args.raw_dir, m) for m in train_months],
        month_labels=train_months,
        output_path=args.out_dir / "train.parquet",
        target_games=data_cfg["target_train_games"],
        samples_per_game=data_cfg["samples_per_game"],
        min_plies=data_cfg["min_plies"],
        eval_clip_cp=feat_cfg["eval_clip_cp"],
        mate_eval_cp=feat_cfg["mate_eval_cp"],
        seed=data_cfg["seed"],
    )

    val_month = data_cfg["val_month"]
    build_split(
        [_resolve_pgn_path(args.raw_dir, val_month)],
        month_labels=[val_month],
        output_path=args.out_dir / "val.parquet",
        target_games=data_cfg["target_val_games"],
        samples_per_game=data_cfg["samples_per_game"],
        min_plies=data_cfg["min_plies"],
        eval_clip_cp=feat_cfg["eval_clip_cp"],
        mate_eval_cp=feat_cfg["mate_eval_cp"],
        seed=data_cfg["seed"] + 1,
    )

    test_month = data_cfg["test_month"]
    build_split(
        [_resolve_pgn_path(args.raw_dir, test_month)],
        month_labels=[test_month],
        output_path=args.out_dir / "test.parquet",
        target_games=data_cfg["target_test_games"],
        samples_per_game=data_cfg["samples_per_game"],
        min_plies=data_cfg["min_plies"],
        eval_clip_cp=feat_cfg["eval_clip_cp"],
        mate_eval_cp=feat_cfg["mate_eval_cp"],
        seed=data_cfg["seed"] + 2,
    )


if __name__ == "__main__":
    main()
