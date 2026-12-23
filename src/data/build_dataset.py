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
    reservoir_scan_games: int = 0,
) -> Path:
    """Stream PGN files and write sampled position rows to a Parquet file.

    When scanning a local file with `reservoir_scan_games > target_games`, uses
    uniform reservoir sampling across the scanned games instead of taking only
    the chronological prefix of the month.
    """
    rng = random.Random(seed)
    selected_game_rows: list[list[dict]] = []
    seen_qualifying = 0

    for pgn_path, month in zip(pgn_paths, month_labels, strict=True):
        gen = stream_filtered_games(pgn_path, require_eval=True, max_games=None)
        try:
            for game in gen:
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
                seen_qualifying += 1
                if target_games <= 0 or len(selected_game_rows) < target_games:
                    selected_game_rows.append(game_rows)
                elif reservoir_scan_games > target_games:
                    j = rng.randint(0, seen_qualifying - 1)
                    if j < target_games:
                        selected_game_rows[j] = game_rows
                if seen_qualifying % 5_000 == 0:
                    print(
                        f"[{output_path.stem}] seen {seen_qualifying:,} qualifying games "
                        f"(keeping {len(selected_game_rows):,})"
                    )
                if target_games > 0 and seen_qualifying >= max(target_games, reservoir_scan_games):
                    break
        finally:
            gen.close()

    rows = [row for game_rows in selected_game_rows for row in game_rows]
    games_kept = len(selected_game_rows)
    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    print(f"Saved {len(df):,} rows from {games_kept:,} games -> {output_path}")
    return output_path


def _resolve_pgn_source(raw_dir: Path, month: str, *, stream_remote: bool = False) -> str | Path:
    zst = raw_dir / f"lichess_db_standard_rated_{month}.pgn.zst"
    if zst.exists():
        return zst
    pgn = raw_dir / f"lichess_db_standard_rated_{month}.pgn"
    if pgn.exists():
        return pgn
    if stream_remote:
        return f"https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"
    raise FileNotFoundError(f"No PGN or PGN.ZST found for month {month} in {raw_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build train/val/test Parquet splits.")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--stream-remote",
        action="store_true",
        help="Stream .pgn.zst directly from database.lichess.org if not in --raw-dir.",
    )
    parser.add_argument("--train-games", type=int, default=None, help="Override target_train_games")
    parser.add_argument("--val-games", type=int, default=None, help="Override target_val_games")
    parser.add_argument("--test-games", type=int, default=None, help="Override target_test_games")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_cfg = cfg["data"]
    feat_cfg = cfg["features"]

    train_months = data_cfg["train_months"]
    build_split(
        [_resolve_pgn_source(args.raw_dir, m, stream_remote=args.stream_remote) for m in train_months],
        month_labels=train_months,
        output_path=args.out_dir / "train.parquet",
        target_games=args.train_games or data_cfg["target_train_games"],
        samples_per_game=data_cfg["samples_per_game"],
        min_plies=data_cfg["min_plies"],
        eval_clip_cp=feat_cfg["eval_clip_cp"],
        mate_eval_cp=feat_cfg["mate_eval_cp"],
        seed=data_cfg["seed"],
    )

    val_month = data_cfg["val_month"]
    build_split(
        [_resolve_pgn_source(args.raw_dir, val_month, stream_remote=args.stream_remote)],
        month_labels=[val_month],
        output_path=args.out_dir / "val.parquet",
        target_games=args.val_games or data_cfg["target_val_games"],
        samples_per_game=data_cfg["samples_per_game"],
        min_plies=data_cfg["min_plies"],
        eval_clip_cp=feat_cfg["eval_clip_cp"],
        mate_eval_cp=feat_cfg["mate_eval_cp"],
        seed=data_cfg["seed"] + 1,
    )

    test_month = data_cfg["test_month"]
    build_split(
        [_resolve_pgn_source(args.raw_dir, test_month, stream_remote=args.stream_remote)],
        month_labels=[test_month],
        output_path=args.out_dir / "test.parquet",
        target_games=args.test_games or data_cfg["target_test_games"],
        samples_per_game=data_cfg["samples_per_game"],
        min_plies=data_cfg["min_plies"],
        eval_clip_cp=feat_cfg["eval_clip_cp"],
        mate_eval_cp=feat_cfg["mate_eval_cp"],
        seed=data_cfg["seed"] + 2,
    )


if __name__ == "__main__":
    main()
