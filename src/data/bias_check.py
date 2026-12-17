"""Audit selection bias between %eval-annotated games and non-%eval rated blitz games."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from data.features import parse_time_control
from data.stream_pgn import stream_filtered_games

_RESULT_MAP = {"0-1": 0, "1/2-1/2": 1, "1-0": 2}


def collect_game_summary(
    pgn_path: Path,
    *,
    require_eval: bool,
    max_games: int = 50_000,
) -> pd.DataFrame:
    """Collect game-level metadata for bias comparison."""
    records: list[dict] = []
    iterator = stream_filtered_games(
        pgn_path,
        require_eval=require_eval,
        require_non_eval=not require_eval,
        max_games=max_games,
    )
    for game in iterator:
        h = game.headers
        result = _RESULT_MAP.get(h.get("Result", ""))
        tc = parse_time_control(h.get("TimeControl", ""))
        if result is None or tc is None:
            continue
        try:
            w_elo = int(h.get("WhiteElo", ""))
            b_elo = int(h.get("BlackElo", ""))
        except ValueError:
            continue

        plies = sum(1 for _ in game.mainline_moves())
        base_time, inc = tc
        records.append(
            {
                "avg_elo": 0.5 * (w_elo + b_elo),
                "elo_gap": abs(w_elo - b_elo),
                "plies": plies,
                "result": result,
                "is_draw": int(result == 1),
                "is_white_win": int(result == 2),
                "base_time": base_time,
                "increment": inc,
                "has_increment": int(inc > 0),
                "is_time_forfeit": int(h.get("Termination") == "Time forfeit"),
            }
        )
    return pd.DataFrame(records)


def summarize_group(df: pd.DataFrame, label: str) -> dict:
    """Compute summary statistics for a game group."""
    return {
        "group": label,
        "games": len(df),
        "avg_elo_mean": round(df["avg_elo"].mean(), 1),
        "avg_elo_std": round(df["avg_elo"].std(), 1),
        "plies_mean": round(df["plies"].mean(), 1),
        "plies_median": round(df["plies"].median(), 1),
        "white_win_rate": round(df["is_white_win"].mean(), 4),
        "draw_rate": round(df["is_draw"].mean(), 4),
        "has_increment_rate": round(df["has_increment"].mean(), 4),
        "time_forfeit_rate": round(df["is_time_forfeit"].mean(), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare %eval vs non-%eval rated blitz games.")
    parser.add_argument("pgn_path", type=Path, help="Path to .pgn or .pgn.zst file.")
    parser.add_argument("--max-games", type=int, default=50_000)
    parser.add_argument("--out", type=Path, default=Path("data/processed/bias_audit.csv"))
    args = parser.parse_args()

    df_eval = collect_game_summary(args.pgn_path, require_eval=True, max_games=args.max_games)
    df_no_eval = collect_game_summary(args.pgn_path, require_eval=False, max_games=args.max_games)

    summary = pd.DataFrame(
        [
            summarize_group(df_eval, "with_eval"),
            summarize_group(df_no_eval, "without_eval"),
        ]
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out, index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
