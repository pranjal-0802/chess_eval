"""Leak-free feature extraction for Lichess blitz games with %clk and %eval."""

from __future__ import annotations

import hashlib
import math
import random
from typing import Any

import chess
import chess.pgn

_RESULT_MAP = {
    "0-1": 0,
    "1/2-1/2": 1,
    "1-0": 2,
}

_PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}

FEATURE_COLUMNS_NOCLOCK = [
    "eval_cp",
    "is_mate",
    "mate_distance_inv",
    "side_to_move",
    "ply",
    "move_number",
    "material_white",
    "material_black",
    "material_diff",
    "total_material",
    "white_elo",
    "black_elo",
    "elo_diff",
    "avg_elo",
]

CLOCK_COLUMNS = [
    "white_clk",
    "black_clk",
    "white_time_share",
    "black_time_share",
    "log_time_ratio",
    "base_time",
    "increment",
]

FEATURE_COLUMNS_ALL = FEATURE_COLUMNS_NOCLOCK + CLOCK_COLUMNS


def parse_time_control(tc: str) -> tuple[float, float] | None:
    """Parse 'base+inc' string into (base_seconds, increment_seconds)."""
    if "+" not in tc:
        return None
    parts = tc.split("+", 1)
    try:
        base = float(parts[0])
        inc = float(parts[1])
    except ValueError:
        return None
    if base <= 0 or inc < 0:
        return None
    return base, inc


def extract_game_id(headers: chess.pgn.Headers) -> str:
    """Extract Lichess game ID from Site header, or hash headers as fallback."""
    site = headers.get("Site", "")
    if "lichess.org/" in site:
        return site.rstrip("/").split("/")[-1]
    raw = f"{headers.get('UTCDate', '')}_{headers.get('UTCTime', '')}_{headers.get('White', '')}_{headers.get('Black', '')}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _material_counts(board: chess.Board) -> tuple[int, int]:
    """Return (white_material, black_material) in standard pawn units."""
    w_mat = 0
    b_mat = 0
    for piece_type, val in _PIECE_VALUES.items():
        w_mat += len(board.pieces(piece_type, chess.WHITE)) * val
        b_mat += len(board.pieces(piece_type, chess.BLACK)) * val
    return w_mat, b_mat


def _encode_eval(
    pov_score: chess.engine.PovScore,
    *,
    eval_clip_cp: int = 1500,
    mate_eval_cp: int = 1500,
) -> tuple[float, int, float]:
    """Convert PovScore to White-perspective (eval_cp, is_mate, mate_distance_inv)."""
    white_score = pov_score.white()
    is_mate = 1 if white_score.is_mate() else 0

    raw_cp = white_score.score(mate_score=mate_eval_cp)
    eval_cp = float(max(-eval_clip_cp, min(eval_clip_cp, raw_cp)))

    mate_distance_inv = 0.0
    if is_mate:
        mate_n = white_score.mate()
        if mate_n is not None:
            if mate_n == 0:
                mate_distance_inv = 1.0 if raw_cp >= 0 else -1.0
            else:
                sign = 1.0 if mate_n > 0 else -1.0
                mate_distance_inv = sign / (abs(mate_n) + 1.0)

    return eval_cp, is_mate, mate_distance_inv


def extract_game_rows(
    game: chess.pgn.Game,
    *,
    month: str,
    samples_per_game: int = 6,
    min_plies: int = 10,
    eval_clip_cp: int = 1500,
    mate_eval_cp: int = 1500,
    rng: random.Random | None = None,
) -> list[dict[str, Any]]:
    """Extract sampled, leak-free position rows from a single parsed chess game."""
    headers = game.headers
    result_str = headers.get("Result")
    if result_str not in _RESULT_MAP:
        return []
    result = _RESULT_MAP[result_str]

    tc = parse_time_control(headers.get("TimeControl", ""))
    if tc is None:
        return []
    base_time, increment = tc

    try:
        white_elo = int(headers.get("WhiteElo", ""))
        black_elo = int(headers.get("BlackElo", ""))
    except ValueError:
        return []

    game_id = extract_game_id(headers)
    elo_diff = white_elo - black_elo
    avg_elo = 0.5 * (white_elo + black_elo)

    white_clk = base_time
    black_clk = base_time
    candidate_rows: list[dict[str, Any]] = []

    node: chess.pgn.GameNode = game
    ply = 0
    while node.variations:
        next_node = node.variation(0)
        ply += 1
        mover_is_white = (ply % 2) == 1

        clk = next_node.clock()
        if clk is None:
            return []
        clk = max(0.0, float(clk))
        if mover_is_white:
            white_clk = clk
        else:
            black_clk = clk

        pov_eval = next_node.eval()
        if pov_eval is not None:
            board = next_node.board()
            eval_cp, is_mate, mate_distance_inv = _encode_eval(
                pov_eval,
                eval_clip_cp=eval_clip_cp,
                mate_eval_cp=mate_eval_cp,
            )
            w_mat, b_mat = _material_counts(board)

            candidate_rows.append(
                {
                    "game_id": game_id,
                    "month": month,
                    "result": result,
                    "ply": ply,
                    "move_number": (ply + 1) // 2,
                    "side_to_move": 1 if board.turn == chess.WHITE else 0,
                    "eval_cp": eval_cp,
                    "is_mate": is_mate,
                    "mate_distance_inv": mate_distance_inv,
                    "material_white": w_mat,
                    "material_black": b_mat,
                    "material_diff": w_mat - b_mat,
                    "total_material": w_mat + b_mat,
                    "white_clk": white_clk,
                    "black_clk": black_clk,
                    "white_time_share": white_clk / base_time,
                    "black_time_share": black_clk / base_time,
                    "log_time_ratio": math.log((white_clk + 1.0) / (black_clk + 1.0)),
                    "base_time": base_time,
                    "increment": increment,
                    "white_elo": white_elo,
                    "black_elo": black_elo,
                    "elo_diff": elo_diff,
                    "avg_elo": avg_elo,
                }
            )

        node = next_node

    if ply < min_plies or not candidate_rows:
        return []

    if samples_per_game > 0 and len(candidate_rows) > samples_per_game:
        sampler = rng if rng is not None else random
        return sampler.sample(candidate_rows, samples_per_game)
    return candidate_rows
