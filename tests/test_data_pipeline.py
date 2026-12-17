"""Unit tests for streaming PGN pre-filtering and leak-free feature extraction."""

from __future__ import annotations

import io
import random
from pathlib import Path

import chess.pgn
import pytest
import zstandard as zstd

from data.features import extract_game_rows
from data.stream_pgn import passes_prefilter, stream_filtered_games

SAMPLE_BLITZ_PGN = """\
[Event "Rated Blitz game"]
[Site "https://lichess.org/AbCd1234"]
[White "Alice"]
[Black "Bob"]
[Result "1-0"]
[WhiteElo "1800"]
[BlackElo "1750"]
[TimeControl "180+0"]
[Termination "Normal"]

1. e4 { [%eval 0.25] [%clk 0:03:00] } 1... e5 { [%eval 0.30] [%clk 0:02:58] } \
2. Nf3 { [%eval 0.20] [%clk 0:02:55] } 2... Nc6 { [%eval 0.28] [%clk 0:02:54] } \
3. Bb5 { [%eval 0.35] [%clk 0:02:50] } 3... a6 { [%eval 0.40] [%clk 0:02:49] } \
4. Ba4 { [%eval 0.32] [%clk 0:02:45] } 4... Nf6 { [%eval 0.30] [%clk 0:02:44] } \
5. O-O { [%eval 0.35] [%clk 0:02:40] } 5... Be7 { [%eval #2] [%clk 0:02:39] } 1-0
"""

SAMPLE_BOT_PGN = """\
[Event "Rated Blitz game"]
[Site "https://lichess.org/BotGame1"]
[White "StockfishBot"]
[Black "Bob"]
[WhiteTitle "BOT"]
[Result "1-0"]
[TimeControl "180+0"]
[Termination "Normal"]

1. e4 { [%eval 0.25] [%clk 0:03:00] } 1... e5 { [%eval 0.30] [%clk 0:02:58] } 1-0
"""

SAMPLE_ABANDONED_PGN = """\
[Event "Rated Blitz game"]
[Site "https://lichess.org/Abandon1"]
[Result "0-1"]
[TimeControl "180+0"]
[Termination "Abandoned"]

1. e4 { [%eval 0.25] [%clk 0:03:00] } 0-1
"""


def test_prefilter_accepts_and_rejects() -> None:
    headers_ok = {
        "Event": "Rated Blitz game",
        "Result": "1-0",
        "Termination": "Normal",
        "TimeControl": "180+0",
    }
    assert passes_prefilter(headers_ok, "1. e4 { [%eval 0.2] [%clk 0:03:00] }")

    assert not passes_prefilter(
        {**headers_ok, "Event": "Rated Rapid game"},
        "1. e4 { [%eval 0.2] [%clk 0:03:00] }",
    )
    assert not passes_prefilter(
        {**headers_ok, "Variant": "Chess960"},
        "1. e4 { [%eval 0.2] [%clk 0:03:00] }",
    )
    assert not passes_prefilter(
        {**headers_ok, "WhiteTitle": "BOT"},
        "1. e4 { [%eval 0.2] [%clk 0:03:00] }",
    )
    assert not passes_prefilter(
        {**headers_ok, "Termination": "Abandoned"},
        "1. e4 { [%eval 0.2] [%clk 0:03:00] }",
    )
    assert not passes_prefilter(headers_ok, "1. e4 { [%clk 0:03:00] }", require_eval=True)
    assert passes_prefilter(
        headers_ok,
        "1. e4 { [%clk 0:03:00] }",
        require_eval=False,
        require_non_eval=True,
    )


def test_stream_zst_roundtrip(tmp_path: Path) -> None:
    combined = f"{SAMPLE_BOT_PGN}\n\n{SAMPLE_ABANDONED_PGN}\n\n{SAMPLE_BLITZ_PGN}"
    zst_path = tmp_path / "sample.pgn.zst"
    cctx = zstd.ZstdCompressor()
    zst_path.write_bytes(cctx.compress(combined.encode("utf-8")))

    games = list(stream_filtered_games(zst_path, require_eval=True))
    assert len(games) == 1
    assert games[0].headers["White"] == "Alice"


def test_clock_carry_forward_no_leakage() -> None:
    game = chess.pgn.read_game(io.StringIO(SAMPLE_BLITZ_PGN))
    assert game is not None

    rows = extract_game_rows(
        game,
        month="2024-09",
        samples_per_game=0,  # return all plies
        min_plies=10,
    )
    assert len(rows) == 10

    # Ply 1 (White's 1st move): White clock updated to 180, Black carried forward at base_time (180)
    assert rows[0]["ply"] == 1
    assert rows[0]["white_clk"] == 180.0
    assert rows[0]["black_clk"] == 180.0
    assert rows[0]["side_to_move"] == 0  # Black to move after ply 1

    # Ply 2 (Black's 1st move): Black clock updated to 178, White still 180 (not 175 from ply 3!)
    assert rows[1]["ply"] == 2
    assert rows[1]["white_clk"] == 180.0
    assert rows[1]["black_clk"] == 178.0
    assert rows[1]["side_to_move"] == 1  # White to move after ply 2

    # Ply 3 (White's 2nd move): White updated to 175, Black carried forward at 178
    assert rows[2]["ply"] == 3
    assert rows[2]["white_clk"] == 175.0
    assert rows[2]["black_clk"] == 178.0

    # Ply 10 has mate-in-2 for White (#2): python-chess score(mate_score=1500) -> 1500 - 2 = 1498
    assert rows[9]["is_mate"] == 1
    assert rows[9]["eval_cp"] == 1498.0
    assert rows[9]["mate_distance_inv"] == pytest.approx(1.0 / 3.0)


def test_sampling_and_min_plies() -> None:
    game = chess.pgn.read_game(io.StringIO(SAMPLE_BLITZ_PGN))
    assert game is not None

    # Dropped when min_plies > 10
    assert extract_game_rows(game, month="2024-09", min_plies=12) == []

    # Capped at samples_per_game
    sampled = extract_game_rows(
        game,
        month="2024-09",
        samples_per_game=4,
        min_plies=10,
        rng=random.Random(42),
    )
    assert len(sampled) == 4
    assert len({r["ply"] for r in sampled}) == 4
