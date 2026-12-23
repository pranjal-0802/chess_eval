"""Server, URL parser, pickle regression, mate, missing-eval, rating, and cache tests."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import main as server_main
from backend.lichess_client import parse_game_id
from data.features import FEATURE_COLUMNS_ALL, FEATURE_COLUMNS_NOCLOCK
from models.monotone_model import MonotoneScoreDrawLGBM

FOOLS_MATE_NO_EVAL = """\
[Event "Rated Blitz game"]
[Site "https://lichess.org/AbCd1234"]
[White "Alice"]
[Black "Bob"]
[Result "0-1"]
[WhiteElo "1850"]
[BlackElo "?"]
[TimeControl "180+0"]
[Termination "Normal"]

1. f3 { [%clk 0:02:59] } 1... e5 { [%clk 0:02:59] } \
2. g4 { [%clk 0:02:58] } 2... Qh4# { [%clk 0:02:58] } 0-1
"""

SCHOLARS_MATE_NO_EVAL = """\
[Event "Rated Blitz game"]
[Site "https://lichess.org/EfGh5678"]
[White "Alice"]
[Black "Bob"]
[Result "1-0"]
[WhiteElo "1700"]
[BlackElo "1600"]
[TimeControl "180+0"]
[Termination "Normal"]

1. e4 { [%clk 0:02:59] } 1... e5 { [%clk 0:02:59] } \
2. Bc4 { [%clk 0:02:58] } 2... Nc6 { [%clk 0:02:58] } \
3. Qh5 { [%clk 0:02:57] } 3... Nf6 { [%clk 0:02:57] } \
4. Qxf7# { [%clk 0:02:56] } 1-0
"""

EVAL_GAME_PGN = """\
[Event "Rated Blitz game"]
[Site "https://lichess.org/IjKl9012"]
[White "Alice"]
[Black "Bob"]
[Result "1-0"]
[WhiteElo "1800"]
[BlackElo "1750"]
[TimeControl "180+0"]
[Termination "Normal"]

1. e4 { [%eval 0.25] [%clk 0:03:00] } 1... e5 { [%eval 0.30] [%clk 0:02:58] } \
2. Nf3 { [%eval 0.20] [%clk 0:02:55] } 2... Nc6 { [%eval 0.28] [%clk 0:02:54] } 1-0
"""

STALEMATE_PGN = """\
[Event "Rated Blitz game"]
[Site "https://lichess.org/StAlEmAt"]
[FEN "7k/4Q3/6K1/8/8/8/8/8 w - - 0 1"]
[SetUp "1"]
[White "Alice"]
[Black "Bob"]
[Result "1/2-1/2"]
[WhiteElo "1600"]
[BlackElo "1600"]
[TimeControl "180+0"]
[Termination "Normal"]

1. Qf7 { [%clk 0:01:00] } 1/2-1/2
"""


def _make_tiny_df(n: int = 240, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    eval_cp = rng.normal(0, 200, size=n)
    white_clk = rng.uniform(5.0, 180.0, size=n)
    black_clk = rng.uniform(5.0, 180.0, size=n)
    result = rng.integers(0, 3, size=n)
    return pd.DataFrame(
        {
            "game_id": [f"g{i // 2}" for i in range(n)],
            "result": result,
            "eval_cp": eval_cp,
            "is_mate": np.zeros(n, dtype=int),
            "mate_distance_inv": np.zeros(n, dtype=float),
            "side_to_move": rng.integers(0, 2, size=n),
            "ply": rng.integers(1, 60, size=n),
            "move_number": rng.integers(1, 30, size=n),
            "material_white": rng.integers(10, 39, size=n),
            "material_black": rng.integers(10, 39, size=n),
            "material_diff": rng.integers(-5, 6, size=n),
            "total_material": rng.integers(20, 78, size=n),
            "white_elo": rng.integers(1200, 2200, size=n),
            "black_elo": rng.integers(1200, 2200, size=n),
            "elo_diff": rng.integers(-200, 201, size=n),
            "avg_elo": rng.uniform(1200, 2200, size=n),
            "white_clk": white_clk,
            "black_clk": black_clk,
            "white_time_share": white_clk / 180.0,
            "black_time_share": black_clk / 180.0,
            "log_time_ratio": np.log((white_clk + 1.0) / (black_clk + 1.0)),
            "base_time": np.full(n, 180.0),
            "increment": np.zeros(n),
        }
    )


@pytest.fixture()
def temp_models_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    df = _make_tiny_df()
    tr, va = df.iloc[:180], df.iloc[180:]
    m_clk = MonotoneScoreDrawLGBM(FEATURE_COLUMNS_ALL, seed=42, n_jobs=1).fit(
        tr, tr["result"].to_numpy(), va, va["result"].to_numpy()
    )
    m_nc = MonotoneScoreDrawLGBM(FEATURE_COLUMNS_NOCLOCK, seed=42, n_jobs=1).fit(
        tr, tr["result"].to_numpy(), va, va["result"].to_numpy()
    )
    assert type(m_clk).__module__ == "models.monotone_model"
    assert type(m_nc).__module__ == "models.monotone_model"

    joblib.dump(m_clk, tmp_path / "m2_monotone.joblib")
    joblib.dump(m_nc, tmp_path / "m2_monotone_noclock.joblib")

    monkeypatch.setattr(server_main, "MODELS_DIR", tmp_path)
    server_main.clear_model_cache()
    return tmp_path


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://lichess.org/AbCd1234", "AbCd1234"),
        ("https://lichess.org/AbCd1234/black", "AbCd1234"),
        ("https://lichess.org/AbCd1234/white?foo=bar", "AbCd1234"),
        ("https://lichess.org/AbCd1234WxYz", "AbCd1234"),
        ("https://lichess.org/AbCd1234WxYz?evals=1", "AbCd1234"),
        ("lichess.org/AbCd1234WxYz", "AbCd1234"),
        ("AbCd1234", "AbCd1234"),
        ("AbCd1234WxYz", "AbCd1234"),
        ("AbCd1234WxYz/black", "AbCd1234"),
    ],
)
def test_parse_game_id_handles_8_and_12_char_ids(raw: str, expected: str) -> None:
    assert parse_game_id(raw) == expected


@pytest.mark.parametrize("bad", ["", "short", "https://example.com/AbCd1234", "https://lichess.org/"])
def test_parse_game_id_rejects_invalid(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_game_id(bad)


def test_health_and_pickle_roundtrip_and_eval_game(temp_models_dir: Path) -> None:
    client = TestClient(server_main.app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["models_ready"] is True

    r = client.post("/api/analyze-pgn", json={"pgn": EVAL_GAME_PGN})
    assert r.status_code == 200
    body = r.json()
    assert body["game"]["eval_source"] == "lichess"
    assert body["game"]["missing_eval_count"] == 0
    assert len(body["moves"]) == 4
    for m in body["moves"]:
        assert m["has_eval"] is True
        assert 0.0 <= m["noclock_score"] <= 1.0
        assert 0.0 <= m["m2_score"] <= 1.0


def test_checkmate_and_missing_eval_and_single_question_elo(temp_models_dir: Path) -> None:
    client = TestClient(server_main.app)
    with (
        patch.object(server_main, "find_stockfish", return_value=None),
        patch("backend.engine.find_stockfish", return_value=None),
    ):
        r = client.post("/api/analyze-pgn", json={"pgn": FOOLS_MATE_NO_EVAL})
        assert r.status_code == 200
        body = r.json()

        # Single "?" Elo must only reset Black, NOT White
        assert body["game"]["white_elo"] == 1850
        assert body["game"]["white_elo_missing"] is False
        assert body["game"]["black_elo"] == 1500
        assert body["game"]["black_elo_missing"] is True

        # Moves 1-3 lack evals and must NOT silently become 0.0 / 50%
        assert body["game"]["missing_eval_count"] == 3
        for m in body["moves"][:3]:
            assert m["has_eval"] is False
            assert m["eval_cp"] is None
            assert m["m2_score"] is None
            assert m["noclock_score"] is None
            assert m["m2_probs"] is None

        # Move 4 (Qh4#) is checkmate for Black -> exact 0.0 score
        mate = body["moves"][3]
        assert mate["has_eval"] is True
        assert mate["terminal"] == "checkmate"
        assert mate["mate_text"] == "#"
        assert mate["m2_score"] == 0.0
        assert mate["noclock_score"] == 0.0
        assert mate["m2_probs"] == {"black": 1.0, "draw": 0.0, "white": 0.0}

        # White delivering checkmate (Scholar's mate) -> exact 1.0 score
        r2 = client.post("/api/analyze-pgn", json={"pgn": SCHOLARS_MATE_NO_EVAL})
        assert r2.status_code == 200
        w_mate = r2.json()["moves"][-1]
        assert w_mate["terminal"] == "checkmate"
        assert w_mate["m2_score"] == 1.0
        assert w_mate["m2_probs"] == {"black": 0.0, "draw": 0.0, "white": 1.0}


def test_stalemate_scored_directly(temp_models_dir: Path) -> None:
    client = TestClient(server_main.app)
    r = client.post("/api/analyze-pgn", json={"pgn": STALEMATE_PGN})
    assert r.status_code == 200
    move = r.json()["moves"][0]
    assert move["terminal"] == "draw"
    assert move["m2_score"] == 0.5
    assert move["m2_probs"] == {"black": 0.0, "draw": 1.0, "white": 0.0}


def test_models_are_cached_across_requests(temp_models_dir: Path) -> None:
    client = TestClient(server_main.app)
    real_load = joblib.load
    with patch("backend.main.joblib.load", side_effect=real_load) as spy:
        assert client.post("/api/analyze-pgn", json={"pgn": EVAL_GAME_PGN}).status_code == 200
        assert client.post("/api/analyze-pgn", json={"pgn": EVAL_GAME_PGN}).status_code == 200
        assert spy.call_count == 2  # once for clock, once for noclock
