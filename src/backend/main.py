"""FastAPI service comparing clock-aware vs no-clock monotone models on Lichess blitz games."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.engine import StockfishEvaluator, find_stockfish
from backend.lichess_client import fetch_lichess_pgn, parse_game_id
from data.features import (
    FEATURE_COLUMNS_ALL,
    FEATURE_COLUMNS_NOCLOCK,
    _encode_eval,
    _material_counts,
    parse_time_control,
)
from models.evaluate import expected_score, load_config

MODELS_DIR = Path("models")
FRONTEND_DIR = Path("src/frontend")
CONFIG_PATH = Path("configs/config.yaml")

app = FastAPI(title="Clock-Aware Eval Bar", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory cache keyed by (clock_path, clock_mtime, noclock_path, noclock_mtime)
_MODEL_CACHE: dict[str, Any] = {"key": None, "clock": None, "noclock": None}


class PgnRequest(BaseModel):
    pgn: str


def clear_model_cache() -> None:
    """Clear cached models (useful in tests or after retraining)."""
    _MODEL_CACHE["key"] = None
    _MODEL_CACHE["clock"] = None
    _MODEL_CACHE["noclock"] = None


def _default_sf_nodes() -> int:
    if CONFIG_PATH.exists():
        cfg = load_config(CONFIG_PATH)
        return int(cfg.get("engine", {}).get("stockfish_nodes", 50_000))
    return 50_000


def _load_models() -> tuple[Any, Any]:
    """Load and cache the matched pair (clock-aware, no-clock) monotone models."""
    clock_path = MODELS_DIR / "m2_monotone.joblib"
    noclock_path = MODELS_DIR / "m2_monotone_noclock.joblib"
    if not clock_path.exists() or not noclock_path.exists():
        raise HTTPException(
            status_code=503,
            detail=(
                "Trained model pair not found in models/ "
                "(expected m2_monotone.joblib and m2_monotone_noclock.joblib). "
                "Run `python -m models.train_ordinal` first."
            ),
        )
    key = (
        str(clock_path.resolve()),
        clock_path.stat().st_mtime_ns,
        str(noclock_path.resolve()),
        noclock_path.stat().st_mtime_ns,
    )
    if _MODEL_CACHE["key"] != key:
        _MODEL_CACHE["clock"] = joblib.load(clock_path)
        _MODEL_CACHE["noclock"] = joblib.load(noclock_path)
        _MODEL_CACHE["key"] = key
    return _MODEL_CACHE["clock"], _MODEL_CACHE["noclock"]


def _parse_single_elo(raw: str | None, fallback: int = 1500) -> tuple[int, bool]:
    """Parse one player's Elo independently; return (elo, is_missing)."""
    if raw is None:
        return fallback, True
    try:
        val = int(raw)
        if val <= 0:
            return fallback, True
        return val, False
    except ValueError:
        return fallback, True


def analyze_pgn_text(pgn_text: str, *, sf_nodes: int | None = None) -> dict[str, Any]:
    """Parse PGN, handle terminal/missing evals honestly, and score matched clock vs no-clock."""
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        raise HTTPException(status_code=400, detail="Invalid or empty PGN.")

    headers = game.headers
    tc = parse_time_control(headers.get("TimeControl", ""))
    if tc is None:
        raise HTTPException(status_code=400, detail="Missing or unsupported TimeControl header.")
    base_time, increment = tc

    white_elo, white_elo_missing = _parse_single_elo(headers.get("WhiteElo"))
    black_elo, black_elo_missing = _parse_single_elo(headers.get("BlackElo"))

    clock_model, noclock_model = _load_models()
    nodes = _default_sf_nodes() if sf_nodes is None else sf_nodes

    white_clk = base_time
    black_clk = base_time
    moves: list[dict[str, Any]] = []
    scored_indices: list[int] = []
    feature_rows: list[dict[str, Any]] = []

    used_lichess_eval = False
    used_stockfish = False
    missing_eval_count = 0

    with StockfishEvaluator(nodes=nodes) as sf:
        node: chess.pgn.GameNode = game
        ply = 0
        while node.variations:
            next_node = node.variation(0)
            ply += 1
            mover_is_white = (ply % 2) == 1
            board = next_node.board()
            san = node.board().san(next_node.move)

            clk = next_node.clock()
            if clk is not None:
                clk_val = max(0.0, float(clk))
                if mover_is_white:
                    white_clk = clk_val
                else:
                    black_clk = clk_val

            base_meta: dict[str, Any] = {
                "ply": ply,
                "move_number": (ply + 1) // 2,
                "san": san,
                "fen": board.fen(),
                "white_clk": white_clk,
                "black_clk": black_clk,
            }

            # 1. Score terminal positions directly (never treat checkmate as missing eval / 50%)
            if board.is_checkmate():
                white_won = board.turn == chess.BLACK
                exact_probs = (
                    {"black": 0.0, "draw": 0.0, "white": 1.0}
                    if white_won
                    else {"black": 1.0, "draw": 0.0, "white": 0.0}
                )
                exact_score = 1.0 if white_won else 0.0
                moves.append(
                    {
                        **base_meta,
                        "has_eval": True,
                        "eval_source": "terminal",
                        "terminal": "checkmate",
                        "eval_cp": 1500.0 if white_won else -1500.0,
                        "is_mate": True,
                        "mate_text": "#",
                        "noclock_score": exact_score,
                        "m2_score": exact_score,
                        "m2_probs": exact_probs,
                    }
                )
                node = next_node
                continue

            if board.is_stalemate() or board.is_insufficient_material():
                moves.append(
                    {
                        **base_meta,
                        "has_eval": True,
                        "eval_source": "terminal",
                        "terminal": "draw",
                        "eval_cp": 0.0,
                        "is_mate": False,
                        "mate_text": None,
                        "noclock_score": 0.5,
                        "m2_score": 0.5,
                        "m2_probs": {"black": 0.0, "draw": 1.0, "white": 0.0},
                    }
                )
                node = next_node
                continue

            # 2. Prefer Lichess stored %eval; fall back to local Stockfish if available
            pov_eval = next_node.eval()
            if pov_eval is not None:
                eval_source = "lichess"
                used_lichess_eval = True
            elif sf.available:
                pov_eval = sf.evaluate(board)
                eval_source = "stockfish" if pov_eval is not None else "missing"
                if pov_eval is not None:
                    used_stockfish = True
            else:
                eval_source = "missing"

            # 3. Never fabricate 0.0 for missing evals
            if pov_eval is None:
                missing_eval_count += 1
                moves.append(
                    {
                        **base_meta,
                        "has_eval": False,
                        "eval_source": "missing",
                        "terminal": None,
                        "eval_cp": None,
                        "is_mate": False,
                        "mate_text": None,
                        "noclock_score": None,
                        "m2_score": None,
                        "m2_probs": None,
                    }
                )
                node = next_node
                continue

            eval_cp, is_mate, mate_distance_inv = _encode_eval(pov_eval)
            mate_n = pov_eval.white().mate() if is_mate else None
            mate_text = f"M{mate_n}" if mate_n is not None else None
            w_mat, b_mat = _material_counts(board)

            feature_rows.append(
                {
                    "eval_cp": eval_cp,
                    "is_mate": is_mate,
                    "mate_distance_inv": mate_distance_inv,
                    "side_to_move": 1 if board.turn == chess.WHITE else 0,
                    "ply": ply,
                    "move_number": (ply + 1) // 2,
                    "material_white": w_mat,
                    "material_black": b_mat,
                    "material_diff": w_mat - b_mat,
                    "total_material": w_mat + b_mat,
                    "white_elo": white_elo,
                    "black_elo": black_elo,
                    "elo_diff": white_elo - black_elo,
                    "avg_elo": 0.5 * (white_elo + black_elo),
                    "white_clk": white_clk,
                    "black_clk": black_clk,
                    "white_time_share": white_clk / max(1.0, base_time),
                    "black_time_share": black_clk / max(1.0, base_time),
                    "log_time_ratio": math.log((white_clk + 1.0) / (black_clk + 1.0)),
                    "base_time": base_time,
                    "increment": increment,
                }
            )
            scored_indices.append(len(moves))
            moves.append(
                {
                    **base_meta,
                    "has_eval": True,
                    "eval_source": eval_source,
                    "terminal": None,
                    "eval_cp": eval_cp,
                    "is_mate": bool(is_mate),
                    "mate_text": mate_text,
                    "noclock_score": None,
                    "m2_score": None,
                    "m2_probs": None,
                }
            )
            node = next_node

    if not moves:
        raise HTTPException(status_code=400, detail="Game contains no moves.")

    if feature_rows:
        df = pd.DataFrame(feature_rows)
        noclock_probs = noclock_model.predict_proba(df[FEATURE_COLUMNS_NOCLOCK])
        clock_probs = clock_model.predict_proba(df[FEATURE_COLUMNS_ALL])
        noclock_scores = expected_score(noclock_probs)
        clock_scores = expected_score(clock_probs)

        for row_i, move_idx in enumerate(scored_indices):
            moves[move_idx]["noclock_score"] = round(float(noclock_scores[row_i]), 4)
            moves[move_idx]["m2_score"] = round(float(clock_scores[row_i]), 4)
            moves[move_idx]["m2_probs"] = {
                "black": round(float(clock_probs[row_i, 0]), 4),
                "draw": round(float(clock_probs[row_i, 1]), 4),
                "white": round(float(clock_probs[row_i, 2]), 4),
            }

    if used_lichess_eval and used_stockfish:
        overall_source = "mixed"
    elif used_lichess_eval:
        overall_source = "lichess"
    elif used_stockfish:
        overall_source = "stockfish"
    else:
        overall_source = "none"

    event = headers.get("Event", "")
    return {
        "game": {
            "white": headers.get("White", "White"),
            "black": headers.get("Black", "Black"),
            "white_elo": white_elo,
            "black_elo": black_elo,
            "white_elo_missing": white_elo_missing,
            "black_elo_missing": black_elo_missing,
            "result": headers.get("Result", "*"),
            "termination": headers.get("Termination", ""),
            "time_control": headers.get("TimeControl", ""),
            "event": event,
            "is_blitz": "Blitz" in event,
            "eval_source": overall_source,
            "used_stockfish_fallback": used_stockfish,
            "stockfish_available": find_stockfish() is not None,
            "missing_eval_count": missing_eval_count,
            "total_moves": len(moves),
            "clock_model": "M2_monotone",
            "noclock_model": "M2_monotone_noclock",
        },
        "moves": moves,
    }


@app.get("/api/health")
def health() -> dict[str, Any]:
    has_clock = (MODELS_DIR / "m2_monotone.joblib").exists()
    has_noclock = (MODELS_DIR / "m2_monotone_noclock.joblib").exists()
    return {
        "status": "ok",
        "models_ready": has_clock and has_noclock,
        "clock_model": "m2_monotone" if has_clock else None,
        "noclock_model": "m2_monotone_noclock" if has_noclock else None,
        "stockfish_available": find_stockfish() is not None,
        "stockfish_nodes": _default_sf_nodes(),
    }


@app.get("/api/game/{game_id_or_url:path}")
def get_game(game_id_or_url: str) -> dict[str, Any]:
    try:
        game_id = parse_game_id(game_id_or_url)
        pgn_text = fetch_lichess_pgn(game_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Failed to fetch game from Lichess: {exc}"
        ) from exc
    return analyze_pgn_text(pgn_text)


@app.post("/api/analyze-pgn")
def post_analyze_pgn(req: PgnRequest) -> dict[str, Any]:
    return analyze_pgn_text(req.pgn)


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")
