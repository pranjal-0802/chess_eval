"""FastAPI service for replaying Lichess blitz games with standard vs clock-aware eval bars."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import joblib
import numpy as np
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
    _encode_eval,
    _material_counts,
    parse_time_control,
)
from models.baselines import B0_COLUMNS
from models.evaluate import expected_score

MODELS_DIR = Path("models")
FRONTEND_DIR = Path("src/frontend")

app = FastAPI(title="Clock-Aware Eval Bar", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PgnRequest(BaseModel):
    pgn: str


def _load_models() -> tuple[Any, Any]:
    b0_path = MODELS_DIR / "b0.joblib"
    m2_path = MODELS_DIR / "m2_monotone.joblib"
    if not m2_path.exists():
        m2_path = MODELS_DIR / "m2.joblib"
    if not b0_path.exists() or not m2_path.exists():
        raise HTTPException(
            status_code=503,
            detail="Trained models not found in models/. Run baselines.py and train_ordinal.py first.",
        )
    return joblib.load(b0_path), joblib.load(m2_path)


def analyze_pgn_text(pgn_text: str, *, sf_nodes: int = 50_000) -> dict[str, Any]:
    """Parse PGN, extract per-ply features, run Stockfish fallback if needed, and score B0 & M2."""
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        raise HTTPException(status_code=400, detail="Invalid or empty PGN.")

    headers = game.headers
    tc = parse_time_control(headers.get("TimeControl", ""))
    if tc is None:
        raise HTTPException(status_code=400, detail="Missing or unsupported TimeControl header.")
    base_time, increment = tc

    try:
        white_elo = int(headers.get("WhiteElo", 1500))
        black_elo = int(headers.get("BlackElo", 1500))
    except ValueError:
        white_elo, black_elo = 1500, 1500

    b0_model, m2_model = _load_models()

    white_clk = base_time
    black_clk = base_time
    plies_meta: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []
    used_stockfish = False

    with StockfishEvaluator(nodes=sf_nodes) as sf:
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

            pov_eval = next_node.eval()
            if pov_eval is None and sf.available:
                pov_eval = sf.evaluate(board)
                used_stockfish = True

            if pov_eval is not None:
                eval_cp, is_mate, mate_distance_inv = _encode_eval(pov_eval)
            else:
                eval_cp, is_mate, mate_distance_inv = 0.0, 0, 0.0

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
            plies_meta.append(
                {
                    "ply": ply,
                    "move_number": (ply + 1) // 2,
                    "san": san,
                    "fen": board.fen(),
                    "eval_cp": eval_cp,
                    "is_mate": bool(is_mate),
                    "white_clk": white_clk,
                    "black_clk": black_clk,
                }
            )
            node = next_node

    if not feature_rows:
        raise HTTPException(status_code=400, detail="Game contains no moves.")

    df = pd.DataFrame(feature_rows)
    b0_probs = b0_model.predict_proba(df[B0_COLUMNS].to_numpy(dtype=np.float64))
    m2_probs = m2_model.predict_proba(df[FEATURE_COLUMNS_ALL])
    b0_scores = expected_score(b0_probs)
    m2_scores = expected_score(m2_probs)

    moves = []
    for i, meta in enumerate(plies_meta):
        moves.append(
            {
                **meta,
                "b0_score": round(float(b0_scores[i]), 4),
                "m2_score": round(float(m2_scores[i]), 4),
                "m2_probs": {
                    "black": round(float(m2_probs[i, 0]), 4),
                    "draw": round(float(m2_probs[i, 1]), 4),
                    "white": round(float(m2_probs[i, 2]), 4),
                },
            }
        )

    event = headers.get("Event", "")
    return {
        "game": {
            "white": headers.get("White", "White"),
            "black": headers.get("Black", "Black"),
            "white_elo": white_elo,
            "black_elo": black_elo,
            "result": headers.get("Result", "*"),
            "termination": headers.get("Termination", ""),
            "time_control": headers.get("TimeControl", ""),
            "event": event,
            "is_blitz": "Blitz" in event,
            "used_stockfish_fallback": used_stockfish,
            "stockfish_available": find_stockfish() is not None,
        },
        "moves": moves,
    }


@app.get("/api/health")
def health() -> dict[str, Any]:
    has_m2 = (MODELS_DIR / "m2_monotone.joblib").exists() or (MODELS_DIR / "m2.joblib").exists()
    return {
        "status": "ok",
        "models_ready": (MODELS_DIR / "b0.joblib").exists() and has_m2,
        "model_variant": "m2_monotone" if (MODELS_DIR / "m2_monotone.joblib").exists() else "m2",
        "stockfish_available": find_stockfish() is not None,
    }


@app.get("/api/game/{game_id_or_url:path}")
def get_game(game_id_or_url: str) -> dict[str, Any]:
    try:
        game_id = parse_game_id(game_id_or_url)
        pgn_text = fetch_lichess_pgn(game_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to fetch game from Lichess: {exc}") from exc
    return analyze_pgn_text(pgn_text)


@app.post("/api/analyze-pgn")
def post_analyze_pgn(req: PgnRequest) -> dict[str, Any]:
    return analyze_pgn_text(req.pgn)


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")
