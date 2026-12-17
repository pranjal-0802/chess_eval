"""Stockfish UCI wrapper for fallback evaluation and Lichess-eval calibration."""

from __future__ import annotations

import shutil
from typing import Self

import chess
import chess.engine


def find_stockfish() -> str | None:
    """Locate a local Stockfish binary if installed."""
    for candidate in ("stockfish", "/usr/games/stockfish", "/usr/bin/stockfish"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


class StockfishEvaluator:
    """Context-managed Stockfish UCI evaluator at a fixed node budget."""

    def __init__(self, binary_path: str | None = None, *, nodes: int = 50_000) -> None:
        self.binary_path = binary_path or find_stockfish()
        self.nodes = nodes
        self._engine: chess.engine.SimpleEngine | None = None

    def __enter__(self) -> Self:
        if self.binary_path is not None:
            self._engine = chess.engine.SimpleEngine.popen_uci(self.binary_path)
        return self

    def __exit__(self, *args: object) -> None:
        if self._engine is not None:
            self._engine.quit()
            self._engine = None

    @property
    def available(self) -> bool:
        return self._engine is not None

    def evaluate(self, board: chess.Board) -> chess.engine.PovScore | None:
        if self._engine is None:
            return None
        info = self._engine.analyse(board, chess.engine.Limit(nodes=self.nodes))
        return info.get("score")
