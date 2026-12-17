"""Streaming PGN reader with fast raw-text pre-filtering for Lichess .pgn.zst dumps."""

from __future__ import annotations

import io
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import chess.pgn
import httpx
import zstandard as zstd

_HEADER_RE = re.compile(r'^\[(\w+)\s+"(.*)"\]$')
_VALID_RESULTS = {"1-0", "0-1", "1/2-1/2"}
_VALID_TERMINATIONS = {"Normal", "Time forfeit"}


class _HttpxRawReader(io.RawIOBase):
    """Minimal RawIOBase adapter around an httpx byte iterator for zstandard streaming."""

    def __init__(self, byte_iter: Iterator[bytes]) -> None:
        self._iter = byte_iter
        self._buf = b""

    def readable(self) -> bool:
        return True

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        while not self._buf:
            try:
                self._buf = next(self._iter)
            except StopIteration:
                return 0
        n = min(len(b), len(self._buf))
        b[:n] = self._buf[:n]
        self._buf = self._buf[n:]
        return n


@contextmanager
def open_pgn_text_stream(source: str | Path) -> Iterator[io.TextIOBase]:
    """Open a local .pgn/.pgn.zst file or HTTP(S) .pgn.zst URL as a UTF-8 text stream."""
    source_str = str(source)
    if source_str.startswith(("http://", "https://")):
        with httpx.stream("GET", source_str, follow_redirects=True, timeout=60.0) as resp:
            resp.raise_for_status()
            raw_reader = _HttpxRawReader(resp.iter_bytes(chunk_size=131_072))
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(raw_reader) as zstream:
                yield io.TextIOWrapper(zstream, encoding="utf-8", errors="replace")
        return

    path = Path(source)
    if path.suffix == ".zst":
        with path.open("rb") as fh:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(fh) as zstream:
                yield io.TextIOWrapper(zstream, encoding="utf-8", errors="replace")
        return

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        yield fh


def iter_raw_pgn_blocks(stream: io.TextIOBase) -> Iterator[tuple[dict[str, str], str]]:
    """Yield (headers_dict, raw_pgn_text) for each game in a PGN text stream."""
    headers: dict[str, str] = {}
    lines: list[str] = []
    in_movetext = False

    for line in stream:
        stripped = line.rstrip("\r\n")
        if not stripped:
            if in_movetext and lines:
                yield headers, "\n".join(lines)
                headers = {}
                lines = []
                in_movetext = False
            elif lines:
                lines.append("")
            continue

        if stripped.startswith("[") and not in_movetext:
            m = _HEADER_RE.match(stripped)
            if m:
                headers[m.group(1)] = m.group(2)
            lines.append(stripped)
        else:
            in_movetext = True
            lines.append(stripped)

    if lines and in_movetext:
        yield headers, "\n".join(lines)


def passes_prefilter(
    headers: dict[str, str],
    raw_text: str,
    *,
    require_eval: bool = True,
    require_non_eval: bool = False,
) -> bool:
    """Fast raw-text filter before invoking python-chess PGN parsing."""
    event = headers.get("Event", "")
    if "Rated Blitz" not in event:
        return False

    variant = headers.get("Variant", "Standard")
    if variant != "Standard":
        return False

    if headers.get("WhiteTitle") == "BOT" or headers.get("BlackTitle") == "BOT":
        return False

    if headers.get("Result") not in _VALID_RESULTS:
        return False

    if headers.get("Termination") not in _VALID_TERMINATIONS:
        return False

    tc = headers.get("TimeControl", "-")
    if "+" not in tc:
        return False

    if "[%clk " not in raw_text:
        return False

    has_eval = "[%eval " in raw_text
    if require_eval and not has_eval:
        return False
    return not (require_non_eval and has_eval)


def stream_filtered_games(
    path: str | Path,
    *,
    require_eval: bool = True,
    require_non_eval: bool = False,
    max_games: int | None = None,
) -> Iterator[chess.pgn.Game]:
    """Stream and parse only Lichess rated standard blitz games matching the filter."""
    yielded = 0
    with open_pgn_text_stream(path) as stream:
        for headers, raw_text in iter_raw_pgn_blocks(stream):
            if not passes_prefilter(
                headers,
                raw_text,
                require_eval=require_eval,
                require_non_eval=require_non_eval,
            ):
                continue

            game = chess.pgn.read_game(io.StringIO(raw_text))
            if game is None:
                continue

            yield game
            yielded += 1
            if max_games is not None and yielded >= max_games:
                return
