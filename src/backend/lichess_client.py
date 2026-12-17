"""Lichess API client for fetching game PGNs with stored evals and clocks."""

from __future__ import annotations

import re

import httpx

_GAME_ID_RE = re.compile(r"(?:lichess\.org/)?([A-Za-z0-9]{8})(?:[/?#]|$)")


def parse_game_id(url_or_id: str) -> str:
    """Extract an 8-character Lichess game ID from a URL or raw ID."""
    cleaned = url_or_id.strip()
    m = _GAME_ID_RE.search(cleaned)
    if not m:
        raise ValueError(f"Could not parse Lichess game ID from: {url_or_id!r}")
    return m.group(1)


def fetch_lichess_pgn(game_id: str, *, timeout: float = 15.0) -> str:
    """Fetch PGN with evals and clocks from Lichess public export API."""
    url = f"https://lichess.org/game/export/{game_id}?evals=true&clocks=true"
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        resp = client.get(url, headers={"Accept": "application/x-chess-pgn"})
        resp.raise_for_status()
        return resp.text
