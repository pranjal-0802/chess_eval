"""Lichess API client for fetching game PGNs with stored evals and clocks."""

from __future__ import annotations

import re
from urllib.parse import urlparse

import httpx

_ID_8_RE = re.compile(r"^[A-Za-z0-9]{8}$")
_ID_12_RE = re.compile(r"^[A-Za-z0-9]{12}$")


def parse_game_id(url_or_id: str) -> str:
    """Extract the 8-character Lichess public game ID from a URL or raw ID.

    Correctly strips the 4-character player-private suffix on 12-char IDs
    (e.g. `https://lichess.org/AbCd1234WxYz` -> `AbCd1234`, NOT `1234WxYz`).
    """
    cleaned = url_or_id.strip()
    if not cleaned:
        raise ValueError("Empty Lichess game URL or ID.")

    # Normalize scheme-less URLs like "lichess.org/AbCd1234WxYz"
    if "lichess.org/" in cleaned and not cleaned.startswith(("http://", "https://")):
        cleaned = f"https://{cleaned}"

    if cleaned.startswith(("http://", "https://")):
        parsed = urlparse(cleaned)
        host = (parsed.hostname or "").lower()
        if not (host == "lichess.org" or host.endswith(".lichess.org")):
            raise ValueError(f"Unsupported host in URL: {url_or_id!r}")
        segments = [seg for seg in parsed.path.split("/") if seg]
        if not segments:
            raise ValueError(f"No game ID found in URL path: {url_or_id!r}")
        candidate = segments[0]
    else:
        # Raw ID possibly followed by /black or ?query
        candidate = cleaned.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]

    if _ID_12_RE.fullmatch(candidate):
        return candidate[:8]
    if _ID_8_RE.fullmatch(candidate):
        return candidate
    raise ValueError(f"Could not parse valid 8- or 12-character Lichess game ID from: {url_or_id!r}")


def fetch_lichess_pgn(game_id: str, *, timeout: float = 15.0) -> str:
    """Fetch PGN with evals and clocks from Lichess public export API."""
    url = f"https://lichess.org/game/export/{game_id}?evals=true&clocks=true"
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        resp = client.get(url, headers={"Accept": "application/x-chess-pgn"})
        resp.raise_for_status()
        return resp.text
