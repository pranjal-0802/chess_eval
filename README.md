# Clock-Aware Eval Bar

A calibrated win/draw/loss probability bar for **Lichess rated blitz** games, conditioned on the board evaluation, both clocks, and both player ratings.

> **Review-only notice:** This tool is strictly for post-game analysis and review. Using engine or probability assistance during a live game violates fair-play rules.

## Scope (v1)
- **Domain:** Lichess rated blitz games only.
- **Output:** `P(White wins)`, `P(Draw)`, `P(Black wins)` and expected score `P(White wins) + 0.5 * P(Draw)`.
- **Goal:** Beat a no-clock baseline on 3-class log loss on an unseen held-out month, with calibrated probabilities under 30 seconds.

## Project Layout
- `configs/config.yaml` — Temporal splits, feature clipping, evaluation slices, and engine settings.
- `src/data/` — Streaming `.pgn.zst` ingestion, leak-free feature extraction, selection-bias audit, Parquet builder.
- `src/models/` — Baselines (`B0`, `B1`, `M1`), LightGBM (`M2`, `M2_noclock`), evaluation harness, and sanity checks.
- `src/backend/` — FastAPI service + Lichess API client + Stockfish UCI fallback.
- `src/frontend/` — Interactive replay UI with side-by-side eval bars, clocks, and full-game graph.
- `tests/` — Unit tests for leakage, clock carry-forward, and model sanity checks.
