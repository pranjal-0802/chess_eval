# Roadmap: Clock-Aware Chess Eval & Broadcast Win-Probability Bar

A two-stage engineering & ML plan: first build an accurate, rigorously calibrated clock-aware outcome model on generic Lichess Elo data, then specialize it for Super-GM classical/rapid matches and live broadcast overlays using historical player cues.

## Project Structure (`~/chess_eval`)

```text
chess_eval/
├── pyproject.toml
├── PLAN.md
├── PLAN.txt
├── FEASIBILITY_NOVELTY_NEED.md
├── configs/
│   └── config.yaml              # Months, sample sizes, clipping, LightGBM params
├── src/
│   ├── data/
│   │   ├── stream_pgn.py        # Streaming .pgn.zst parser with fast header pre-filter
│   │   ├── features.py          # Position, clock, and player feature extraction
│   │   ├── bias_check.py        # Compare %eval games vs non-%eval rated blitz games
│   │   └── build_dataset.py     # Temporal split -> train/val/test Parquet files
│   ├── models/
│   │   ├── baselines.py         # B0 (eval-only), B1 (no-clock LR), M1 (clock LR)
│   │   ├── train_lgbm.py        # M2 (all features) & M2_noclock (ablation)
│   │   ├── evaluate.py          # Log loss, Brier, calibration plots, slices, game bootstrap
│   │   └── sanity_checks.py     # Clock monotonicity & color-symmetry checks
│   ├── backend/
│   │   ├── main.py              # FastAPI app (/api/game/{id}, /api/analyze-pgn)
│   │   ├── lichess_client.py    # Fetch PGN with evals & clocks from Lichess API
│   │   └── engine.py            # Stockfish UCI fallback + Lichess-vs-SF calibration check
│   └── frontend/                # Replay UI (board, dual eval bars, clocks, game graph)
├── tests/
└── notebooks/                   # Error analysis & report plots
```

---

## Stage 1: Generic Elo Foundation (Lichess Rated Blitz)

**Goal:** Build a leak-free, calibrated, interpretable clock-aware W/D/L model on generic Elo data and prove exactly what the clock adds.

### 1. Data Pipeline & Bias Audit (`src/data/`)
- **Streaming & Fast Pre-filtering (`stream_pgn.py`):**
  - Stream `.pgn.zst` directly via `zstandard` + `io.TextIOWrapper` (no full-file decompression to disk).
  - Pre-filter raw PGN text blocks *before* `chess.pgn.read_game`: `Rated Blitz game`, non-`BOT`, valid termination (`Normal` / `Time forfeit`), `>= 10` plies, and both `%clk` + `%eval`.
- **Leak-Free Feature Extraction (`features.py`):**
  - Target: `result` ∈ `{0: Black, 1: Draw, 2: White}`.
  - Clock carry-forward: each `%clk` belongs to the mover after their move; carry opponent's previous clock forward.
  - **Position:** `eval_cp` (White perspective, clipped), `is_mate`, `mate_distance_inv`, `side_to_move`, `ply`, `material_white`, `material_black`, `material_diff`.
  - **Clock:** `white_clk`, `black_clk`, `white_time_share`, `black_time_share`, `log_time_ratio`, `base_time`, `increment`.
  - **Players:** `white_elo`, `black_elo`, `elo_diff`, `avg_elo`.
  - Sample random plies per game (e.g., 6 plies/game) so long endgames do not dominate.
- **Temporal Split & Selection Bias Check (`build_dataset.py`, `bias_check.py`):**
  - Split strictly by month (`train`, `val`, `test`), starting at ~200k games and scaling if learning curves haven't plateaued.
  - Compare `%eval` games vs. non-`%eval` rated blitz games on Elo, W/D/L rates, game length, and time controls.

### 2. Evaluation Harness & Baselines (`src/models/`)
- **Metrics:** 3-class log loss (primary), Brier score on `expected_score = P(W) + 0.5 * P(D)`, reliability plots.
- **Slices:** `min(white_clk, black_clk)` in `<10 s`, `10–30 s`, `30–60 s`, `>60 s`, Elo bands, and increment vs. no-increment.
- **Uncertainty & Sanity Checks:** Game-level bootstrap for 95% CIs; clock monotonicity and color-symmetry checks.
- **Models:**
  - `B0`: Engine eval only (what a normal bar implies).
  - `B1`: Logistic regression (position + ratings, no clock).
  - `M1`: Logistic regression with clock terms.

### 3. Main Model, Refinement & Calibration
- Train `M2` (LightGBM, all features) and `M2_noclock` (LightGBM without clock features) to isolate clock value.
- Tune hyperparameters, monotonicity constraints (if needed), and probability calibration (isotonic/temperature scaling if reliability plots show drift).
- Evaluate `M3` (small neural net) only if `M2` leaves systematic residual errors.

### 4. Backend & Replay UI (`src/backend/`, `src/frontend/`)
- Calibrate local Stockfish (fixed node budget) against Lichess `%eval` on 1,000 validation positions.
- FastAPI service to fetch Lichess games (or accept PGN), run Stockfish fallback for missing evals, and return per-ply `B0` vs. `M2` probabilities.
- Interactive replay UI: board, side-by-side Standard Eval vs. Clock-Aware Eval bars, clocks, and full-game probability graph.

---

## Stage 2: Super-GM & Broadcast Specialization

**Goal:** Adapt the refined generic model to high-profile classical/rapid matches (e.g., Gukesh vs. Sindarov, World Championship, Candidates) for spectator/stream overlays.

### 1. Broadcast & Classical Data (`Lichess Broadcasts` / FIDE PGNs)
- Ingest tournament PGNs that include move-by-move `%clk` (Lichess Broadcast API / archives).
- Add classical time-control structure:
  - `moves_to_time_control = max(0, 40 - move_number)` (captures the Move-40 time-injection cliff).
  - `avg_sec_per_move_remaining` = `clk / max(1, moves_to_time_control)`.

### 2. Position Sharpness (`MultiPV=2`)
- Extract `eval_gap_top2` (centipawn difference between Stockfish's best and second-best move) so the model distinguishes a "safe +2.0" from a "razor's-edge +2.0" under time pressure.

### 3. Player-Specific Historical Time-Trouble Cues
- Compute rolling historical profiles per GM (strictly from games *prior* to the target match to avoid leakage):
  - **Low-time blunder rate / ACPL delta:** Accuracy drop when `< 5 min` (or `< 2 min` before Move 40) vs. `> 15 min`.
  - **Clock-burn pace:** Typical time spent in moves 10–30.
  - **Scramble resilience:** Historical conversion/hold rate in low-time positions.
- Fine-tune / transfer-learn on top of the Stage 1 model using these player profile features.

### 4. Stream / Broadcast Overlay Mode
- Spectator-only live/delayed broadcast widget showing **Engine Truth** vs. **Player-Calibrated Practical Win%**, plus a live game timeline for commentators and streams.
