# Brutally Honest Assessment: Feasibility, Novelty & Need

## 1. Feasibility: High (8.5 / 10) — Watch the Data & Signal Traps

**Can this be built cleanly in 20 days on a laptop/WSL?** Yes.
- **No GPU or heavy Stockfish compute needed for training:** Lichess monthly `.pgn.zst` dumps already contain Stockfish `%eval` and `%clk` comments. Sampling 200,000 games (~1.2M positions) gives plenty of data for LightGBM to train in under a minute on CPU.
- **Stack is mature:** `python-chess`, `zstandard`, `pyarrow`, `lightgbm`, `fastapi`, and `react-chessboard`/`chessground` are all battle-tested.

**Where projects like this usually stall or fail (the real traps):**
1. **Downloading & scanning 80–100 GB of `.pgn.zst`:** Each Lichess monthly dump is ~25–35 GB compressed (~100M games). You need 3 separate months (`train`, `val`, `test`). Parsing full games with `python-chess` without pre-filtering raw text headers first is painfully slow (~1,500 games/sec). Even with fast regex pre-filtering, scanning a month takes 30–90 minutes.
2. **`%eval` selection bias:** Only ~5–10% of Lichess blitz games have `%eval`, and those games were explicitly analyzed by users—often *because* of a wild blunder, upset, or time scramble. Your model is trained on "games someone cared to analyze," not random blitz games.
3. **Lichess `%eval` vs. local Stockfish mismatch:** Lichess `%eval` comes from heterogeneous Fishnet/browser Stockfish versions. Your FastAPI fallback runs a local Stockfish binary at a fixed node count (e.g. 50k nodes). If the centipawn scale or mate detection differs on sharp positions, your live bar may be slightly miscalibrated on unanalyzed games.
4. **Modest overall metric lift:** Across an entire game, most positions have `>30 s` on the clock. So the *overall* log-loss improvement of `M2` over `M2_noclock` may look small (e.g., `0.005–0.015`), even if the improvement in `<15 s` time trouble is dramatic. If you don't pre-register the `<10 s` and `10–30 s` slices, the headline number will undersell the model.

---

## 2. Novelty: Low-to-Moderate (4 / 10 as Research, 6.5 / 10 as Engineering)

**Brutal truth:** Combining engine eval + clock + Elo to predict W/D/L is **not** a novel idea.
- *ChessMimic* already trains clock-conditioned W/D/L models on Lichess blitz.
- *ChessEngineLab*, *Maia Chess*, and Lichess's own win-probability research have all explored how human blunder rates and game outcomes shift under time pressure.
- Lichess already converts centipawns to win probability for its eval bar—it just ignores the clock.

**What *is* genuinely valuable here (your actual differentiator):**
- Most blog posts and side projects cut corners: they leak future moves, mix train/test from the same games, ignore `%eval` selection bias, or skip game-level confidence intervals.
- A **small, interpretable, rigorously benchmarked** model (with `M2` vs `M2_noclock` ablation, temporal split, calibration curves, and monotonicity/symmetry sanity checks) paired with a **clean side-by-side replay UI** is a strong engineering/portfolio piece—just don't pitch it as a research breakthrough.

---

## 3. Need & Real-World Value: Moderate (6 / 10)

**Who actually needs this?**
- **Blitz players reviewing games:** Standard eval bars feel misleading in time scrambles ("Stockfish says +3.5, why did I lose?"). Showing practical expected score side-by-side with engine truth immediately explains *when* time pressure flipped the game.
- **Commentators, coaches, and content creators:** Being able to scrub to the exact move where "+2.0 on the board" became "35% practical winning chances due to 8 seconds vs. 1:10" tells a much better story than a static +2.0 bar.

**Where the utility hits a wall (honest limitations):**
1. **Population average ≠ individual player:** A 1800 who plays 3+0 bullet-style flag-fests handles 10 seconds completely differently from a 1800 who plays classical-style and freezes under 20 seconds. Without per-player historical features, the model only knows the *average* 1800.
2. **Missing "position sharpness":** With 5 seconds left, a dead-simple rook + pawn endgame (`+2.0`) is still 95% winning, while a messy tactical middlegame (`+2.0` with only one winning move) is a coin flip. Without a sharpness proxy (like Stockfish `MultiPV=2` gap between best and second-best move), `M2` treats both `+2.0` positions similarly.
3. **Review-only constraint:** Because live-game use is rightly banned (fair play), this is strictly a post-mortem/study tool, which narrows daily active usage compared to a live broadcast widget.

---

## Bottom Line

- **Worth building?** **Yes**, as a tight 20-day engineering & applied-ML project—provided you treat it as a **calibrated measurement + usable replay tool**, not a novel AI breakthrough.
- **Biggest leverage for quality:** Nail the leak-free temporal pipeline, prove the `<30 s` calibration gain with game-bootstrapped CIs, and make the side-by-side replay UI crisp. If you have time left in Phase 5, adding `MultiPV=2` sharpness on a sample is the single highest-value follow-up experiment.
