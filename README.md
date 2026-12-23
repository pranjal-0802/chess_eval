# Clock-Aware Eval Bar

A clock-aware win/draw/loss probability bar for **Lichess rated blitz** games, comparing a monotone LightGBM model **with** clocks (`M2_monotone`) against the **exact same** model architecture **without** clocks (`M2_monotone_noclock`).

> **Review-only notice:** This tool is strictly for post-game analysis and review. Using engine or probability assistance during a live game violates fair-play rules.

---

## Real Benchmark Results (Held-out Test Month `2024-11`)

Evaluated on real Lichess rated standard blitz games split strictly by month:
- **Train (`2024-09`):** 10,000 games (60,000 sampled positions, 6 plies/game)
- **Validation (`2024-10`):** 3,000 games (18,000 positions)
- **Test (`2024-11`):** 3,000 games (18,000 positions)

> **Data provenance note:** Because of streaming bandwidth limits, these splits contain the first *N* qualifying `%eval`+`%clk` games from each month (prefix sample). For uniform sampling across a local `.pgn.zst` dump, pass `--reservoir-scan-games` when building datasets.

### Overall Model Comparison

| Model | Val Log Loss | Test Log Loss | Test Brier | Test ECE | Clock Monotonicity (W / B) |
|---|---:|---:|---:|---:|---:|
| `B0` (eval only, LR) | `0.7197` | `0.7344` | `0.2010` | — | — |
| `B1` (no-clock, LR) | `0.7084` | `0.7260` | `0.2009` | — | — |
| `M1` (clock-aware, LR) | `0.6834` | `0.7046` | `0.1939` | — | `99.3%` / `83.3%` (FAIL) |
| `M2_monotone_noclock` (shipped no-clock bar) | `0.6961` | `0.7141` | `0.1987` | `0.0128` | — |
| **`M2_monotone` (shipped clock-aware bar)** | **`0.6708`** | **`0.6902`** | **`0.1901`** | `0.0177` | **`100.0%` / `100.0%` (PASS)** |

### Shipped-Model Ablation (`M2_monotone` vs. `M2_monotone_noclock`)

Both bars in the UI use `MonotoneScoreDrawLGBM` (monotone `cross_entropy` expected-score model + unconstrained binary draw model + validation temperature scaling). The **only** difference between them is the clock features.

| Slice | Rows | No-Clock LL | Clock LL | LL Gain | No-Clock ECE | Clock ECE |
|---|---:|---:|---:|---:|---:|---:|
| **All positions** | 18,000 | `0.7141` | **`0.6902`** | **`+0.0240`** | `0.0128` | `0.0177` |
| **`< 10 s`** | 761 | `0.7680` | **`0.5532`** | **`+0.2149`** | `0.0867` | **`0.0308`** |
| **`10–30 s`** | 1,265 | `0.6952` | **`0.6172`** | **`+0.0779`** | `0.0579` | **`0.0299`** |
| **`30–60 s`** | 1,167 | `0.6934` | **`0.6394`** | **`+0.0540`** | `0.0467` | **`0.0291`** |
| **`> 60 s`** | 14,807 | `0.7146` | **`0.7074`** | `+0.0072` | `0.0156` | `0.0199` |
| **`no_increment`** | 10,692 | `0.6917` | **`0.6585`** | **`+0.0332`** | `0.0135` | `0.0195` |
| **`with_increment`** | 7,308 | `0.7469` | **`0.7364`** | `+0.0105` | `0.0187` | `0.0210` |

**Game-level bootstrap 95% CIs (`log_loss(clock) - log_loss(noclock)`, 1,000 resamples):**
- **All (3,000 games):** `-0.0240`, 95% CI **`[-0.0294, -0.0187]`**
- **`< 30 s` (941 games):** `-0.1292`, 95% CI **`[-0.1605, -0.0986]`**
- **`< 10 s` (465 games):** `-0.2147`, 95% CI **`[-0.2804, -0.1574]`**

**Sanity checks (all 18,000 test rows):**
- **Bidirectional clock monotonicity (`+20 s`):** White gain `+0.0300` (`100.0%` pass, max violation `2.2e-16`), Black drop `+0.0234` (`100.0%` pass, max violation `1.1e-16`).
- **Color-swap symmetry:** mean `|score - (1 - swapped)| = 0.0456`, p95 `0.1263`.

### Artifacts & Plots
- [reports/m2_monotone_ablation.csv](reports/m2_monotone_ablation.csv)
- [reports/m2_monotone_vs_noclock_slices.csv](reports/m2_monotone_vs_noclock_slices.csv)
- [reports/m2_monotone_diagnostics.json](reports/m2_monotone_diagnostics.json)
- [reports/baselines_summary.csv](reports/baselines_summary.csv)
- [reports/reliability_monotone_all.png](reports/reliability_monotone_all.png) & [reports/reliability_monotone_under_30s.png](reports/reliability_monotone_under_30s.png)
- [reports/learning_curve.csv](reports/learning_curve.csv) & [reports/learning_curve.png](reports/learning_curve.png)

---

## Setup & Run Instructions

```bash
# 1. Create virtualenv and install package + dev tools
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'

# Optional: install Stockfish for evaluating unanalysed games (GPL-3.0)
# Ubuntu/Debian: sudo apt install stockfish
# macOS:         brew install stockfish

# 2. Build temporal Parquet splits (streams directly from database.lichess.org)
python -m data.build_dataset --stream-remote --train-games 10000 --val-games 3000 --test-games 3000

# 3. Train baselines (B0, B1, M1) and the shipped monotone pair (M2_monotone & M2_monotone_noclock)
python -m models.baselines
python -m models.train_ordinal --strict-sanity

# 4. Run the replay UI & FastAPI backend at http://localhost:8000
uvicorn backend.main:app --reload

# 5. Run tests and lint
pytest -v
ruff check src tests
```

## Notes & Known Limitations
- **Unanalysed games:** If a game has no stored Lichess `%eval` and Stockfish is not installed, non-terminal moves are explicitly returned as `has_eval: false` (`N/A` in the UI)—never silently replaced with `50%`. Checkmate and stalemate/insufficient-material positions are always scored directly (`1-0`/`0-1`/`½-½`).
- **Overall vs. low-time calibration:** Temperature scaling (`T = 0.949`) improved validation log loss, cutting `<10 s` ECE nearly 3× (`0.0867 → 0.0308`) and `<30 s` ECE nearly 2× (`0.0579 → 0.0299`), while slightly raising overall ECE (`0.0128 → 0.0177`).
- **Model files (`*.joblib`)** are gitignored; reproduce them locally with step 3 above.
- **Next stage (Stage 2):** Scale training data beyond 10k games, run the `%eval` selection-bias audit (`src/data/bias_check.py`), add `MultiPV=2` position sharpness, and extend to Super-GM classical/rapid broadcasts with Move-40 cliffs and historical player time-trouble profiles.
