# SPEC — Favorita Benchmark Run (v1.2)

This is the machine-readable contract for the coding agent. The human-readable
canonical version is Favorita_Benchmark_Run_Spec_v1.docx. If they conflict, ask
the human.

## Objective
Build an automated forecasting pipeline for the Kaggle "Corporación Favorita
Grocery Sales Forecasting" competition. Validate via Kaggle late submission.
Target: private leaderboard NWRMSLE <= 0.52 (2018 winner ~0.509). Final run
must execute as ONE timed command on a free Kaggle notebook, raw data ->
submission.csv, and be publishable as a public notebook.

## Scope
One clean benchmark run. NOT a product. No UI, no API, no ingestion for
arbitrary schemas, no multi-tenant anything. Reject scope creep.

## Hard rules (non-negotiable)
1. LEAKAGE: every feature for a prediction at forecast origin T uses only data
   strictly before T. Single allowed exception: the competition-provided
   `onpromotion` values for the prediction window (legitimate: retailers know
   their own promo schedules). Document this exception wherever used.
2. PROTECTED DIRS: `/eval` (scorekeeper) and `/dataguard` (cutoff-enforcing
   data access layer) are written once, human-reviewed, then FROZEN. Never
   modify them. A git pre-commit hook must reject commits touching these paths.
   You write the hook in Stage 0.
3. SCOREKEEPER: computes NWRMSLE exactly per competition definition
   (log1p, perishable weight 1.25 else 1.0). Design metric as a plug-in
   (interface: metric(y_true, y_pred, weights) -> float); NWRMSLE is the only
   registered metric in this project. Backtest = replay of historical 16-day
   forecast origins.
4. EVERY increment ends with a backtest score appended to `results.csv`
   (columns: date, git_hash, description, local_score). No score, no merge.
5. A local score < 0.49 or any score far outside the stage band below is
   treated as a bug/leak alarm: stop, investigate, report to human. Never
   celebrate an anomalously good score.
6. Supervised operation only: work in increments, present diffs, wait for
   human review at each checkpoint. No long unattended loops.

## Environment
- Dev box: Linux, Pentium Silver, 12–16 GB RAM, NVMe. ALL development here,
  against a 2-store slice (build it in Stage 0). Never load the full dataset
  on this box.
- Memory discipline: parquet storage; downcast dtypes (float32, int16/int8);
  pandas category or int codes for store/item IDs; chunked CSV->parquet
  conversion.
- Optional mid-tier: HP i5 32GB for 10–15 store dry runs.
- Final run: Kaggle notebook (competition dataset attached, ~30GB RAM).
- Stack: Python, pandas/polars, LightGBM, statsforecast (baselines only).
  No GPU. No neural nets.

## Modeling decisions (fixed, do not relitigate)
- Engine: LightGBM, global model(s) across all series.
- Target: log1p(unit_sales), negatives clipped to 0.
- Sample weights: 1.25 for perishable items.
- Horizon: 16 per-lead-time models (winners' approach). Also benchmark one
  multi-output/single-model alternative; keep only if within noise of the
  16-model setup.
- Validation origins for backtest: at minimum 2017-07-26 and 2017-07-05
  (16-day windows preceding the test period), plus earlier origins if cheap.

## Stages (each = checkpoint with human review)
0. Foundation: CSV->parquet; 2-store dev slice; /dataguard; /eval; pre-commit
   hook; smoke tests. Expected score: n/a.
1. Naive baselines (seasonal naive same-weekday, moving average, zeros) via
   statsforecast or hand-rolled. Expected local: ~0.60–0.70.
2. Plain LightGBM: lags(1,7,14,28), day-of-week, promo flag. ~0.54–0.58.
3. Published feature set (one family per commit, score each batch):
   - Lags: t-1,7,14,21,28 + same-weekday lags
   - Rolling mean/median/std/min/max over 7,14,30,60,140d; promo-day and
     no-promo-day means computed separately
   - Trend: short-vs-long window diffs/ratios, recent slope
   - Promotions: current flag; trailing promo share 7/14/30d; days since last
     promo; count of promo days in prediction window (allowed exception)
   - Calendar: dow, dom, month; payday proximity (15th, month-end); national/
     regional/local holidays +/- flanking days; 2016-04 earthquake anomaly flag
   - Hierarchy aggregates: item-across-stores mean, store-across-items mean,
     family/class means, store cluster/city aggregates
   - Sparsity: days since first/last nonzero sale; zero-day share trailing
   - Optional externals (test, don't assume): oil level/trend, transactions
   Expected local: ~0.51–0.53.
   Stage 3 exit deliverable: exploration report for the human — plots of
   weekly pattern, payday spikes, holiday effects, promo lift by family.
4. Human hypothesis loop (standing process from Stage 3 on): human states an
   idea in plain language; you translate to feature(s), backtest, keep-or-kill,
   log result either way in results.csv.
5. Refinement: 16-model vs single-model comparison; modest hyperparameter
   search; optional 2–3 seed/feature-subset LightGBM blend. ~0.505–0.52.
6. Pruning: importance + ablation; drop features that don't pay; optimize
   wall-clock for the timed run. No score regression allowed.
7. Kaggle finale: port to notebook; verify dev-slice score reproduces; full
   timed run (one command); late submission; record public+private scores.
   Calibration rule: also submit one throwaway Stage-2-level model EARLY to
   verify local backtest tracks Kaggle scoring.

## Reference material (read before Stage 2)
- 1st place write-up: kaggle.com/c/favorita-grocery-sales-forecasting/discussion/47582
- 5th place code (MIT, design reference only, do not vendored-copy wholesale):
  github.com/LenzDu/Kaggle-Competition-Favorita
- Use these for feature definitions and window lengths; implement fresh in our
  pipeline style.

## Deliverables
- results.csv audit trail
- Kaggle notebook (public-ready) + submission scores
- One-page results summary (score vs 2018 top-5, wall-clock time, hardware,
  5-line method outline, honesty caveats: retrospective benchmark, published
  solutions existed, promo schedule provided by design)
