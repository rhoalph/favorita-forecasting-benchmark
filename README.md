# Favorita LGBM Pipeline

An automated, leakage-guarded LightGBM forecasting pipeline for the Kaggle "Corporación Favorita Grocery Sales Forecasting" competition, built under frozen evaluation controls and human-gated at every promotion.

## Result

| | |
|---|---|
| Private LB (NWRMSLE) | **0.52840** |
| Public LB (NWRMSLE) | 0.52800 |
| Leaderboard slot | 699 of 1,671 teams (top 42%, private LB) |
| Wall-clock | ~6h 02m end to end, free Kaggle CPU instance |

This is a late, retrospective submission and is not ranked on the official leaderboard.

> A domain-supervised, agent-built forecasting pipeline, governed by frozen evaluation and leakage controls, produced an officially scored Kaggle result that lands among teams of specialists who worked the problem for months. The pipeline mirrors the 2018 winning team's primary model (a per-lead-time LightGBM); the winning ensemble additionally used GPU-trained neural networks, which were deliberately excluded here to keep the run reproducible on free hardware.

## What this repository demonstrates

- Frozen evaluation and leakage controls (`/dataguard`, `/eval`) — written once, human-reviewed, then locked; a pre-commit hook rejects any commit touching them
- Local backtests across multiple historical forecast origins before any Kaggle submission
- A calibration submission followed by an official finale submission (score ladder: calibration 0.5341 → finale 0.5284), used to verify the local backtest tracked Kaggle's actual scoring
- Two rounds of adversarial review of the leakage contract and feature pipeline, with fixes committed and reconfirmed against an unchanged score
- Rule 7 exact-artifact discipline: the smoke test exercises the identical code path and feature set used in the timed finale run — no divergent "smoke mode" logic between what's tested and what's shipped
- Human gates on all promotions: every feature addition, hyperparameter choice, and pruning decision is logged in `results.csv` with a score delta, and any result within noise (|Δ| < 0.001) is reported as neutral rather than auto-decided

## What this repository does not claim

This is a workflow and governance demonstration with an externally scored result, informed by publicly available 2018 solution write-ups and labeled as such. It does not claim that:

- AI beat Kaggle
- it replaced data scientists
- the pipeline is production ready
- the result is near-winner or top-tier
- the workflow is an autonomous forecasting system

## Architecture

Per-lead-time LightGBM: 16 separate horizon models (h = 1…16 days), each trained on a rolling window of engineered features (lags, rolling statistics, trend, promotions, calendar, hierarchy aggregates, sparsity, and external oil/transactions signals), blended across 3 seeds.

This mirrors the 2018 winning team's primary model (`model_1`, a standalone per-lead-time LightGBM, which scored 0.511 private LB on its own). Their winning ensemble (0.509) additionally combined three GPU-trained neural nets (LSTM, WaveNet, seq2seq) on top of that model. The neural ensemble is deliberately excluded here, in favor of a CPU-only, fully reproducible single-model pipeline.

## Repository contents

```
dataguard/      Cutoff-enforcing data access layer (FROZEN) — the only sanctioned read path
eval/           Scorekeeper: NWRMSLE metric + backtest replay (FROZEN)
models/         Baseline and LightGBM model code (Stage 2/3)
runners/        Pipeline drivers — feature ablation, hyperparameter search, seed blending, Kaggle finale
notebooks/      Development and finale notebooks (calibration, Stage 7 finale, public release)
scripts/        CSV → parquet conversion, per-stage run scripts
tests/          Unit and smoke tests (dataguard, backtest, metrics, parquet-access lint)
deliverables/   Stage 7 one-pager: score ladder, method summary, honesty caveats, pruning log
results.csv     Full audit trail — every increment's backtest score and keep/kill decision
spec.md         The machine-readable project spec/contract this pipeline was built against
```

`data/`, `raw/`, and `kaggle_results/` are excluded from version control (competition data and generated large artifacts).

## Reproducibility

Competition data is not included in this repository — download it from the [Kaggle competition page](https://www.kaggle.com/c/favorita-grocery-sales-forecasting/data) (requires accepting competition rules).

The runnable, fork-and-execute version of this pipeline is published as a public Kaggle notebook: **[rhoalpha/favorita-lgbm-pipeline](https://www.kaggle.com/code/rhoalpha/favorita-lgbm-pipeline)**. It attaches the competition dataset directly and reproduces the finale run end to end on a free Kaggle CPU instance.

## License

MIT — see [LICENSE](LICENSE).
