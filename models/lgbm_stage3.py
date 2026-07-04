"""
Stage 3 — Family 3: Trend features (short-vs-long diffs/ratios + recent slope).

Adds 12 features to the 42 from Families 1-2 (54 total):
  Diffs (absolute trend):  rm7−rm14, rm7−rm30, rm7−rm60, rm14−rm60, rm30−rm140
  Ratios (relative trend): rm7/rm14, rm7/rm30, rm7/rm60, rm14/rm60, rm30/rm140
    Ratios clipped to [0, 5] to prevent outliers from dominating splits.
  Slopes (directional):    OLS slope of last 7 days, last 14 days.

Trend features capture whether recent demand is running above or below
historical norms — a useful signal for detecting recent ramp-ups and
declines that the rolling averages alone cannot express.

All trend features are derived from the same pre-origin window as the
rolling stats, with no future information.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb

from dataguard import load, load_items

# ── Family 3: Trend features ──────────────────────────────────────────────────
FAMILY: str = "F3-trend"
STAGE_DESCRIPTION: str = (
    "Stage 3-F3 trend(diffs/ratios rm7-14-30-60-140 + slope7 + slope14)"
)

LAGS: list[int] = [1, 7, 14, 21, 28, 35, 42, 49, 56]
HORIZON: int = 16
TRAIN_DAYS: int = 56

_ROLL_WINDOWS:  list[int] = [7, 14, 30, 60, 140]   # full stats
_COND_WINDOWS:  list[int] = [7, 14, 30]             # promo-conditional means

# History pad: must satisfy both lag56+HORIZON-1=71 AND 140d rolling+TRAIN_DAYS=211.
# Binding: 211.  n_dates = 267.
_HISTORY_PAD: int = 211

# onpromotion three-state encoding
PROMO_NA_CODE: float = 2.0   # "untracked" — pre-2014, distinct from False(0) / True(1)

LGB_PARAMS: dict = {
    "objective": "regression",
    "metric": "rmse",
    "n_estimators": 200,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbose": -1,
    "n_jobs": -1,
}

_ROLL_FEAT_NAMES: list[str] = (
    [f"rm{w}"       for w in _ROLL_WINDOWS]
  + [f"rmed{w}"     for w in _ROLL_WINDOWS]
  + [f"rstd{w}"     for w in _ROLL_WINDOWS]
  + [f"rmin{w}"     for w in _ROLL_WINDOWS]
  + [f"rmax{w}"     for w in _ROLL_WINDOWS]
  + [f"promo_mean{w}"   for w in _COND_WINDOWS]
  + [f"nopromo_mean{w}" for w in _COND_WINDOWS]
)

# Trend diffs, ratios, and slopes — all derived at the same pre-origin window.
_TREND_PAIRS: list[tuple[int, int]] = [(7, 14), (7, 30), (7, 60), (14, 60), (30, 140)]
_TREND_FEAT_NAMES: list[str] = (
    [f"d{a}_{b}" for a, b in _TREND_PAIRS]
  + [f"r{a}_{b}" for a, b in _TREND_PAIRS]
  + ["slope7", "slope14"]
)

FEATURE_NAMES: list[str] = (
    [f"lag{k}" for k in LAGS]
    + ["dow", "onpromotion"]
    + _ROLL_FEAT_NAMES
    + _TREND_FEAT_NAMES
)


def _rolling_train_mats(
    sales: np.ndarray, promo: np.ndarray
) -> dict[str, np.ndarray]:
    """
    Precompute rolling stat matrices for training.

    Returns dict: name → (n_pairs, n_dates) float32 where value at [p, j]
    is the statistic of sales[p, j-w : j] (window ending strictly BEFORE j).
    This matches the information available at forecast origin j.
    """
    n_pairs, n_dates = sales.shape
    # Transpose: pandas rolling operates along rows (axis=0).
    s = pd.DataFrame(sales.T)  # (n_dates, n_pairs)

    promo_mask = (promo == 1.0).astype("float32")  # PROMO_NA_CODE=2 → not promo
    pm = pd.DataFrame(promo_mask.T)
    ps = pd.DataFrame((sales * promo_mask).T)
    nm = pd.DataFrame((1.0 - promo_mask).T)        # 1 where promo=0 (no-promo day)
    ns = pd.DataFrame((sales * (1.0 - promo_mask)).T)

    out: dict[str, np.ndarray] = {}

    for w in _ROLL_WINDOWS:
        r = s.rolling(w, min_periods=1)
        # .shift(1): shift results forward so position j holds the stat of [j-w, j)
        out[f"rm{w}"]   = r.mean().shift(1).fillna(0.0).values.T.astype("float32")
        out[f"rmed{w}"] = r.median().shift(1).fillna(0.0).values.T.astype("float32")
        std = r.std(ddof=1).shift(1).fillna(0.0)
        out[f"rstd{w}"] = std.values.T.astype("float32")
        out[f"rmin{w}"] = r.min().shift(1).fillna(0.0).values.T.astype("float32")
        out[f"rmax{w}"] = r.max().shift(1).fillna(0.0).values.T.astype("float32")

    for w in _COND_WINDOWS:
        p_sum = ps.rolling(w, min_periods=1).sum().shift(1).fillna(0.0).values.T.astype("float32")
        p_cnt = pm.rolling(w, min_periods=1).sum().shift(1).fillna(0.0).values.T.astype("float32")
        out[f"promo_mean{w}"] = np.where(p_cnt > 0, p_sum / (p_cnt + 1e-9), 0.0).astype("float32")

        n_sum = ns.rolling(w, min_periods=1).sum().shift(1).fillna(0.0).values.T.astype("float32")
        n_cnt = nm.rolling(w, min_periods=1).sum().shift(1).fillna(0.0).values.T.astype("float32")
        out[f"nopromo_mean{w}"] = np.where(n_cnt > 0, n_sum / (n_cnt + 1e-9), 0.0).astype("float32")

    # ── Trend: diffs, ratios, slopes ─────────────────────────────────────────
    _eps = 1e-9

    for a, b in _TREND_PAIRS:
        rm_a = out[f"rm{a}"]
        rm_b = out[f"rm{b}"]
        out[f"d{a}_{b}"] = (rm_a - rm_b).astype("float32")
        out[f"r{a}_{b}"] = np.clip(rm_a / (rm_b + _eps), 0.0, 5.0).astype("float32")

    for sw in [7, 14]:
        x_s = np.arange(sw, dtype="float32") - (sw - 1) / 2.0   # centred
        x2  = float((x_s ** 2).sum())
        slope_m = np.zeros((n_pairs, n_dates), dtype="float32")
        for j in range(sw, n_dates):
            win = sales[:, j - sw : j]   # (n_pairs, sw) — strictly before j
            slope_m[:, j] = (win * x_s).sum(axis=1) / x2
        out[f"slope{sw}"] = slope_m

    return out


def _rolling_inf_vecs(
    sales: np.ndarray, promo: np.ndarray, n_dates: int
) -> dict[str, np.ndarray]:
    """
    Compute rolling stats at the forecast origin (= cutoff) for inference.
    Uses the last w columns of the pivot (= last w days before cutoff).
    Returns dict: name → (n_pairs,) float32.
    """
    promo_mask = (promo == 1.0).astype("float32")
    out: dict[str, np.ndarray] = {}

    for w in _ROLL_WINDOWS:
        sl = sales[:, max(0, n_dates - w) : n_dates]  # (n_pairs, ≤w)
        out[f"rm{w}"]   = sl.mean(axis=1).astype("float32")
        out[f"rmed{w}"] = np.median(sl, axis=1).astype("float32")
        out[f"rstd{w}"] = (
            np.nan_to_num(sl.std(axis=1, ddof=1), nan=0.0).astype("float32")
            if sl.shape[1] > 1 else np.zeros(sl.shape[0], "float32")
        )
        out[f"rmin{w}"] = sl.min(axis=1).astype("float32")
        out[f"rmax{w}"] = sl.max(axis=1).astype("float32")

    for w in _COND_WINDOWS:
        sl  = sales[:, max(0, n_dates - w) : n_dates]
        pm  = promo_mask[:, max(0, n_dates - w) : n_dates]
        nm  = (1.0 - pm)
        p_cnt = pm.sum(axis=1)
        n_cnt = nm.sum(axis=1)
        out[f"promo_mean{w}"]   = np.where(p_cnt > 0, (sl * pm).sum(axis=1) / (p_cnt + 1e-9), 0.0).astype("float32")
        out[f"nopromo_mean{w}"] = np.where(n_cnt > 0, (sl * nm).sum(axis=1) / (n_cnt + 1e-9), 0.0).astype("float32")

    # ── Trend: diffs, ratios, slopes ─────────────────────────────────────────
    _eps = 1e-9
    for a, b in _TREND_PAIRS:
        rm_a = out[f"rm{a}"]
        rm_b = out[f"rm{b}"]
        out[f"d{a}_{b}"] = (rm_a - rm_b).astype("float32")
        out[f"r{a}_{b}"] = np.clip(rm_a / (rm_b + _eps), 0.0, 5.0).astype("float32")

    for sw in [7, 14]:
        x_s = np.arange(sw, dtype="float32") - (sw - 1) / 2.0
        x2  = float((x_s ** 2).sum())
        sl  = sales[:, max(0, n_dates - sw) : n_dates]   # (n_pairs, sw)
        out[f"slope{sw}"] = ((sl * x_s).sum(axis=1) / x2).astype("float32")

    return out


def _promo_float(col: pd.Series) -> np.ndarray:
    """Encode boolean/NA onpromotion: True→1.0, False→0.0, NA→PROMO_NA_CODE."""
    not_na = col.notna().values
    vals   = col.fillna(False).astype(bool).values
    result = np.full(len(col), PROMO_NA_CODE, dtype="float32")
    result[not_na & vals]  = 1.0
    result[not_na & ~vals] = 0.0
    return result


def lgbm_stage3(
    cutoff: pd.Timestamp,
    horizon_dates: pd.DatetimeIndex,
    dev: bool = True,
) -> pd.DataFrame:
    """
    Train 16 per-lead-time LightGBM models and return predictions.

    Compatible with eval.backtest.backtest() signature:
      returns DataFrame[store_nbr, item_nbr, date, unit_sales_pred].
    """
    cutoff = pd.Timestamp(cutoff)

    # ── 1. load data ──────────────────────────────────────────────────────────
    train_df = load("train", cutoff=cutoff, dev=dev)
    items_df  = load_items(dev=dev)
    # EXCEPTION 1 (dataguard v1.0): test.csv onpromotion — covers submission window.
    test_df   = load("test", dev=dev, allow_future=True)
    # EXCEPTION 3 (dataguard v1.1): train future promo for backtest horizons.
    # Empty when cutoff >= train end date (submission path).
    train_future_df = load("train", cutoff=cutoff, dev=dev, allow_future=True)

    perishable_items: set = set(
        items_df.loc[items_df["perishable"] == 1, "item_nbr"]
    )

    scoring_pairs = (
        test_df[["store_nbr", "item_nbr"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    n_pairs = len(scoring_pairs)
    pair_mi = pd.MultiIndex.from_frame(scoring_pairs)

    # ── 2. build pivot matrices ───────────────────────────────────────────────
    history_days = TRAIN_DAYS + _HISTORY_PAD   # 127
    pivot_start  = cutoff - pd.Timedelta(days=history_days)
    pivot_dates  = pd.date_range(pivot_start, cutoff - pd.Timedelta(days=1), freq="D")
    n_dates      = len(pivot_dates)   # 127

    train_df = train_df.copy()
    train_df["unit_sales"] = train_df["unit_sales"].clip(lower=0.0)
    train_df["onpromo_f"]  = _promo_float(train_df["onpromotion"])

    train_win = train_df[train_df["date"] >= pivot_start].merge(
        scoring_pairs, on=["store_nbr", "item_nbr"]
    )

    def _pivot(col: str, default: float = 0.0) -> np.ndarray:
        """(n_pairs, n_dates) float32; missing cells → default."""
        agg = "sum" if col == "unit_sales" else "max"
        wide = (
            train_win.pivot_table(
                index=["store_nbr", "item_nbr"],
                columns="date",
                values=col,
                aggfunc=agg,
            )
            .reindex(index=pair_mi, columns=pivot_dates, fill_value=default)
            .fillna(default)
            .astype("float32")
        )
        return wide.values

    sales_mat = _pivot("unit_sales", default=0.0)
    # default=0.0: pairs absent from train_win on a date are treated as no-promo,
    # NOT as PROMO_NA_CODE.  PROMO_NA_CODE is reserved for actual rows in train.csv
    # where onpromotion IS NULL (pre-2014 untracked regime).  Using PROMO_NA_CODE
    # as the absent-pair default would leak future transaction status: the model
    # would learn "PROMO_NA_CODE → y=0" from training, then at inference the
    # absence of a pair in train_future_df would be an illicit zero-sales signal.
    promo_mat = _pivot("onpromo_f",  default=0.0)

    pair_weights = np.array(
        [1.25 if item in perishable_items else 1.0
         for _, item in scoring_pairs.itertuples(index=False)],
        dtype="float32",
    )

    # ── 2b. precompute rolling stat matrices ──────────────────────────────────
    roll_train = _rolling_train_mats(sales_mat, promo_mat)

    # ── 3. train 16 per-lead-time models ──────────────────────────────────────
    # For model h (prediction day = origin + h − 1):
    #   lag-k feature = sales[origin − k] = sales_mat[:, t_idx − (h + k − 1)]
    # Constraint: t_idx − (h + max_lag − 1) ≥ 0  →  t_start = max(h + 71, n_dates − 56)
    models: list[lgb.LGBMRegressor | None] = []
    max_lag_offset = max(LAGS) - 1   # 55

    for h in range(1, HORIZON + 1):
        t_start = max(h + max_lag_offset, n_dates - TRAIN_DAYS)
        t_idx   = np.arange(t_start, n_dates)
        n_valid = len(t_idx)

        if n_valid < 2:
            models.append(None)
            continue

        y = np.log1p(sales_mat[:, t_idx]).flatten()

        lag_feats = [sales_mat[:, t_idx - (h + k - 1)].flatten() for k in LAGS]

        target_dows = pivot_dates[t_idx].dayofweek.values.astype("float32")
        dow     = np.tile(target_dows, n_pairs)
        onpromo = promo_mat[:, t_idx].flatten()
        w       = np.repeat(pair_weights, n_valid)

        # Rolling + trend features at the training origin = t_idx − (h − 1)
        origs = t_idx - (h - 1)   # (n_valid,) origin column indices
        roll_feats  = [roll_train[name][:, origs].flatten() for name in _ROLL_FEAT_NAMES]
        trend_feats = [roll_train[name][:, origs].flatten() for name in _TREND_FEAT_NAMES]

        X = np.column_stack(lag_feats + [dow, onpromo] + roll_feats + trend_feats)

        clf = lgb.LGBMRegressor(**LGB_PARAMS)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(X, y, sample_weight=w, feature_name=FEATURE_NAMES)
        models.append(clf)

    # ── 4. inference ──────────────────────────────────────────────────────────
    # Lag-k at cutoff: column (n_dates − k) in the pivot.
    lag_base = np.column_stack([sales_mat[:, n_dates - k] for k in LAGS])

    # Rolling features at inference (computed from the full pivot up to cutoff)
    roll_inf = _rolling_inf_vecs(sales_mat, promo_mat, n_dates)

    # Promo lookup: EXCEPTION 3 (backtest) → EXCEPTION 1 (submission) → PROMO_NA_CODE
    def _build_promo_lkp(df: pd.DataFrame) -> dict:
        if df.empty:
            return {}
        tmp = df.copy()
        tmp["promo_f"] = _promo_float(tmp["onpromotion"])
        return tmp.set_index(["store_nbr", "item_nbr", "date"])["promo_f"].to_dict()

    train_promo_lkp = _build_promo_lkp(train_future_df)
    test_promo_lkp  = _build_promo_lkp(test_df)

    def _promo_at(store, item, date) -> float:
        key = (store, item, date)
        # Priority: EXCEPTION 3 (backtest) → EXCEPTION 1 (submission) → 0.0.
        # Absent pairs default to 0.0 (not PROMO_NA_CODE) so that the absence
        # of a row in train_future_df cannot be used as a zero-sales signal.
        v = train_promo_lkp.get(key)
        if v is not None:
            return float(v)
        return float(test_promo_lkp.get(key, 0.0))

    pairs_list = list(scoring_pairs.itertuples(index=False, name=None))

    pred_chunks: list[pd.DataFrame] = []
    for h, clf in enumerate(models, start=1):
        d = horizon_dates[h - 1]
        dow_val = float(d.dayofweek)

        onpromo_inf = np.array(
            [_promo_at(s, i, d) for s, i in pairs_list],
            dtype="float32",
        )
        roll_inf_feats  = [roll_inf[name] for name in _ROLL_FEAT_NAMES]
        trend_inf_feats = [roll_inf[name] for name in _TREND_FEAT_NAMES]
        X_inf = np.column_stack([
            lag_base,
            np.full(n_pairs, dow_val, dtype="float32"),
            onpromo_inf,
        ] + roll_inf_feats + trend_inf_feats)

        if clf is None:
            preds = np.zeros(n_pairs, dtype="float32")
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                preds = np.maximum(
                    np.expm1(clf.predict(X_inf)), 0.0
                ).astype("float32")

        pred_chunks.append(pd.DataFrame({
            "store_nbr":       [s for s, _ in pairs_list],
            "item_nbr":        [i for _, i in pairs_list],
            "date":            d,
            "unit_sales_pred": preds,
        }))

    return pd.concat(pred_chunks, ignore_index=True)


def feature_importances_avg(models: list) -> pd.Series:
    """Average gain importance across all non-None trained models."""
    valid = [m for m in models if m is not None]
    if not valid:
        return pd.Series(dtype=float)
    fi_stack = np.vstack(
        [m.booster_.feature_importance(importance_type="gain") for m in valid]
    )
    return pd.Series(fi_stack.mean(axis=0), index=FEATURE_NAMES).sort_values(
        ascending=False
    )
