"""
Stage 3 — Family 9: Family promo lift.

Adds 1 feature to the 81 from Families 1-8 (82 total).

  family_promo_lift:
    Per-family ratio of mean unit_sales on-promotion vs off-promotion,
    computed from the full pre-cutoff training history (excluding pre-2014
    rows where onpromotion was untracked).  Clipped to [0.1, 10.0].
    A constant scalar per (store, item) pair across all horizon dates.

    Motivation: exploration report §05 shows lift varies ×0.42–×2.07 across
    families (BABY CARE to LAWN AND GARDEN).  Families with below-1 lift
    (clearance dynamics) differ systematically from high-lift families.
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb

from dataguard import load, load_items, load_stores

# ── Family 8: External features ───────────────────────────────────────────────
FAMILY: str = "F9-family-promo-lift"
STAGE_DESCRIPTION: str = (
    "Stage 3-F9 family_promo_lift(on/off ratio from pre-cutoff history)"
)

LAGS: list[int] = [1, 7, 14, 21, 28, 35, 42, 49, 56]
HORIZON: int = 16
TRAIN_DAYS: int = 56

_ROLL_WINDOWS:         list[int] = [7, 14, 30, 60, 140]   # full stats
_COND_WINDOWS:         list[int] = [7, 14, 30]             # promo-conditional means
_PROMO_SHARE_WINDOWS:  list[int] = [7, 14, 30]             # F4: trailing promo rate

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

_F4_FEAT_NAMES: list[str] = (
    [f"promo_share{w}" for w in _PROMO_SHARE_WINDOWS]
    + ["days_since_promo"]
    + ["promo_count_fwd16"]
)

_F5_FEAT_NAMES: list[str] = [
    "dom", "month", "days_to_payday",
    "is_nat_holiday", "days_to_nat_hol", "days_since_nat_hol",
    "is_earthquake",
    "is_regional_holiday", "is_local_holiday",
]

_F6_FEAT_NAMES: list[str] = [
    "store_agg_rm30", "item_agg_rm30",
    "family_agg_rm30", "class_agg_rm30", "cluster_agg_rm30",
]

_F7_ZERO_WINDOWS: list[int] = [30, 140]
_F7_FEAT_NAMES: list[str] = (
    ["days_since_first_sale", "days_since_last_sale"]
    + [f"zero_share{w}" for w in _F7_ZERO_WINDOWS]
)

_F8_FEAT_NAMES: list[str] = [
    "oil_rm30", "oil_r7_30",
    "txn_rm30", "txn_r7_30",
]

_F9_FEAT_NAMES: list[str] = ["family_promo_lift"]

FEATURE_NAMES: list[str] = (
    [f"lag{k}" for k in LAGS]
    + ["dow", "onpromotion"]
    + _ROLL_FEAT_NAMES
    + _TREND_FEAT_NAMES
    + _F4_FEAT_NAMES
    + _F5_FEAT_NAMES
    + _F6_FEAT_NAMES
    + _F7_FEAT_NAMES
    + _F8_FEAT_NAMES
    + _F9_FEAT_NAMES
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

    # ── F4: Promo share — fraction of trailing w days on promotion (pre-origin) ─
    for w in _PROMO_SHARE_WINDOWS:
        out[f"promo_share{w}"] = (
            pm.rolling(w, min_periods=1).mean().shift(1).fillna(0.0)
            .values.T.astype("float32")
        )

    # ── F4: Days since last promo (pre-origin) ───────────────────────────────
    # Value at [p, j] = j minus last position k < j where promo==1, capped at TRAIN_DAYS.
    row_ix = np.where(
        pm.values == 1.0,
        np.arange(n_dates, dtype="float64").reshape(-1, 1),  # (n_dates, 1) broadcasts
        np.nan,
    )
    last_promo = pd.DataFrame(row_ix).ffill().shift(1)  # strictly before j
    curr = np.arange(n_dates, dtype="float64").reshape(-1, 1)
    dsp = curr - last_promo.values
    dsp = np.where(np.isnan(dsp), float(TRAIN_DAYS), dsp)
    out["days_since_promo"] = np.clip(dsp, 0.0, float(TRAIN_DAYS)).T.astype("float32")

    # ── F7: Sparsity ──────────────────────────────────────────────────────────
    nonzero = (sales > 0)   # (n_pairs, n_dates) bool
    j_idx   = np.arange(n_dates, dtype="float64")

    # days_since_first_sale[p, j]: strictly before j
    has_any   = nonzero.any(axis=1)   # (n_pairs,)
    first_pos = np.where(has_any, np.argmax(nonzero, axis=1), n_dates).astype("float64")
    dsf = np.where(
        first_pos[:, None] < j_idx[None, :],
        j_idx[None, :] - first_pos[:, None],
        j_idx[None, :],
    )
    out["days_since_first_sale"] = np.clip(dsf, 0, n_dates).astype("float32")

    # days_since_last_sale[p, j]: last nonzero strictly before j, cap TRAIN_DAYS
    last_pos_mat = (
        pd.DataFrame(np.where(nonzero.T, j_idx[:, None], np.nan))
        .ffill().shift(1).values.T   # (n_pairs, n_dates)
    )
    dsl = np.where(
        np.isnan(last_pos_mat),
        float(TRAIN_DAYS),
        j_idx[None, :] - last_pos_mat,
    )
    out["days_since_last_sale"] = np.clip(dsl, 0, TRAIN_DAYS).astype("float32")

    # zero_share: fraction of trailing w days with zero sales (pre-origin)
    zi = pd.DataFrame((sales == 0).astype("float32").T)   # (n_dates, n_pairs)
    for w in _F7_ZERO_WINDOWS:
        out[f"zero_share{w}"] = (
            zi.rolling(w, min_periods=1).mean().shift(1).fillna(1.0)
            .values.T.astype("float32")
        )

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

    # ── F4: Promo share (inference) ───────────────────────────────────────────
    for w in _PROMO_SHARE_WINDOWS:
        pm_w = promo_mask[:, max(0, n_dates - w) : n_dates]
        out[f"promo_share{w}"] = pm_w.mean(axis=1).astype("float32")

    # ── F4: Days since last promo (inference) ─────────────────────────────────
    # n_dates columns → last column is "yesterday" relative to cutoff.
    # days_since = (n_dates - 1 - last_promo_pos) + 1 = n_dates - last_promo_pos.
    has_promo = promo_mask.any(axis=1)                         # (n_pairs,) bool
    k_from_right = np.argmax(promo_mask[:, ::-1], axis=1)     # 0 → yesterday was promo
    dsp_inf = np.where(has_promo, 1 + k_from_right, TRAIN_DAYS)
    out["days_since_promo"] = np.clip(dsp_inf, 0, TRAIN_DAYS).astype("float32")
    # NOTE: promo_count_fwd16 requires horizon_dates; computed in lgbm_stage3().

    # ── F7: Sparsity (inference) ──────────────────────────────────────────────
    nonzero_inf = (sales > 0)   # (n_pairs, n_dates)
    has_any_inf = nonzero_inf.any(axis=1)

    first_pos_inf = np.where(has_any_inf, np.argmax(nonzero_inf, axis=1), n_dates)
    out["days_since_first_sale"] = np.clip(
        np.where(has_any_inf, n_dates - first_pos_inf, n_dates).astype("float32"),
        0, n_dates,
    )

    # k_from_right_sale: 0 → yesterday was a nonzero sale
    k_from_right_sale = np.argmax(nonzero_inf[:, ::-1], axis=1)
    out["days_since_last_sale"] = np.clip(
        np.where(has_any_inf, 1 + k_from_right_sale, TRAIN_DAYS).astype("float32"),
        0, TRAIN_DAYS,
    )

    for w in _F7_ZERO_WINDOWS:
        sl = sales[:, max(0, n_dates - w) : n_dates]
        out[f"zero_share{w}"] = (sl == 0).mean(axis=1).astype("float32")

    return out


# ── F5: Calendar helpers ─────────────────────────────────────────────────────
_HOL_TYPES    = frozenset({"Holiday", "Transfer", "Additional", "Bridge"})
_QUAKE_START  = pd.Timestamp("2016-04-16").date()
_QUAKE_END    = pd.Timestamp("2016-05-16").date()
_HOL_DIST_CAP = 5   # max days reported to/from nearest national holiday


def _load_holiday_sets(hol: pd.DataFrame) -> tuple[set, set, set]:
    """
    Parse holidays DataFrame into three frozensets used by calendar features.
    Returns: (nat_set, reg_set, loc_set).
      nat_set: {date} — national holiday observances
      reg_set: {(locale_name, date)} — regional holiday observances
      loc_set: {(locale_name, date)} — local holiday observances
    Earthquake Events are excluded (flagged via _QUAKE_START/_QUAKE_END instead).
    """
    obs = hol[hol["type"].isin(_HOL_TYPES)]
    nat_set = set(obs[obs["locale"] == "National"]["date"].dt.date)
    reg = obs[obs["locale"] == "Regional"]
    reg_set = set(zip(reg["locale_name"].astype(str), reg["date"].dt.date))
    loc = obs[obs["locale"] == "Local"]
    loc_set = set(zip(loc["locale_name"].astype(str), loc["date"].dt.date))
    return nat_set, reg_set, loc_set


def _nat_hol_dists(
    dates: pd.DatetimeIndex, nat_set: set, cap: int = _HOL_DIST_CAP
) -> tuple[np.ndarray, np.ndarray]:
    """
    For each date return (days_to_next_holiday, days_since_last_holiday).
    Both capped at `cap`.  Value = cap when no holiday found within cap days.
    Uses ordinal arithmetic for speed; O(n × log H) via searchsorted.
    """
    nat_ord = np.array(sorted(d.toordinal() for d in nat_set))
    d_ord   = np.array([d.date().toordinal() for d in dates])
    n = len(d_ord)

    idx = np.searchsorted(nat_ord, d_ord)  # insertion point in sorted nat_ord

    # days to next: nat_ord[idx] - d_ord (idx < len → holiday exists at or after d)
    days_to = np.full(n, float(cap), dtype="float32")
    has_next = idx < len(nat_ord)
    days_to[has_next] = np.minimum(
        (nat_ord[idx[has_next]] - d_ord[has_next]).astype("float32"), cap
    )

    # days since last: d_ord - nat_ord[idx-1] (idx > 0 → holiday exists at or before d)
    days_from = np.full(n, float(cap), dtype="float32")
    has_prev = idx > 0
    days_from[has_prev] = np.minimum(
        (d_ord[has_prev] - nat_ord[idx[has_prev] - 1]).astype("float32"), cap
    )

    return days_to, days_from


def _payday_prox(dates: pd.DatetimeIndex, cap: int = 7) -> np.ndarray:
    """Min(|dom−1|, |dom−15|, last_day−dom) for each date, capped at cap."""
    out = np.empty(len(dates), dtype="float32")
    for i, d in enumerate(dates):
        dom  = d.day
        last = d.days_in_month
        out[i] = float(min(dom - 1, abs(dom - 15), last - dom, cap))
    return out


def _hier_agg_mat(mat: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """
    (n_pairs, n_dates): value at [p, j] = mean(mat[peers, j]) where peers share groups[p].
    Singleton groups get their own value (no information leakage — the value equals mat[p]).
    """
    out = np.empty_like(mat)
    for g in pd.unique(groups):
        mask = groups == g
        out[mask] = mat[mask].mean(axis=0, keepdims=True)
    return out


def _hier_agg_vec(vec: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """(n_pairs,): value at [p] = mean(vec[peers]) where peers share groups[p]."""
    out = np.empty_like(vec)
    for g in pd.unique(groups):
        mask = groups == g
        out[mask] = vec[mask].mean()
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

    # ── 2c. F5: Calendar precomputation ──────────────────────────────────────────
    hol_df    = load("holidays", dev=dev, allow_future=True)
    stores_df = load_stores(dev=dev)
    nat_set, reg_set, loc_set = _load_holiday_sets(hol_df)
    store_city  = stores_df.set_index("store_nbr")["city"].to_dict()
    store_state = stores_df.set_index("store_nbr")["state"].to_dict()

    # Scalar calendar vectors over pivot_dates (n_dates,)
    pivot_dom    = pivot_dates.day.values.astype("float32")
    pivot_month  = pivot_dates.month.values.astype("float32")
    pivot_payday = _payday_prox(pivot_dates)
    pivot_nat_hol = np.array([1.0 if d.date() in nat_set else 0.0 for d in pivot_dates], "float32")
    pivot_quake   = np.array(
        [1.0 if _QUAKE_START <= d.date() <= _QUAKE_END else 0.0 for d in pivot_dates], "float32"
    )
    pivot_days_to, pivot_days_from = _nat_hol_dists(pivot_dates, nat_set)

    # Per-pair store holiday arrays (n_pairs, n_dates) — identical within same store
    _unique_stores = scoring_pairs["store_nbr"].unique()
    _store_reg = {
        s: np.array([1.0 if (store_state[s], d.date()) in reg_set else 0.0 for d in pivot_dates], "float32")
        for s in _unique_stores
    }
    _store_loc = {
        s: np.array([1.0 if (store_city[s], d.date()) in loc_set else 0.0 for d in pivot_dates], "float32")
        for s in _unique_stores
    }
    pair_stores_arr = scoring_pairs["store_nbr"].values
    pair_reg_hol = np.vstack([_store_reg[s] for s in pair_stores_arr])   # (n_pairs, n_dates)
    pair_loc_hol = np.vstack([_store_loc[s] for s in pair_stores_arr])   # (n_pairs, n_dates)

    # ── 2d. F6: Hierarchy aggregate matrices ──────────────────────────────────
    # Group means of rm30 at each hierarchy level; same pre-origin guarantee as rm30.
    grp_store   = scoring_pairs["store_nbr"].values
    grp_item    = scoring_pairs["item_nbr"].values
    grp_family  = scoring_pairs["item_nbr"].map(
        items_df.set_index("item_nbr")["family"]
    ).values
    grp_class   = scoring_pairs["item_nbr"].map(
        items_df.set_index("item_nbr")["class"]
    ).values
    grp_cluster = scoring_pairs["store_nbr"].map(
        stores_df.set_index("store_nbr")["cluster"]
    ).values
    rm30_mat = roll_train["rm30"]
    hier_mats = {
        "store_agg_rm30":   _hier_agg_mat(rm30_mat, grp_store),
        "item_agg_rm30":    _hier_agg_mat(rm30_mat, grp_item),
        "family_agg_rm30":  _hier_agg_mat(rm30_mat, grp_family),
        "class_agg_rm30":   _hier_agg_mat(rm30_mat, grp_class),
        "cluster_agg_rm30": _hier_agg_mat(rm30_mat, grp_cluster),
    }

    # ── 2g. F8: External feature matrices (oil + transactions) ──────────────────
    # Oil: global scalar series; NaN (weekends/holidays) forward-filled then backward-filled.
    oil_raw = (
        load("oil", cutoff=cutoff, dev=dev)
        .set_index("date")["dcoilwtico"]
        .reindex(pivot_dates)
        .ffill().bfill()
        .fillna(50.0)   # fallback — shouldn't be reached in 2017 window
        .values.astype("float32")
    )
    _oil_s       = pd.Series(oil_raw)
    # shift(1) makes rm30[t] = trailing mean ending at t-1 (strictly pre-origin).
    # ffill() rather than bfill() so the boundary NaN at position 0 is filled
    # from before (earliest known value), not from position 1 (a future value).
    _oil_rm30_v  = _oil_s.rolling(30, min_periods=1).mean().shift(1).ffill().fillna(oil_raw[0]).values.astype("float32")
    _oil_rm7_v   = _oil_s.rolling(7,  min_periods=1).mean().shift(1).ffill().fillna(oil_raw[0]).values.astype("float32")
    _oil_r7_30_v = np.clip(_oil_rm7_v / (_oil_rm30_v + 1e-9), 0.0, 5.0).astype("float32")
    f8_oil_rm30_mat  = np.tile(_oil_rm30_v,  (n_pairs, 1))
    f8_oil_r7_30_mat = np.tile(_oil_r7_30_v, (n_pairs, 1))

    # Transactions: per-store daily counts; missing dates forward-filled then zero-filled.
    txn_raw = load("transactions", cutoff=cutoff, dev=dev)
    _ust = scoring_pairs["store_nbr"].unique()   # unique stores in dev slice
    txn_wide = (
        txn_raw.pivot_table(index="store_nbr", columns="date", values="transactions", aggfunc="sum")
        .reindex(index=_ust, columns=pivot_dates)
        .ffill(axis=1).fillna(0.0)
        .astype("float32")
    )
    _ust_pos = {s: i for i, s in enumerate(_ust)}
    _pair_spos = np.array([_ust_pos[s] for s in scoring_pairs["store_nbr"].values])
    _txn_rm30_store = np.zeros((len(_ust), n_dates), dtype="float32")
    _txn_rm7_store  = np.zeros_like(_txn_rm30_store)
    for _si in range(len(_ust)):
        _ts = pd.Series(txn_wide.iloc[_si].values)
        _txn_rm30_store[_si] = _ts.rolling(30, min_periods=1).mean().shift(1).fillna(0.0).values
        _txn_rm7_store[_si]  = _ts.rolling(7,  min_periods=1).mean().shift(1).fillna(0.0).values
    f8_txn_rm30_mat  = _txn_rm30_store[_pair_spos]   # (n_pairs, n_dates)
    f8_txn_r7_30_mat = np.clip(
        _txn_rm7_store[_pair_spos] / (_txn_rm30_store[_pair_spos] + 1e-9), 0.0, 5.0
    ).astype("float32")

    f8_mats: dict[str, np.ndarray] = {
        "oil_rm30":  f8_oil_rm30_mat,
        "oil_r7_30": f8_oil_r7_30_mat,
        "txn_rm30":  f8_txn_rm30_mat,
        "txn_r7_30": f8_txn_r7_30_mat,
    }

    # ── 2h. F9: Family promo lift ──────────────────────────────────────────────
    # Ratio of mean unit_sales on-promo vs off-promo from pre-cutoff history.
    # Excludes pre-2014 rows (onpromotion untracked = NaN → onpromo_f = 2.0).
    _lift_source = train_df[train_df["onpromotion"].notna()].merge(
        items_df[["item_nbr", "family"]], on="item_nbr", how="left"
    )
    _lift_grp = (
        _lift_source.groupby(["family", "onpromotion"])["unit_sales"]
        .mean()
        .unstack(fill_value=np.nan)
    )
    _family_lift_map: dict = {}
    for _fam in _lift_grp.index:
        _off = _lift_grp.loc[_fam].get(False, np.nan)
        _on  = _lift_grp.loc[_fam].get(True,  np.nan)
        if np.isnan(float(_off)) or float(_off) < 0.01 or np.isnan(float(_on)):
            _family_lift_map[_fam] = 1.0
        else:
            _family_lift_map[_fam] = float(np.clip(float(_on) / float(_off), 0.1, 10.0))
    _pair_families = scoring_pairs["item_nbr"].map(
        items_df.set_index("item_nbr")["family"]
    ).values
    f9_lift_vec = np.array(
        [_family_lift_map.get(f, 1.0) for f in _pair_families], dtype="float32"
    )
    f9_lift_mat = np.tile(f9_lift_vec[:, np.newaxis], (1, n_dates))   # (n_pairs, n_dates)

    # ── 2e. precompute forward promo count (F4 ALLOWED EXCEPTION) ─────────────
    # promo_fwd16[p, j] = count of promo days in promo_mat[p, j : j+HORIZON].
    # For training origins within the pivot, uses actual promo_mat values.
    # For origins near pivot end, window is truncated (defaults to 0 for missing days).
    # This is the competition-provided future onpromotion — never unit_sales.
    promo_cs = np.cumsum(promo_mat, axis=1)   # (n_pairs, n_dates) prefix sums
    end_idx  = np.minimum(np.arange(n_dates) + HORIZON, n_dates) - 1  # (n_dates,)
    promo_fwd16_mat = promo_cs[:, end_idx].astype("float32")
    start_prefix = np.zeros((n_pairs, n_dates), dtype="float32")
    start_prefix[:, 1:] = promo_cs[:, :-1]
    promo_fwd16_mat = (promo_fwd16_mat - start_prefix).astype("float32")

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
        # F4: promo_share*, days_since_promo from roll_train; promo_count_fwd16 from promo_fwd16_mat
        f4_feats = (
            [roll_train[f"promo_share{ps}"][:, origs].flatten() for ps in _PROMO_SHARE_WINDOWS]
            + [roll_train["days_since_promo"][:, origs].flatten()]
            + [promo_fwd16_mat[:, origs].flatten()]
        )

        # F5: Calendar features at TARGET dates (pivot_dates[t_idx])
        f5_feats = [
            np.tile(pivot_dom[t_idx],    n_pairs),
            np.tile(pivot_month[t_idx],  n_pairs),
            np.tile(pivot_payday[t_idx], n_pairs),
            np.tile(pivot_nat_hol[t_idx], n_pairs),
            np.tile(pivot_days_to[t_idx], n_pairs),
            np.tile(pivot_days_from[t_idx], n_pairs),
            np.tile(pivot_quake[t_idx],  n_pairs),
            pair_reg_hol[:, t_idx].flatten(),
            pair_loc_hol[:, t_idx].flatten(),
        ]

        f6_feats = [hier_mats[name][:, origs].flatten() for name in _F6_FEAT_NAMES]
        f7_feats = [roll_train[name][:, origs].flatten() for name in _F7_FEAT_NAMES]
        f8_feats = [f8_mats[name][:, origs].flatten() for name in _F8_FEAT_NAMES]
        f9_feats = [f9_lift_mat[:, origs].flatten()]

        X = np.column_stack(lag_feats + [dow, onpromo] + roll_feats + trend_feats + f4_feats + f5_feats + f6_feats + f7_feats + f8_feats + f9_feats)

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

    # F4: promo_count_fwd16 — compute once across all horizon_dates (ALLOWED EXCEPTION)
    promo_count_fwd16_inf = np.array(
        [sum(_promo_at(s, i, d) for d in horizon_dates) for s, i in pairs_list],
        dtype="float32",
    )

    # F4: promo_share*, days_since_promo — already in roll_inf from _rolling_inf_vecs
    f4_inf_feats = (
        [roll_inf[f"promo_share{ps}"] for ps in _PROMO_SHARE_WINDOWS]
        + [roll_inf["days_since_promo"]]
        + [promo_count_fwd16_inf]
    )

    # F6: Hierarchy aggregates at inference — computed once (rm30 at cutoff is fixed)
    rm30_inf = roll_inf["rm30"]
    f6_inf_feats = [
        _hier_agg_vec(rm30_inf, grp_store),
        _hier_agg_vec(rm30_inf, grp_item),
        _hier_agg_vec(rm30_inf, grp_family),
        _hier_agg_vec(rm30_inf, grp_class),
        _hier_agg_vec(rm30_inf, grp_cluster),
    ]

    # F7: Sparsity at inference — computed once (all from roll_inf, fixed at cutoff)
    f7_inf_feats = [roll_inf[name] for name in _F7_FEAT_NAMES]

    # F8: External features at inference — trailing windows ending at cutoff
    _oil_rm30_inf  = float(oil_raw[max(0, n_dates - 30) : n_dates].mean())
    _oil_rm7_inf   = float(oil_raw[max(0, n_dates - 7)  : n_dates].mean())
    _oil_r7_30_inf = float(np.clip(_oil_rm7_inf / (_oil_rm30_inf + 1e-9), 0.0, 5.0))
    oil_rm30_inf_vec  = np.full(n_pairs, _oil_rm30_inf,  dtype="float32")
    oil_r7_30_inf_vec = np.full(n_pairs, _oil_r7_30_inf, dtype="float32")
    txn_rm30_inf_vec  = np.zeros(n_pairs, dtype="float32")
    txn_r7_30_inf_vec = np.zeros(n_pairs, dtype="float32")
    for _si, _s in enumerate(_ust):
        _mask = scoring_pairs["store_nbr"].values == _s
        _row  = txn_wide.iloc[_si].values   # (n_dates,) raw txn
        _rm30 = float(_row[max(0, n_dates - 30) : n_dates].mean())
        _rm7  = float(_row[max(0, n_dates - 7)  : n_dates].mean())
        txn_rm30_inf_vec[_mask]  = _rm30
        txn_r7_30_inf_vec[_mask] = float(np.clip(_rm7 / (_rm30 + 1e-9), 0.0, 5.0))
    f8_inf_feats = [oil_rm30_inf_vec, oil_r7_30_inf_vec, txn_rm30_inf_vec, txn_r7_30_inf_vec]

    # F9: lift is constant across horizon dates — same vector used for every h
    f9_inf_feats = [f9_lift_vec]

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

        # F5: Calendar features at this horizon date
        d_date = d.date()
        d_idx  = pd.DatetimeIndex([d])
        _dt, _df = _nat_hol_dists(d_idx, nat_set)
        f5_inf_feats = [
            np.full(n_pairs, float(d.day),   "float32"),
            np.full(n_pairs, float(d.month), "float32"),
            np.full(n_pairs, _payday_prox(d_idx)[0], "float32"),
            np.full(n_pairs, 1.0 if d_date in nat_set else 0.0, "float32"),
            np.full(n_pairs, _dt[0],  "float32"),
            np.full(n_pairs, _df[0],  "float32"),
            np.full(n_pairs, 1.0 if _QUAKE_START <= d_date <= _QUAKE_END else 0.0, "float32"),
            np.array([1.0 if (store_state[s], d_date) in reg_set else 0.0 for s, _ in pairs_list], "float32"),
            np.array([1.0 if (store_city[s],  d_date) in loc_set else 0.0 for s, _ in pairs_list], "float32"),
        ]

        X_inf = np.column_stack([
            lag_base,
            np.full(n_pairs, dow_val, dtype="float32"),
            onpromo_inf,
        ] + roll_inf_feats + trend_inf_feats + f4_inf_feats + f5_inf_feats + f6_inf_feats + f7_inf_feats + f8_inf_feats + f9_inf_feats)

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
