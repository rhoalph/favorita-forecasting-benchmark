"""
dataguard — the only sanctioned way for pipeline code to read data.

LEAKAGE CONTRACT
----------------
Every call returns rows with date STRICTLY BEFORE the supplied cutoff.
Three documented exceptions exist; all require allow_future=True:

EXCEPTION 1 — test table / onpromotion (competition-sanctioned):
  Retailers know their own promotional schedules in advance.  The
  competition supplies `onpromotion` for the 16-day prediction window
  in test.csv.  Callers building promo features for the forecast horizon
  may load this table without date filtering.

EXCEPTION 2 — holidays table (calendar is public knowledge):
  Government and company holiday calendars are published in advance.
  A real forecaster knows next week's holidays today.  Loading the
  holidays table past the cutoff is not leakage.

EXCEPTION 3 — train table / onpromotion for forecast horizon:
  Retailers know their own promo schedule for the upcoming window, the
  same rationale as Exception 1.  However, train.csv holds historical
  unit_sales which must NEVER be accessible past the cutoff.  When
  allow_future=True is used on "train", dataguard enforces two guards:
    • date filter runs FORWARD (date >= cutoff, not < cutoff)
    • only columns [store_nbr, item_nbr, date, onpromotion] are returned
  unit_sales and every other column are permanently withheld for future
  rows.  Requesting them via the columns= parameter raises ValueError.

  This exception closes the train/test asymmetry: the backtest now uses
  train's future onpromotion for horizon features (same as the Kaggle
  submission, which reads them from test.csv via Exception 1).

All three exceptions use the same flag: allow_future=True.
It is rejected (ValueError) for all other tables — oil prices and
transaction counts are genuinely unknowable in advance.
"""

from dataguard.reader import load, load_stores, load_items  # noqa: F401
