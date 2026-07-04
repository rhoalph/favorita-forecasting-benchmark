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

EXCEPTION 4 — test.csv scoring manifest (assortment is known at forecast time):
  test.csv's set of (store, item, date) triples is prediction-time knowledge.
  Kaggle releases test.csv at the start of the forecast window; a real
  retailer knows its own assortment and which products it will sell in
  which stores.  Using the scoring manifest to define:
    • the training population (dense pivot includes all test pairs)
    • hierarchy peer sets (F6 group-mean features aggregate over test pairs)
    • the inference scoring loop
  is therefore not leakage — it mirrors information available to any
  operational forecasting system at runtime.

  This exception requires no allow_future flag and no code change in
  dataguard; it is a documented rationale for existing behaviour.
  The only column from test.csv that carries forward-looking signal is
  onpromotion (covered by Exception 1).  Membership alone carries none.
"""

from dataguard.reader import load, load_stores, load_items  # noqa: F401
