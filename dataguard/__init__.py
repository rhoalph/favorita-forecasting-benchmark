"""
dataguard — the only sanctioned way for pipeline code to read data.

LEAKAGE CONTRACT
----------------
Every call returns rows with date STRICTLY BEFORE the supplied cutoff.
Two documented exceptions exist; both require allow_future=True:

EXCEPTION 1 — test table / onpromotion (competition-sanctioned):
  Retailers know their own promotional schedules in advance.  The
  competition supplies `onpromotion` for the 16-day prediction window
  in test.csv.  Callers building promo features for the forecast horizon
  may load this table without date filtering.

EXCEPTION 2 — holidays table (calendar is public knowledge):
  Government and company holiday calendars are published in advance.
  A real forecaster knows next week's holidays today.  Loading the
  holidays table past the cutoff is not leakage.

Both exceptions use the same flag: allow_future=True.
It is rejected (ValueError) for all other tables — oil prices and
transaction counts are genuinely unknowable in advance.
"""

from dataguard.reader import load, load_stores, load_items  # noqa: F401
