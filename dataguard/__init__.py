"""
dataguard — the only sanctioned way for pipeline code to read data.

LEAKAGE CONTRACT
----------------
Every call returns rows with date STRICTLY BEFORE the supplied cutoff.
The single documented exception: test-window `onpromotion` values.

EXCEPTION (competition-sanctioned):
  Retailers know their own promotional schedules in advance.  The
  competition supplies `onpromotion` for the 16-day prediction window in
  test.csv.  When `allow_future_onpromotion=True` is passed (only legal
  inside feature builders that are constructing promo features for the
  forecast horizon), the test table is returned WITHOUT the date filter so
  callers can join those promo flags onto the prediction window.  ALL other
  tables remain strictly cutoff-filtered.
"""

from dataguard.reader import load, load_stores, load_items  # noqa: F401
