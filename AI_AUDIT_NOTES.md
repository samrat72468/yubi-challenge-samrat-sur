# AI audit notes

Honest log of bugs in AI-written code that a test or check caught. Newest last.

## Phase 3 – pricing engine (2026-12-05)

### 1. Solver accepted an out-of-domain starting point (unreachable price not rejected)
- **What was wrong:** `yield_from_price(bond, issue, 1e15)` returned a yield instead of raising
  "unreachable". The price needs a periodic yield below -99.9999%.
- **Caught by:** `tests/test_pricing_edge.py::test_unreachable_prices_rejected_with_clear_error`.
- **Root cause:** the domain check (`1 + r >= 1e-6`) was applied only to Newton *steps*. The
  *initial guess* (average-time zero-rate estimate) was already outside the domain for a huge price,
  and Newton happily converged there from the first evaluation.
- **Fix:** the domain check now runs at the top of every Newton iteration (start point included, and
  an upper limit on the periodic rate), so such prices fall through to the bracket search, which
  raises the clear `unreachable` error.

### 2. Wrong hand-computed expected value in a reference test (arithmetic slip)
- **What was wrong:** the expected Macaulay duration of the 2-year 6% par bond was written as
  1.9122; the true value is 1.914306. The engine was right, the hand arithmetic in my test comment
  was wrong (I summed the t-weighted PVs incorrectly).
- **Caught by:** `tests/test_pricing_reference.py::test_par_bond_duration_two_year_semiannual`
  (engine 1.9143057 vs expected 1.9122). Re-derived by hand: 1.456311 + 2.827787 + 4.118138 +
  183.028332 = 191.430568 -> 1.914306.
- **Fix:** corrected the expected value and the arithmetic comment (no engine change).
