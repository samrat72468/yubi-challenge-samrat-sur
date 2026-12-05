# AI audit notes

Honest log of bugs in AI-written code that a test or check caught. Newest last.

AI tool used: an AI coding assistant (the specific tool is declared in the application form).
Every entry below is a real incident from this project: what was wrong, how it was caught, and the fix.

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

## CI – runner image (2026-12-05)

### 3. Assumed `ubuntu-latest` would keep supporting Python 3.9
- **What was wrong:** the workflow used `runs-on: ubuntu-latest`. GitHub moved that label to
  Ubuntu 26.04, which has no Python 3.9 build for `actions/setup-python@v5`, so the
  "local (3.9)" job failed with "The version '3.9' with architecture 'x64' was not found for
  Ubuntu 26.04".
- **Caught by:** the GitHub Actions log of the `local (3.9)` job (not by a local test; the Mac
  runs 3.9 directly).
- **Root cause:** relying on a floating runner label instead of a pinned image.
- **Fix:** pinned all jobs to `ubuntu-24.04` and added `fail-fast: false` to the Python matrix so
  one failing version no longer cancels the other.
- **Follow-up slip (my own command error):** the first attempt edited the workflow with
  `sed -i 's/ubuntu-latest/ubuntu-24.04/g' ...` chained with `&&` to the Python edit. macOS (BSD)
  `sed -i` needs a backup-suffix argument, so it failed, the `&&` chain skipped the real edit,
  and the audit note was committed and pushed alone as `a05103d` ("ci: pin runner to
  ubuntu-24.04") without the pin taking effect. The Actions run for `a05103d` failed again
  (same Python 3.9 error). Caught by reading the CI result and `git status`/the file contents,
  not by a test. Fixed in `12d520e` by applying the change with a Python script; the following
  CI runs (docker, local 3.9, local 3.11) all passed.

## Phase 4 – I/O, CLI, data generator (2026-12-06)

### 4. Wrong invariant in an end-to-end test: "Macaulay >= modified duration"
- **What was wrong:** I asserted `macaulay_duration >= mod_duration` for every priced row.
  That only holds for non-negative yields: modified = Macaulay / (1 + y/f), which exceeds
  Macaulay when y < 0 (the generated data deliberately contains -0.5% yields).
- **Caught by:** `tests/test_cli_e2e.py::test_oos_ok_rows_are_internally_consistent` on the
  out-of-sample file (3.31797 vs 3.32212 for a negative-yield row). The engine was correct.
- **Fix:** replaced the assertion by the exact identity `mod * (1 + y/f) == macaulay`.

### 5. CSV reader rejected a quoted field preceded by a space
- **What was wrong:** `99.5, "X,1" ,ACT/365F,...` was split at the comma inside the quotes
  (row reported as having 10 fields instead of 9), because Python's csv module only recognises a
  quote at the very start of a field by default. Hand-edited reviewer files often have `a, "b"`.
- **Caught by:** `tests/test_io.py::test_header_case_order_whitespace_bom_extra_columns_blank_lines`.
- **Fix:** open the reader with `skipinitialspace=True` (values are stripped anyway).
