Submission Header: Problem 1 – High-Precision Bond Pricing Engine

Candidate Name: Samrat Sur

Institution & Roll Identifier: VIT Vellore | 23BCI0018

GitHub Repository Link: https://github.com/samrat72468/yubi-challenge-samrat-sur

Target Commit Hash: 327dec4395f45e861200c544294db1f474c64b04

## 1. Problem Definition
Build a deterministic, high-throughput fixed-rate bond pricing engine: term sheets (dates, coupon, frequency, day count, business-day rules) plus market data (yield, price or zero curve) in; prices, accrued interest and risk out. I read "price elasticity of demand" as price sensitivity to yield: Macaulay duration, modified duration, convexity and DV01.

## 2. Solution Approach with usecase
A user supplies a bonds CSV, optional curve CSV and settlement date, runs one command, and gets one result row per input row: rows validated (bad rows get a reason, never a crash), schedules built backward from maturity, flows priced from a yield or the yield solved from a price, then risk, curve price and z-spread added.
Decision: a regular coupon is rate/frequency for every day count; the day count only measures the elapsed period fraction, so accrued stays below one coupon and coupon = yield gives par.

## 3. User Interface Design
CLI with CSV in and out. The workload is batch automation with diffable outputs; a GUI adds nothing. A summary lists rows priced, rejected (with reasons) and time; a bad curve file never stops yield pricing.

## 4. System Architecture & Technical Approach
Flow: CSV → io → `FixedRateBond` → schedule/daycount/calendar → pricing/curve/batch → results.
- Street convention: r = y/f; first-flow exponent w = q(1−e), e the elapsed period share under the day count, q < 1 only for a short first stub. Dirty = Σ cⱼ(1+r)^−(w+j); accrued = coupon·q·e; clean = dirty − accrued.
- Yield solver: Newton with analytic slope on the convex, decreasing PV; bisection on a tracked bracket takes over if a step leaves it, stalls or the slope vanishes. Tolerance 1e-12.
- Risk: Macaulay = Σ t·c·vᵗ/(P·f); modified = Macaulay/(1+r); convexity = Σ t(t+1)·c·v^(t+2)/(P·f²); DV01 = modified·P·1e-4 per 100 face.
- Curve: continuous zero rates, linear interpolation; z-spread reuses the root finder.
- float64 over Decimal: ~1e-12 price error versus 1e-9 targets; NumPy-vectorisable (padded N×K flow matrices).

## 5. Invariants, Concurrency & Edge Conditions
Hypothesis properties (derandomised): yield→price→yield within 1e-9; dirty = clean + accrued; price decreasing in yield, convexity > 0; coupon = yield gives par; accrued below one coupon; analytic risk matches finite differences; zero-coupon Macaulay = maturity; batch = scalar to 1e-9 on 10,000 bonds; bit-identical reruns; z-spread round trip.
Edge cases tested: invalid term sheets, malformed rows, price ≤ 0, unreachable prices, settlement at or after maturity, −0.5% and 50% yields, 50-year and monthly bonds. The engine is pure and stateless: row shards parallelise safely.

## 6. Empirical Benchmarks & Performance Metrics
Apple M4, Python 3.9.6, NumPy 1.26.4; 988 generated bonds × 6 yields (−0.5% to 50%) = 5,928 problems cycled to N rows; median of 5 runs except two scalar 100k cells (benchmarks/results.md).
- Vectorised price from yield: 804k, 2.04M, 6.24M bonds/s at 1k, 100k, 1M.
- Scalar full engine: 11.7k (1k) and 12.3k (100k) bonds/s: vectorised is 68.6× and 165.5× faster.
- Caveat: versus a scalar loop over prebuilt flows (205k, 279k bonds/s) the gain is only 3.9× and 7.3×. The real bottleneck is building flow matrices, 97.9 µs/bond, excluded from vectorised timings.
- Yield solving: vectorised 195k, 392k, 1.04M bonds/s versus scalar 35k (5.5×, 11.0×). Newton averages 3.53 iterations, 0 fallbacks over 5,928 problems; forced bad starts: 5,836 fallbacks, all converged.
Docker and Python 3.9/3.11 are verified in GitHub Actions CI; all three jobs pass.

## 7. Trade-Off Analysis & Scalability Limits
Trade-offs: curve discounting uses calendar ACT/365F time while yields use period-based exponents, so a flat curve and its equivalent yield agree exactly only on whole-year schedules; coupon = rate/f, not rate × yearfrac, on ACT bonds.
At 10× load the bottlenecks: Python-level schedule generation (~98 µs/bond), a single process, memory for materialised N×K matrices. Remedies: schedule caching keyed by term-sheet signature, chunked streaming, multiprocessing, Numba.

## 8. AI Assistance Audit Log (Mandatory)
Tool: an AI coding assistant (the specific tool is declared in the application form). Real incidents from AI_AUDIT_NOTES.md:
1. Wrong test assumption: I asserted Macaulay ≥ modified duration; the end-to-end test failed on a negative-yield row (3.31797 vs 3.32212) since modified = Macaulay/(1+y/f). The engine was right; I fixed the test.
2. CSV bug: `99.5, "X,1"` split inside the quotes because Python's csv module honours quotes only at field start. A tests/test_io.py case caught it; fix `skipinitialspace=True`.
3. CI: `ubuntu-latest` became Ubuntu 26.04, lacking Python 3.9; that job failed. My first pin's BSD `sed -i` silently failed inside an `&&` chain, so that commit held only the audit note and CI failed again. The next commit pinned `ubuntu-24.04`; all jobs passed.
