# Yubi Challenge – Problem 1 – High-Precision Bond Pricing Engine

[![CI](https://github.com/samrat72468/yubi-challenge-samrat-sur/actions/workflows/ci.yml/badge.svg)](https://github.com/samrat72468/yubi-challenge-samrat-sur/actions/workflows/ci.yml)

A deterministic fixed-rate bond pricing engine. From term sheets (issue and maturity dates, coupon,
frequency, day count, business-day and end-of-month rules) and market data (a yield, a clean price or
a zero curve) it produces clean and dirty prices, accrued interest, yield to maturity and the price
sensitivities Macaulay duration, modified duration, convexity and DV01 (the engine's reading of
"price elasticity"), plus a curve price and z-spread. It ships a CLI for CSV batch work, a scalar engine
that is easy to audit, and a NumPy-vectorised engine for throughput.

## The one command

```bash
git clone https://github.com/samrat72468/yubi-challenge-samrat-sur.git
cd yubi-challenge-samrat-sur

make run      # official: builds the Docker image and runs the whole pipeline inside it
make local    # no-Docker alternative: .venv + pinned deps + the same pipeline script
```

Both run `scripts/run_pipeline.sh`: **generate data → run the CLI → run the tests → run the benchmarks**,
and print the total wall time. A full `make local` takes about 45 s on the development machine
(Apple M4); the benchmark is about 34 s of that. CI runs the Docker job and the pipeline on Python 3.9
and 3.11 (see the badge).

Expected output (abridged; timings vary by machine):

```text
== 1/4 Generating sample data (seed 42, 1000 bonds) ==
generated 1000 bonds and 12 curve pillars in data (seed 42)
== 2/4 Running the pricing CLI ==
Rows read: 1000
Rows priced: 988
Rows rejected (invalid input): 11
      1 x issue_date is not a real calendar date: '2024-13-45'  (line 66)
      ...
Rows failed (pricing error): 1
      1 x pricing failed: settlement 2025-01-15 is on or after maturity 2024-12-16; nothing left to price  (line 921)
Curve: 12 pillars loaded, 0 rows rejected
Rows with curve_price and z_spread: 988
Time taken: 0.152 s (6566 rows/s)
== 3/4 Running test suite ==
220 passed in 10.80s
== 4/4 Benchmarks ==
...                                     (tables are written to benchmarks/results.md)
== Pipeline finished in 45 s ==
```

The 12 non-priced rows are the deliberately malformed rows the generator injects (one of each of 12 kinds,
including a valid bond that has already matured at the settlement date).

## Architecture and execution flow

```mermaid
flowchart LR
    CSV["bonds CSV + curve CSV"] --> IO["io.py: parse and validate each row"]
    IO --> BOND["bond.py: frozen FixedRateBond"]
    BOND --> SCHED["schedule.py: coupon dates, backward from maturity"]
    CAL["calendar.py: business-day adjustment"] --> SCHED
    SCHED --> PRICE["pricing.py: cash flows, accrued, price, yield solver, duration, convexity, DV01"]
    DC["daycount.py: year fractions"] --> PRICE
    PRICE --> CURVE["curve.py: zero curve, curve price, z-spread"]
    PRICE --> BATCH["batch.py: NumPy vectorised price and yield solver"]
    PRICE --> CLI["cli.py: one result row per input row"]
    CURVE --> CLI
    CLI --> OUT["results CSV + summary"]
    BATCH -.-> BENCH["benchmarks/bench.py"]
```

Execution flow for `python -m bondengine run`:

1. `io.read_bonds` turns each CSV row into a valid `FixedRateBond` plus a yield or a clean price, or into a
   rejected record carrying a reason (so one bad row never stops a file).
2. `io.read_curve` + `ZeroCurve` validate the curve. A missing or invalid curve is reported and skipped;
   it never stops yield-based pricing.
3. For each bond, `schedule` builds the coupon dates backward from maturity and `pricing.build_profile`
   turns them into future cash flows with their times in coupon periods.
4. Given a yield, price and risk come from closed-form sums; given a clean price, the yield solver finds the yield first.
5. `curve` discounts the same flows on the zero curve (`curve_price`) and solves the parallel shift that
   matches the market price (`z_spread`).
6. `io.write_results` writes one row per input row, in order, and the CLI prints a summary.

The CLI uses the scalar engine (about 6,500 rows/s including curve work on the development machine).
`batch.py` is a library API for high-throughput workloads and is what the benchmark exercises.

## Supported conventions

| Area | Supported | Notes |
|---|---|---|
| Day count | `30/360` (US, Bond Basis, with February end-of-month rules), `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT_ISDA`, `ACT/ACT_ICMA` | Names are case- and space-insensitive. **Aliases:** bare `ACT/ACT` = `ACT/ACT_ISDA`; `30/360_US`, `30U/360`, `BOND_BASIS` = `30/360`; `30/360_ISDA_EU` = `30E/360`. |
| Business-day convention | `UNADJUSTED`, `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING` | Aliases `MODFOLLOWING`, `MOD_FOLLOWING`, `NONE`. Weekends are non-business days; holidays can be passed to the library (`holidays=` argument); the CLI uses weekends only. |
| Coupon frequency | 1, 2, 4, 12 per year | |
| Schedule | Generated backward from maturity; short first stub when issue is not on a coupon date | `eom=true` snaps all dates to month ends when maturity is a month end. Each date is computed from the maturity anchor, so short months never cause day drift. |
| Yield | Annual, compounded at the bond's frequency (street convention, periodic rate y/f) | Negative yields are supported while y/f > −100%. |
| Curve | Continuously compounded zero rates, linear interpolation, flat extrapolation | Time = ACT/365F years from settlement to the scheduled coupon date. |

Pricing conventions worth knowing:

- Prices, accrued interest and DV01 are **per 100 face**; `dirty = clean + accrued`.
- A regular coupon is `100 · coupon_rate / frequency` for every day count. The day count decides what
  fraction `e` of the period has elapsed: `e = yearfrac(start, settlement) / yearfrac(start, end)`.
  A short first stub pays the proportional coupon `q = yearfrac(issue, c1) / yearfrac(reference start, c1)`.
- The first flow is at `w = q · (1 − e)` coupon periods; later flows at `w + 1, w + 2, ...`;
  `dirty = Σ cⱼ / (1 + y/f)^tⱼ`; `accrued = coupon · q · e`.
- Settlement on a coupon date: accrued is 0 and the first flow is the next coupon. Settlement in the last
  period gives a single flow. Settlement on or after maturity, or before issue, is an error.
- Pricing uses the **scheduled (unadjusted)** dates; business-day adjustment only changes the payment date shown in `cashflows()`.

## How the yield solver works

The present value `PV(r) = Σ cⱼ (1 + r)^−tⱼ` of positive cash flows is **strictly decreasing and convex** in
the periodic rate `r = y/f`, runs from +∞ (as r → −1) to 0 (as r → ∞), so every positive price has exactly one yield.

1. **Start** at the rate that would make the undiscounted total, paid at its cash-weighted average time, worth the price (exact for a zero-coupon bond).
2. **Newton step** `r ← r − (PV(r) − P) / PV′(r)` with the analytic slope `PV′ = −Σ cⱼ tⱼ (1 + r)^−(tⱼ+1)`.
   Because PV is convex, Newton started left of the root climbs monotonically to it.
3. Every evaluation tightens a **bracket** `[lo, hi]` (`PV(lo) > P > PV(hi)`).
4. **Fallback to bisection** when a step leaves the bracket or the valid domain (1 + r ≥ 1e-6), the slope is zero
   or not finite, the step stalls, or 50 iterations pass. The bracket is expanded if needed, then bisected
   (at most 200 steps).
5. **Stop** when `|PV − P| ≤ 1e-12 · max(1, P)`.
6. Prices that are not positive and finite are rejected; prices that would need a periodic yield below −99.9999%
   or above 1e6 % raise an `unreachable` error. The solver returns the iteration count and whether bisection was used.

Typical convergence: mean 3.5 Newton iterations over the benchmark problems, no fallbacks (see `benchmarks/results.md`).
The z-spread uses the same solver: with `r = eˢ − 1` and the curve folded into the flows, the discounting has the same shape.

Risk measures (analytic): Macaulay `Σ t c vᵗ / (P f)` years; modified = Macaulay `/ (1 + y/f)`;
convexity `Σ t (t + 1) c v^(t+2) / (P f²)`; DV01 = modified · dirty · 1e-4 (price drop for +1 bp, per 100 face).

## Input and output formats

### Bonds CSV (`--bonds`)
Header names are case-insensitive, column order is free, extra columns are ignored, blank lines and a UTF-8
BOM are tolerated. Dates are strict `YYYY-MM-DD`.

| column | required | meaning |
|---|---|---|
| `id` | yes | free text |
| `issue_date`, `maturity_date` | yes | `YYYY-MM-DD`; maturity must be after issue |
| `coupon_rate` | yes | decimal, `0.05` = 5%; `0` = zero-coupon; must be ≥ 0 |
| `face` | yes | principal, > 0 |
| `frequency` | yes | 1, 2, 4 or 12 |
| `day_count` | yes | see the conventions table |
| `bdc` | no | default `UNADJUSTED` |
| `eom` | no | `true`/`false` (also `1/0`, `yes/no`); default false |
| `yield` **or** `clean_price` | exactly one per row | annual yield as a decimal, or clean price per 100 |

```csv
id,issue_date,maturity_date,coupon_rate,face,frequency,day_count,bdc,eom,yield,clean_price
UST10,2024-06-15,2034-06-15,0.06,100,2,ACT/ACT_ICMA,UNADJUSTED,false,0.08,
CORP5,2023-03-31,2030-03-31,0.045,1000,4,30/360,MODIFIED_FOLLOWING,true,,97.25
```

### Curve CSV (`--curve`, optional)
```csv
tenor_years,zero_rate
1,0.03
10,0.04
```
Tenors must be positive, sorted ascending and unique; rates are decimals (negative allowed).

### Results CSV (`--out`)
`id, clean, dirty, accrued, ytm, macaulay_duration, mod_duration, convexity, dv01, curve_price, z_spread, status, error`

- `curve_price`: clean price from discounting each flow on the zero curve.
- `z_spread`: the parallel shift (continuous, decimal) of the curve that reprices the bond to its market clean price.
- `status`: `ok`; `partial` (yield analytics are fine but the curve step failed for that row, see `error`); or `error`
  (rejected or unpriceable row; numeric columns blank).
- A missing, unreadable or invalid curve file never stops the run: the curve columns stay blank, a warning goes to stderr and the
  summary says why. Without `--curve` they are blank too.
- Floats are written with full precision (`repr`), so output is deterministic and diffable.

Real output for a small file (values rounded here; `ABSURD` is a 10-year monthly bond quoted at a price of 1e100, which the yield solver can reach but no z-spread can):

| id | clean | accrued | ytm | mod_duration | curve_price | z_spread | status | error |
|---|---:|---:|---:|---:|---:|---:|---|---|
| UST10 | 86.409674 | 0.0 | 0.08 | 7.167550 | 116.890567 | 0.039588 | ok | |
| CORP5 | 97.25 | 0.9375 | 0.050504 | 5.007160 | 105.097554 | 0.015115 | ok | |
| BADFREQ | | | | | | | error | line 4: rejected: invalid term sheet: frequency must be one of 1, 2, 4, 12; got 3 |
| ABSURD | 1e+100 | 0.194444 | −10.33 | 68.45 | | | partial | line 5: curve analytics failed: price … cannot be matched by any z-spread |

Exit code: 0 when the run completes; 2 for problems with the bonds file or arguments (unreadable file, missing required column, bad `--settlement`).

## Run it on your own data

```bash
make local                                   # once: creates .venv with the pinned dependencies
PYTHONPATH=src .venv/bin/python -m bondengine run \
    --bonds my_bonds.csv --curve my_curve.csv \
    --settlement 2025-01-15 --out out/my_results.csv
```

Generate more synthetic data with any seed and size (covers every day count and frequency, zero-coupons, odd stubs,
near-maturity, 30y/50y, +30% and −0.5% yields, yield- and price-given rows, and about 1% malformed rows):

```bash
.venv/bin/python scripts/generate_data.py --seed 7 --n 5000 --out /tmp/bondgen
```

Library use: `from bondengine.pricing import price_bond`, `from bondengine.batch import pack_profiles, yield_from_price_batch`.

## Tests

`make test` (or `make local`) runs 220 tests in about 11 s: unit tests with hand-verified reference values
(10y 6% semiannual bond at 8% → 86.4097, 4% → 116.3514, 6% → par; the 2003-11-01 → 2004-05-01 day-count values;
February end-of-month and leap-year cases; Modified Following over a month end), derandomised **hypothesis**
property tests (round trip, dirty = clean + accrued, monotonicity, par at coupon = yield, accrued bounds, cash-flow sums,
finite-difference checks of duration and convexity, zero-coupon duration, determinism, z-spread round trip),
batch-versus-scalar equivalence on 10,000 random bonds, edge/adversarial cases, and end-to-end CLI tests on
**out-of-sample data** generated with a different seed (20260607) than `data/` (42).

| file | tests | focus |
|---|---:|---|
| `test_daycount.py`, `test_calendar.py`, `test_schedule.py` | 12 / 9 / 11 | conventions and schedules |
| `test_bond.py` | 21 | term-sheet validation |
| `test_pricing_reference.py`, `test_pricing_invariants.py`, `test_pricing_edge.py` | 21 / 9 / 39 | pricing, solver, risk |
| `test_batch.py` | 9 | vectorised engine equals scalar |
| `test_curve.py` | 30 | curve, curve price, z-spread |
| `test_io.py`, `test_cli_e2e.py` | 34 / 24 | CSV handling and end-to-end CLI |

## Benchmarks

`make bench` (also step 4 of the pipeline) runs `benchmarks/bench.py`, which writes `benchmarks/results.md`; every number
there is measured by that run. Workload: the 988 priceable bonds of `data/bonds.csv` × 6 yields (−0.5% to 50%) = 5,928 problems,
cycled to N rows; 5 timed runs (median and min), except the scalar 100k cells (the run counts are in the tables).
Headline numbers from the committed `benchmarks/results.md` (Apple M4, Python 3.9.6, NumPy 1.26.4):

| task | vectorised (1k / 100k / 1M bonds/s) | scalar | speedup (1k / 100k) |
|---|---|---|---|
| price from yield | 804k / 2.04M / 6.24M | full engine 11.7k / 12.3k | 68.6× / 165.5× |
| price from yield, vs prebuilt flows | same | discounting loop only 205k / 279k | 3.9× / 7.3× |
| yield from price | 195k / 392k / 1.04M | solver 35.4k / 35.5k | 5.5× / 11.0× |

Honest reading: the large speedup against the full scalar engine mostly comes from skipping schedule and flow construction.
Building flow matrices costs about 98 µs per bond (Python-level, not vectorised) and is the real bottleneck for workloads of
distinct bonds. Solver: mean 3.53 iterations, 0 bisection fallbacks over 5,928 problems; with deliberately bad starting points
5,836 of 5,928 fell back to bisection and all converged. Batch and scalar results differ by at most 4.7e-12 in price.

## Limitations and design notes

- Curve discounting uses calendar ACT/365F time while yield pricing uses period-based exponents; a flat curve and its
  "equivalent yield" agree exactly only when flow times are whole periods (a test pins that case).
- The engine prices fixed-rate bullet bonds only (no calls, floaters or amortisation).
- Yield pricing uses scheduled dates, so holiday shifts of payment dates do not move the yield maths.
- Coupon = rate / frequency for all day counts (the day count measures only the elapsed fraction); conventions that pay
  `rate × yearfrac` on ACT bonds would differ slightly.
- The CLI is single-process; the engine is pure and stateless, so rows could be sharded across processes.

## Project structure

```text
.
├── README.md  SUBMISSION.md  AI_AUDIT_NOTES.md               documentation
├── Dockerfile  Makefile  pyproject.toml  requirements.txt     build, run, pinned dependencies
├── .github/workflows/ci.yml                                   Docker job + Python 3.9 / 3.11 jobs
├── src/bondengine/
│   ├── daycount.py   year fractions (30/360 US, 30E/360, ACT/360, ACT/365F, ACT/ACT ISDA and ICMA)
│   ├── calendar.py   business-day adjustment
│   ├── schedule.py   backward coupon schedule, stubs, end-of-month rule
│   ├── bond.py       frozen, validated FixedRateBond
│   ├── pricing.py    flows, accrued, prices, yield solver, duration, convexity, DV01
│   ├── curve.py      ZeroCurve, curve price, z-spread
│   ├── batch.py      NumPy vectorised price and yield solver
│   ├── io.py         CSV reading with per-row validation, results writing
│   ├── cli.py, __main__.py   python -m bondengine run ...
│   └── _dates.py     small date helpers
├── tests/            220 tests (unit, property-based, edge, end-to-end)
├── scripts/          generate_data.py (seeded data), run_pipeline.sh (generate → CLI → tests → benchmark)
├── data/             committed sample inputs (seed 42): bonds.csv, curve.csv
└── benchmarks/       bench.py, results.md
```
