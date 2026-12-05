#!/usr/bin/env python3
"""Seeded generator of random bond term sheets and a zero curve.

    python scripts/generate_data.py --seed 42 --n 1000 --out data

Writes <out>/bonds.csv and <out>/curve.csv. The same seed and n always give
byte-identical files. The first ~45 rows are a fixed coverage plan (every day
count x frequency, zero-coupons, stubs, aligned schedules, near-maturity,
30y/50y, +30% and -0.5% yields); the rest are random. About 1% of rows (at least one of each type)
are deliberately malformed (and one type is a valid bond that has already matured
at the reference settlement) to exercise the engine's error handling.

Inputs only: nothing here is an expected answer. Price-given rows get their
price from a random yield through the pricing engine, rounded to 4 decimals
like a market quote, so the engine is solving a realistic inverse problem.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import random
import sys
from datetime import date, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from bondengine._dates import days_in_month, shift_months  # noqa: E402
from bondengine.bond import FixedRateBond  # noqa: E402
from bondengine.pricing import clean_price_from_yield  # noqa: E402

REF_SETTLEMENT = date(2025, 1, 15)   # the pipeline prices at this date
DAY_COUNTS = ["30/360", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT_ISDA", "ACT/ACT_ICMA"]
FREQUENCIES = [1, 2, 4, 12]
BDCS = ["UNADJUSTED", "FOLLOWING", "MODIFIED_FOLLOWING", "PRECEDING"]
FACES = [100, 1000, 10000, 1000000]
HEADER = ["id", "issue_date", "maturity_date", "coupon_rate", "face", "frequency",
          "day_count", "bdc", "eom", "yield", "clean_price"]
CURVE_TENORS = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50]

# Fixed coverage plan: (kind, day_count or None, frequency or None)
PLAN = ([("normal", dc, f) for dc in DAY_COUNTS for f in FREQUENCIES]          # 24 combos
        + [("zero", None, f) for f in FREQUENCIES]
        + [("near", None, None)] * 3 + [("long30", None, None)] * 2
        + [("long50", None, None)] * 2 + [("highyield", None, None)] * 2
        + [("negyield", None, None)] * 2 + [("aligned", None, None)] * 2
        + [("stub", None, None)] * 2)
RANDOM_KINDS = (["normal"] * 50 + ["aligned"] * 15 + ["stub"] * 15 + ["zero"] * 8
                + ["near"] * 5 + ["long30"] * 2 + ["long50"] * 1 + ["highyield"] * 2
                + ["negyield"] * 2)
CORRUPTIONS = ["bad_date", "maturity_before_issue", "negative_face", "bad_frequency",
               "unknown_day_count", "both_yield_and_price", "neither_yield_nor_price",
               "non_numeric_coupon", "negative_coupon", "missing_id", "too_few_fields",
               "already_matured"]


def _fmt_date(d: date) -> str:
    return d.isoformat()


def _maturity_and_issue(rng, kind, freq, eom):
    """Pick (maturity, issue) for a bond kind relative to REF_SETTLEMENT."""
    ref = REF_SETTLEMENT
    if kind == "near":
        maturity = ref + timedelta(days=rng.randint(5, 85))
        issue = ref - timedelta(days=rng.randint(10, 2000))
    elif kind in ("long30", "long50"):
        years = 30 if kind == "long30" else 50
        maturity = ref + timedelta(days=int(365.25 * years) - rng.randint(0, 300))
        issue = ref - timedelta(days=rng.randint(0, 300))
    elif kind == "stub":
        issue = ref - timedelta(days=rng.randint(0, 3000))
        maturity = max(ref + timedelta(days=30),
                       issue + timedelta(days=rng.randint(200, 365 * 12)))
    else:  # normal / zero / aligned / highyield / negyield: random maturity
        maturity = ref + timedelta(days=rng.randint(40, 365 * 15))
        issue = ref - timedelta(days=rng.randint(0, 3000))
    if eom:  # snap maturity to its month end so the end-of-month rule matters
        maturity = date(maturity.year, maturity.month,
                        days_in_month(maturity.year, maturity.month))
    if kind == "aligned":
        # issue exactly N whole periods before maturity => no stub
        step = 12 // freq
        periods = max(1, int(round(((maturity - ref).days / 365.25 + rng.randint(0, 8)) * freq)))
        issue = shift_months(maturity, -periods * step, eom)
        while issue >= ref:
            periods += 1
            issue = shift_months(maturity, -periods * step, eom)
    if issue >= maturity:
        issue = maturity - timedelta(days=rng.randint(30, 400))
    return maturity, issue


def _make_bond_row(rng, index, kind, dc, freq):
    freq = freq or rng.choice(FREQUENCIES)
    dc = dc or rng.choice(DAY_COUNTS)
    eom = rng.random() < 0.3
    maturity, issue = _maturity_and_issue(rng, kind, freq, eom)
    coupon = 0.0 if kind == "zero" else round(rng.uniform(0.004, 0.11), 5)
    if kind == "highyield":
        ytm = 0.30
    elif kind == "negyield":
        ytm = -0.005
    else:
        ytm = round(rng.uniform(0.005, 0.12), 6)
    face = rng.choice(FACES)
    bdc = rng.choice(BDCS)
    bond = FixedRateBond("B%05d" % index, issue, maturity, coupon, float(face), freq,
                         dc, bdc, eom)
    y_text, p_text = repr(ytm), ""
    if rng.random() < 0.4:  # price-given row: quote the price implied by a yield
        try:
            price = round(clean_price_from_yield(bond, REF_SETTLEMENT, ytm), 4)
        except ValueError:
            price = 0.0
        if price >= 0.01:
            y_text, p_text = "", repr(price)
    return [bond.id, _fmt_date(issue), _fmt_date(maturity), repr(coupon), str(face),
            str(freq), dc, bdc, "true" if eom else "false", y_text, p_text]


def _corrupt(row, kind):
    row = list(row)
    iss, mat, cpn, face, freq, dc, yld, prc = 1, 2, 3, 4, 5, 6, 9, 10
    if kind == "bad_date":
        row[iss] = "2024-13-45"
    elif kind == "maturity_before_issue":
        row[iss], row[mat] = row[mat], row[iss]
    elif kind == "negative_face":
        row[face] = "-100"
    elif kind == "bad_frequency":
        row[freq] = "3"
    elif kind == "unknown_day_count":
        row[dc] = "ACT/999"
    elif kind == "both_yield_and_price":
        row[yld], row[prc] = "0.05", "98.5"
    elif kind == "neither_yield_nor_price":
        row[yld], row[prc] = "", ""
    elif kind == "non_numeric_coupon":
        row[cpn] = "abc"
    elif kind == "negative_coupon":
        row[cpn] = "-0.02"
    elif kind == "missing_id":
        row[0] = ""
    elif kind == "too_few_fields":
        row = row[:5]
    elif kind == "already_matured":  # valid term sheet, but matured before settlement
        row[iss] = _fmt_date(REF_SETTLEMENT - timedelta(days=5 * 365))
        row[mat] = _fmt_date(REF_SETTLEMENT - timedelta(days=30))
    return row


def generate_bonds(seed, n):
    rng = random.Random(seed)
    kinds = []
    for i in range(n):
        kinds.append(PLAN[i] if i < len(PLAN) else (rng.choice(RANDOM_KINDS), None, None))
    rows = [_make_bond_row(rng, i + 1, *kinds[i]) for i in range(n)]
    low = len(PLAN) if n > len(PLAN) else 0
    n_bad = min(max(len(CORRUPTIONS), n // 80), max(0, n - low))
    for j, pos in enumerate(sorted(rng.sample(range(low, n), n_bad)) if n_bad else []):
        rows[pos] = _corrupt(rows[pos], CORRUPTIONS[j % len(CORRUPTIONS)])
    return rows


def generate_curve(seed):
    """Upward-sloping zero curve: ~3.0% at the short end rising toward ~5% with a
    concave shape, plus a few basis points of seeded noise (kept increasing)."""
    rng = random.Random(seed + 1000003)
    rows = []
    previous = -1.0
    for t in CURVE_TENORS:
        rate = 0.030 + 0.020 * (1 - math.exp(-t / 8.0)) + rng.uniform(-0.0004, 0.0004)
        rate = max(round(rate, 6), previous + 1e-5)
        rows.append([repr(float(t)), repr(rate)])
        previous = rate
    return rows


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n", type=int, required=True, help="number of bond rows")
    parser.add_argument("--out", required=True, help="output directory")
    args = parser.parse_args(argv)
    if args.n < 1:
        parser.error("--n must be >= 1")
    os.makedirs(args.out, exist_ok=True)
    write_csv(os.path.join(args.out, "bonds.csv"), HEADER, generate_bonds(args.seed, args.n))
    write_csv(os.path.join(args.out, "curve.csv"), ["tenor_years", "zero_rate"],
              generate_curve(args.seed))
    print("generated %d bonds and %d curve pillars in %s (seed %d)"
          % (args.n, len(CURVE_TENORS), args.out, args.seed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
