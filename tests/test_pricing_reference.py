"""Hand-verified reference values for the pricing engine."""
from __future__ import annotations

from datetime import date

import pytest

from bondengine.bond import FixedRateBond
from bondengine.pricing import (
    accrued_interest, build_profile, cashflows, clean_price_from_yield,
    dirty_price_from_yield, dv01, macaulay_duration, modified_duration, convexity,
    price_bond, yield_from_price,
)

D = date


def ten_year_6pct(day_count="ACT/ACT_ICMA"):
    return FixedRateBond("T10", D(2024, 6, 15), D(2034, 6, 15), 0.06, 100.0, 2, day_count)


@pytest.mark.parametrize("day_count", ["ACT/ACT_ICMA", "30/360", "30E/360"])
@pytest.mark.parametrize("ytm, expected", [(0.08, 86.4097), (0.04, 116.3514), (0.06, 100.0)])
def test_ten_year_six_percent_on_coupon_date(day_count, ytm, expected):
    # 20 semiannual coupons of 3.00, periodic rate r = y/2, n = 20.
    # price = 3 * (1 - (1+r)^-20) / r + 100 * (1+r)^-20
    #  y = 8%: r = 0.04, 1.04^-20 = 0.456387
    #     3 * (1 - 0.456387) / 0.04 = 3 * 13.59033 = 40.77099
    #     + 100 * 0.456387 = 45.6387   ->  86.4097
    #  y = 4%: r = 0.02, 1.02^-20 = 0.672971
    #     3 * (1 - 0.672971) / 0.02 = 3 * 16.35143 = 49.05429
    #     + 67.2971                    -> 116.3514
    #  y = 6%: r = 0.03, coupon == yield, price is par -> 100
    b = ten_year_6pct(day_count)
    assert clean_price_from_yield(b, b.issue_date, ytm) == pytest.approx(expected, abs=1e-4)
    assert accrued_interest(b, b.issue_date) == 0.0


def test_accrued_on_every_coupon_date_is_zero():
    b = ten_year_6pct()
    for d in b.schedule().accrual_dates[:-1]:
        assert accrued_interest(b, d) == 0.0


def test_accrued_actual_days_icma():
    # Period 2024-06-15 -> 2024-12-15 has 183 days (15 + 31 + 31 + 30 + 31 + 30 + 15
    # -> Jun15-Jul15 30, Aug15 31, Sep15 31, Oct15 30, Nov15 31, Dec15 30 = 183).
    # Settlement 2024-09-15 is 92 days in (30 + 31 + 31). accrued = 3 * 92 / 183.
    b = ten_year_6pct()
    assert accrued_interest(b, D(2024, 9, 15)) == pytest.approx(3 * 92 / 183)
    assert accrued_interest(b, D(2024, 9, 15)) == pytest.approx(1.508197, abs=1e-6)


def test_accrued_30_360():
    # 30/360 elapsed Jun 15 -> Sep 15 = 90 days of a 180-day period: 3 * 90/180 = 1.5
    b = ten_year_6pct("30/360")
    assert accrued_interest(b, D(2024, 9, 15)) == pytest.approx(1.5)
    # Jun 15 -> Sep 20 = 95 days: 3 * 95/180
    assert accrued_interest(b, D(2024, 9, 20)) == pytest.approx(3 * 95 / 180)


def test_street_fractional_period_and_par_identity():
    # 1y 6% semiannual, settle 2024-09-15 (92 of 183 days elapsed, 91 remaining).
    # w = 91/183. Flows: 3 at t = w and 103 at t = w + 1, r = y/2.
    b = FixedRateBond("S", D(2024, 6, 15), D(2025, 6, 15), 0.06, 100.0, 2, "ACT/ACT_ICMA")
    s = D(2024, 9, 15)
    w = 91 / 183
    r = 0.03
    expected_dirty = 3 / (1 + r) ** w + 103 / (1 + r) ** (w + 1)
    assert dirty_price_from_yield(b, s, 0.06) == pytest.approx(expected_dirty, rel=1e-13)
    # At y = coupon the dirty price is 100 * (1 + r)^e with e = 92/183 elapsed:
    # value at the next coupon is 103, discounted back w periods = 100 * 1.03^(1 - w)
    assert dirty_price_from_yield(b, s, 0.06) == pytest.approx(100 * 1.03 ** (92 / 183), rel=1e-12)
    # clean = dirty - accrued
    assert clean_price_from_yield(b, s, 0.06) == pytest.approx(
        100 * 1.03 ** (92 / 183) - 3 * 92 / 183, rel=1e-12)


def test_short_first_stub_flows_and_pricing():
    # Issue 2024-08-01, maturity 2026-05-15, semiannual 6%. First coupon 2024-11-15.
    # Stub = 106 days (Aug1->Sep1 31, Oct1 30, Nov1 31, Nov15 14); the regular
    # reference period 2024-05-15 -> 2024-11-15 has 184 days. q = 106/184.
    b = FixedRateBond("STUB", D(2024, 8, 1), D(2026, 5, 15), 0.06, 100.0, 2, "ACT/ACT_ICMA")
    flows = cashflows(b, b.issue_date)
    assert [f.date for f in flows] == [D(2024, 11, 15), D(2025, 5, 15),
                                       D(2025, 11, 15), D(2026, 5, 15)]
    assert flows[0].amount == pytest.approx(3 * 106 / 184)
    assert flows[1].amount == pytest.approx(3.0)
    assert flows[-1].amount == pytest.approx(103.0)
    assert accrued_interest(b, b.issue_date) == 0.0
    # w = q (nothing accrued yet) = 106/184; at y = 6% price follows the street formula
    r = 0.03
    q = 106 / 184
    expected = (3 * q / (1 + r) ** q + 3 / (1 + r) ** (q + 1)
                + 3 / (1 + r) ** (q + 2) + 103 / (1 + r) ** (q + 3))
    assert dirty_price_from_yield(b, b.issue_date, 0.06) == pytest.approx(expected, rel=1e-13)


def test_final_period_has_single_flow():
    b = ten_year_6pct()
    s = D(2034, 3, 15)  # inside the last period 2033-12-15 -> 2034-06-15
    flows = cashflows(b, s)
    assert len(flows) == 1
    assert flows[0].amount == pytest.approx(103.0)


def test_cashflows_are_future_only_and_exclude_settlement_coupon():
    b = ten_year_6pct()
    s = D(2025, 6, 15)  # on a coupon date: that coupon belongs to the seller
    flows = cashflows(b, s)
    assert flows[0].date == D(2025, 12, 15)
    assert len(flows) == 18


def test_payment_date_adjusted_but_pricing_date_scheduled():
    # 2024-06-15 is a Saturday
    b = FixedRateBond("A", D(2023, 6, 15), D(2024, 6, 15), 0.05, 1000.0, 1,
                      "ACT/ACT_ICMA", "FOLLOWING")
    flow = cashflows(b, D(2023, 6, 15))[0]
    assert flow.date == D(2024, 6, 15)
    assert flow.payment_date == D(2024, 6, 17)
    assert flow.amount == pytest.approx(1050.0)  # face 1000 scales currency amounts


def test_zero_coupon_price_and_duration():
    # 5y zero, annual, y = 4%: price = 100 / 1.04^5 = 82.1927
    b = FixedRateBond("Z", D(2024, 6, 15), D(2029, 6, 15), 0.0, 100.0, 1, "ACT/ACT_ICMA")
    assert clean_price_from_yield(b, b.issue_date, 0.04) == pytest.approx(82.19271, abs=1e-5)
    # Macaulay = time to maturity = 5 years; modified = 5 / 1.04
    assert macaulay_duration(b, b.issue_date, 0.04) == pytest.approx(5.0, abs=1e-12)
    assert modified_duration(b, b.issue_date, 0.04) == pytest.approx(5 / 1.04, abs=1e-12)
    # convexity = t (t+1) / (1+r)^2 = 30 / 1.0816
    assert convexity(b, b.issue_date, 0.04) == pytest.approx(30 / 1.04 ** 2, abs=1e-10)


def test_par_bond_duration_two_year_semiannual():
    # 2y, 6% semiannual at par (y = 6%): flows 3,3,3,103 at t = 0.5,1,1.5,2 years.
    # PV of flows (v = 1/1.03): 2.912621, 2.827787, 2.745425, 91.514166 (sum 100)
    # t-weighted: 0.5*2.912621 = 1.456311; 1*2.827787 = 2.827787;
    #             1.5*2.745425 = 4.118138; 2*91.514166 = 183.028332; sum = 191.430568
    # Macaulay = 191.430568 / 100 = 1.914306 years
    b = FixedRateBond("P", D(2024, 6, 15), D(2026, 6, 15), 0.06, 100.0, 2, "ACT/ACT_ICMA")
    assert macaulay_duration(b, b.issue_date, 0.06) == pytest.approx(1.914306, abs=1e-6)
    assert modified_duration(b, b.issue_date, 0.06) == pytest.approx(1.914306 / 1.03, abs=1e-6)
    assert dv01(b, b.issue_date, 0.06) == pytest.approx(100 * (1.914306 / 1.03) * 1e-4, abs=1e-8)


def test_price_bond_from_yield_and_from_price_agree():
    b = ten_year_6pct()
    s = D(2025, 3, 10)
    from_y = price_bond(b, s, ytm=0.071)
    from_p = price_bond(b, s, clean_price=from_y.clean)
    assert from_p.ytm == pytest.approx(0.071, abs=1e-12)
    assert from_p.dirty == pytest.approx(from_y.dirty, abs=1e-9)
    assert from_y.iterations == 0 and from_p.iterations > 0


def test_yield_recovers_reference_yield():
    b = ten_year_6pct()
    assert yield_from_price(b, b.issue_date, 86.4096736550322).ytm == pytest.approx(0.08, abs=1e-10)
