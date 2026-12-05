"""Property-based invariants (hypothesis, deterministic)."""
from __future__ import annotations

from datetime import date, timedelta

import pytest
from hypothesis import given, settings, strategies as st

from bondengine.bond import FixedRateBond
from bondengine.calendar import BusinessDayConvention
from bondengine.daycount import DayCount
from bondengine.pricing import (
    accrued_interest, build_profile, cashflows, clean_price_from_yield, convexity,
    dirty_price_from_yield, dv01, macaulay_duration, modified_duration, price_bond,
    yield_from_price,
)

FAST = settings(derandomize=True, max_examples=150, deadline=None)
FREQS = [1, 2, 4, 12]


@st.composite
def bonds_with_settlement(draw, max_years=30, zero_ok=True, day_counts=None):
    issue = draw(st.dates(min_value=date(2000, 1, 1), max_value=date(2040, 12, 31)))
    days = draw(st.integers(min_value=45, max_value=365 * max_years))
    maturity = issue + timedelta(days=days)
    coupon = draw(st.sampled_from([0.0, 0.0125, 0.03, 0.05, 0.0825, 0.15]) if zero_ok
                  else st.floats(min_value=0.001, max_value=0.2))
    bond = FixedRateBond(
        "H", issue, maturity, coupon, 100.0, draw(st.sampled_from(FREQS)),
        draw(st.sampled_from(day_counts or list(DayCount))),
        draw(st.sampled_from(list(BusinessDayConvention))), draw(st.booleans()))
    settlement = issue + timedelta(days=draw(st.integers(min_value=0, max_value=days - 1)))
    return bond, settlement


yields = st.floats(min_value=-0.005, max_value=0.5)


@FAST
@given(bonds_with_settlement(), yields)
def test_round_trip_yield_price_yield(case, y):
    bond, s = case
    clean = clean_price_from_yield(bond, s, y)
    assert clean > 0
    back = yield_from_price(bond, s, clean)
    assert back.ytm == pytest.approx(y, abs=1e-9)


@FAST
@given(bonds_with_settlement(), yields)
def test_dirty_equals_clean_plus_accrued(case, y):
    bond, s = case
    dirty = dirty_price_from_yield(bond, s, y)
    assert dirty == pytest.approx(clean_price_from_yield(bond, s, y) + accrued_interest(bond, s),
                                  abs=1e-12)


@FAST
@given(bonds_with_settlement(), st.floats(min_value=-0.005, max_value=0.45),
       st.floats(min_value=1e-4, max_value=0.05))
def test_price_strictly_decreasing_in_yield_and_convexity_positive(case, y, step):
    bond, s = case
    assert dirty_price_from_yield(bond, s, y + step) < dirty_price_from_yield(bond, s, y)
    assert convexity(bond, s, y) > 0
    assert modified_duration(bond, s, y) > 0


@FAST
@given(bonds_with_settlement(zero_ok=False))
def test_coupon_equals_yield_on_coupon_date_prices_at_par(case):
    bond, _ = case
    sched = bond.schedule()
    dates = list(sched.accrual_dates[1:-1])        # interior coupon dates (period starts)
    if not sched.short_first_stub:
        dates.append(sched.accrual_dates[0])       # issue date starts a regular period
    for d in dates:
        # coupon == yield and nothing accrued: the bond is worth exactly par
        assert clean_price_from_yield(bond, d, bond.coupon_rate) == pytest.approx(100.0, abs=1e-9)


@FAST
@given(bonds_with_settlement())
def test_accrued_bounds(case):
    bond, s = case
    sched = bond.schedule()
    unit = 100.0 * bond.coupon_rate / bond.frequency
    accrued = accrued_interest(bond, s)
    assert 0.0 <= accrued < unit or (unit == 0.0 and accrued == 0.0)
    if s in sched.accrual_dates:
        assert accrued == 0.0


@FAST
@given(bonds_with_settlement(), st.booleans())
def test_undiscounted_cash_flows_are_remaining_coupons_plus_face(case, _):
    bond, s = case
    sched = bond.schedule()
    flows = cashflows(bond, s)
    remaining = [d for d in sched.accrual_dates[1:] if d > s]
    assert [f.date for f in flows] == remaining
    unit = bond.face * bond.coupon_rate / bond.frequency
    total = sum(f.amount for f in flows)
    stub_in_flows = sched.short_first_stub and s < sched.accrual_dates[1]
    if not stub_in_flows:
        assert total == pytest.approx(len(remaining) * unit + bond.face, rel=1e-12)
    else:
        assert (len(remaining) - 1) * unit + bond.face <= total <= len(remaining) * unit + bond.face + 1e-9


@FAST
@given(bonds_with_settlement(max_years=20), st.floats(min_value=0.0, max_value=0.3))
def test_analytic_risk_matches_finite_differences(case, y):
    bond, s = case
    h = 1e-4
    p0 = dirty_price_from_yield(bond, s, y)
    up = dirty_price_from_yield(bond, s, y + h)
    dn = dirty_price_from_yield(bond, s, y - h)
    assert modified_duration(bond, s, y) == pytest.approx(-(up - dn) / (2 * h * p0), rel=1e-5)
    assert convexity(bond, s, y) == pytest.approx((up + dn - 2 * p0) / (h * h * p0), rel=1e-5)
    assert dv01(bond, s, y) == pytest.approx(-(up - dn) / 2 * 1e-4 / h, rel=1e-5)


@FAST
@given(st.dates(min_value=date(2000, 1, 1), max_value=date(2040, 12, 31)).filter(lambda d: d.day <= 28),
       st.integers(min_value=1, max_value=40), st.sampled_from(FREQS),
       st.sampled_from(list(DayCount)), st.floats(min_value=-0.005, max_value=0.4))
def test_zero_coupon_macaulay_equals_time_to_maturity(issue, years, freq, dc, y):
    maturity = date(issue.year + years, issue.month, issue.day)
    bond = FixedRateBond("Z", issue, maturity, 0.0, 100.0, freq, dc)
    assert macaulay_duration(bond, issue, y) == pytest.approx(years, abs=1e-10)


@FAST
@given(bonds_with_settlement(), yields)
def test_determinism_bit_identical(case, y):
    bond, s = case
    assert price_bond(bond, s, ytm=y) == price_bond(bond, s, ytm=y)
    clean = clean_price_from_yield(bond, s, y)
    assert price_bond(bond, s, clean_price=clean) == price_bond(bond, s, clean_price=clean)
    assert build_profile(bond, s) == build_profile(bond, s)
