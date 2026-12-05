"""Edge cases and adversarial inputs for pricing and the yield solver."""
from __future__ import annotations

import math
from datetime import date

import pytest

from bondengine.bond import FixedRateBond
from bondengine.daycount import DayCount
from bondengine.pricing import (
    clean_price_from_yield, dirty_price_from_yield, price_bond, solve_periodic_rate,
    yield_from_dirty_price, yield_from_price, build_profile, cashflows,
)

D = date


def bond(years=10, coupon=0.06, freq=2, dc="ACT/ACT_ICMA", **kw):
    return FixedRateBond("E", D(2024, 6, 15), D(2024 + years, 6, 15), coupon, 100.0,
                         freq, dc, **kw)


def test_settlement_at_or_after_maturity_rejected():
    b = bond(5)
    with pytest.raises(ValueError, match="on or after maturity"):
        clean_price_from_yield(b, b.maturity_date, 0.05)
    with pytest.raises(ValueError, match="on or after maturity"):
        cashflows(b, D(2040, 1, 1))


def test_settlement_before_issue_rejected():
    with pytest.raises(ValueError, match="before issue"):
        clean_price_from_yield(bond(5), D(2024, 6, 14), 0.05)


@pytest.mark.parametrize("price", [0, -1.0, float("nan"), float("inf"), -float("inf"), "100"])
def test_non_positive_or_invalid_price_rejected(price):
    b = bond(5)
    with pytest.raises(ValueError, match="price must be"):
        yield_from_price(b, b.issue_date, price)
    with pytest.raises(ValueError, match="price must be"):
        yield_from_dirty_price(b, b.issue_date, price)


def test_unreachable_prices_rejected_with_clear_error():
    b = bond(2, coupon=0.05, freq=1)
    with pytest.raises(ValueError, match="unreachable"):
        yield_from_price(b, b.issue_date, 1e15)       # needs yield below -99.9999%
    with pytest.raises(ValueError, match="unreachable"):
        yield_from_price(b, b.issue_date, 1e-300)     # needs absurdly high yield


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
@pytest.mark.parametrize("y", [-0.005, 0.5, 0.3, 0.0, 1e-9])
def test_extreme_yields_converge(freq, y):
    b = bond(10, freq=freq)
    clean = clean_price_from_yield(b, b.issue_date, y)
    sol = yield_from_price(b, b.issue_date, clean)
    assert sol.ytm == pytest.approx(y, abs=1e-9)


def test_invalid_yield_rejected():
    b = bond(5)
    with pytest.raises(ValueError, match="periodic yield"):
        clean_price_from_yield(b, b.issue_date, -2.0)  # r = -1 for freq 2
    with pytest.raises(ValueError):
        clean_price_from_yield(b, b.issue_date, float("nan"))


def test_fifty_year_bond():
    b = bond(50, coupon=0.04)
    clean = clean_price_from_yield(b, b.issue_date, 0.045)
    assert 0 < clean < 100
    assert yield_from_price(b, b.issue_date, clean).ytm == pytest.approx(0.045, abs=1e-10)


def test_fifty_year_monthly_coupon_bond():
    b = bond(50, coupon=0.05, freq=12)
    assert len(cashflows(b, b.issue_date)) == 600
    clean = clean_price_from_yield(b, D(2030, 3, 3), 0.30)
    assert yield_from_price(b, D(2030, 3, 3), clean).ytm == pytest.approx(0.30, abs=1e-10)


def test_monthly_coupons_par_pricing():
    b = bond(3, coupon=0.06, freq=12)
    assert clean_price_from_yield(b, b.issue_date, 0.06) == pytest.approx(100.0, abs=1e-9)


def test_one_day_before_maturity():
    b = bond(1, freq=1, coupon=0.05)
    s = D(2025, 6, 14)
    flows = cashflows(b, s)
    assert len(flows) == 1
    dirty = dirty_price_from_yield(b, s, 0.05)
    assert dirty == pytest.approx(105 / 1.05 ** (1 / 365), rel=1e-12)
    assert yield_from_price(b, s, clean_price_from_yield(b, s, 0.05)).ytm == pytest.approx(0.05, abs=1e-9)


def test_30_360_collapsed_day_counts_still_price():
    # Feb 28 -> Aug 31 under 30E/360 is 182 "days" (> a 180-day period) and the day
    # before maturity collapses to the same value as maturity; engine must still
    # keep the first flow strictly in the future so the price depends on yield.
    b = FixedRateBond("C", D(2023, 8, 31), D(2024, 8, 31), 0.05, 100.0, 2, "30E/360")
    for s in (D(2024, 8, 30), D(2024, 2, 28), D(2024, 2, 29)):
        prof = build_profile(b, s)
        assert all(t > 0 for t in prof.times)
        clean = clean_price_from_yield(b, s, 0.07)
        assert yield_from_price(b, s, clean).ytm == pytest.approx(0.07, abs=1e-9)


def test_newton_falls_back_to_bisection_when_started_far_right_of_root():
    # Zero coupon, 30 annual periods, target 5.0 -> r = (100/5)^(1/30) - 1.
    times, amounts, target = (30.0,), (100.0,), 5.0
    exact = (100 / 5.0) ** (1 / 30.0) - 1
    good = solve_periodic_rate(times, amounts, target)
    assert not good.used_bisection and good.rate == pytest.approx(exact, abs=1e-12)
    # Starting at r = 5 (far right), Newton's first step jumps below -100%.
    bad = solve_periodic_rate(times, amounts, target, initial_rate=5.0)
    assert bad.used_bisection
    assert bad.rate == pytest.approx(exact, abs=1e-10)
    assert bad.iterations > good.iterations


def test_solver_iterations_are_small_for_typical_bond():
    b = bond(10)
    sol = yield_from_price(b, b.issue_date, 95.0)
    assert sol.iterations <= 8 and not sol.used_bisection


def test_price_bond_requires_exactly_one_input():
    b = bond(5)
    with pytest.raises(ValueError, match="exactly one"):
        price_bond(b, b.issue_date)
    with pytest.raises(ValueError, match="exactly one"):
        price_bond(b, b.issue_date, ytm=0.05, clean_price=100.0)


def test_every_day_count_prices_and_round_trips():
    for dc in DayCount:
        b = bond(7, dc=dc.value, coupon=0.045)
        s = D(2026, 1, 20)
        clean = clean_price_from_yield(b, s, 0.052)
        assert yield_from_price(b, s, clean).ytm == pytest.approx(0.052, abs=1e-9)
