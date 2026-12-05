from __future__ import annotations

import math
from datetime import date, timedelta

import pytest
from hypothesis import assume, given, settings, strategies as st

from bondengine.bond import FixedRateBond
from bondengine.curve import (
    ZeroCurve, dirty_price_from_curve, price_from_curve, z_spread_from_price,
)
from bondengine.pricing import (
    accrued_interest, build_profile, clean_price_from_yield, yield_from_price,
)
from test_pricing_invariants import bonds_with_settlement

D = date
FAST = settings(derandomize=True, max_examples=120, deadline=None)


def exact_annual_bond(years=3, coupon=0.05, dc="ACT/ACT_ICMA"):
    """Issue 2025-01-15 -> maturity: flows fall exactly 365*k days apart (no Feb 29
    in between for the first three years), so t = 1, 2, 3 calendar years exactly."""
    return FixedRateBond("X", D(2025, 1, 15), D(2025 + years, 1, 15), coupon, 100.0, 1, dc)


# ----------------------------- ZeroCurve ---------------------------------

def test_interpolation_and_flat_extrapolation():
    c = ZeroCurve.from_pillars([(1.0, 0.03), (3.0, 0.05), (10.0, 0.06)])
    assert c.zero_rate(1.0) == 0.03 and c.zero_rate(3.0) == 0.05 and c.zero_rate(10.0) == 0.06
    # linear between pillars: 2y is halfway between 3% and 5%
    assert c.zero_rate(2.0) == pytest.approx(0.04)
    # 6.5y: 0.05 + (6.5 - 3)/(10 - 3) * (0.06 - 0.05) = 0.055
    assert c.zero_rate(6.5) == pytest.approx(0.055)
    assert c.zero_rate(0.01) == 0.03        # flat before the first pillar
    assert c.zero_rate(40.0) == 0.06        # flat after the last pillar


def test_single_pillar_curve_is_flat_and_discount_factor():
    c = ZeroCurve((5.0,), (0.04,))
    assert c.zero_rate(0.5) == c.zero_rate(30) == 0.04
    assert c.discount_factor(2.0) == pytest.approx(math.exp(-0.08))
    assert c.discount_factor(2.0, 0.01) == pytest.approx(math.exp(-0.10))


@pytest.mark.parametrize("tenors, rates, message", [
    ((), (), "at least one pillar"),
    ((1.0, 2.0), (0.03,), "2 tenors but 1 rates"),
    ((0.0, 1.0), (0.03, 0.04), "tenor must be a finite number > 0"),
    ((-1.0, 1.0), (0.03, 0.04), "tenor must be a finite number > 0"),
    ((float("nan"), 1.0), (0.03, 0.04), "tenor must be a finite number > 0"),
    ((float("inf"),), (0.03,), "tenor must be a finite number > 0"),
    ((1.0, 2.0), (0.03, float("nan")), "zero rate must be a finite number"),
    ((1.0, 2.0), (float("inf"), 0.03), "zero rate must be a finite number"),
    ((2.0, 1.0), (0.03, 0.04), "sorted ascending"),
    ((1.0, 3.0, 2.0), (0.03, 0.04, 0.05), "sorted ascending"),
    ((1.0, 1.0), (0.03, 0.04), "duplicate tenor"),
    (("1", 2.0), (0.03, 0.04), "tenor must be a finite number > 0"),
])
def test_pillar_validation_errors(tenors, rates, message):
    with pytest.raises(ValueError, match=message):
        ZeroCurve(tenors, rates)


def test_negative_rates_are_allowed():
    c = ZeroCurve((1.0, 2.0), (-0.005, 0.01))
    assert c.zero_rate(1.5) == pytest.approx(0.0025)


@FAST
@given(st.lists(st.tuples(st.floats(min_value=0.01, max_value=60), st.floats(min_value=-0.02, max_value=0.15)),
                min_size=1, max_size=8, unique_by=lambda p: p[0]),
       st.floats(min_value=0.001, max_value=80))
def test_interpolated_rate_stays_between_neighbouring_pillars(pillars, t):
    pillars.sort()
    c = ZeroCurve.from_pillars(pillars)
    z = c.zero_rate(t)
    assert min(c.rates) - 1e-15 <= z <= max(c.rates) + 1e-15
    for tenor, rate in pillars:
        assert c.zero_rate(tenor) == rate


# ------------------------- curve pricing, hand values ----------------------

def test_zero_coupon_on_flat_curve():
    # 2y zero, flat 4% continuous: 100 * exp(-0.04 * 2) = 100 * 0.9231163 = 92.31163
    b = FixedRateBond("Z", D(2025, 1, 15), D(2027, 1, 15), 0.0, 100.0, 1, "ACT/ACT_ICMA")
    c = ZeroCurve((1.0,), (0.04,))
    assert price_from_curve(b, c, b.issue_date) == pytest.approx(92.31163, abs=1e-5)
    # with a 1% z-spread: 100 * exp(-0.05 * 2) = 100 * 0.9048374 = 90.48374
    assert price_from_curve(b, c, b.issue_date, z_spread=0.01) == pytest.approx(90.48374, abs=1e-5)


def test_coupon_bond_on_flat_and_sloped_curve():
    b = exact_annual_bond(years=2, coupon=0.05)       # flows 5 at t=1, 105 at t=2
    flat = ZeroCurve((1.0,), (0.04,))
    # 5 * exp(-0.04) + 105 * exp(-0.08) = 5 * 0.9607894 + 105 * 0.9231163
    #                                    = 4.803947 + 96.927212 = 101.731164
    assert price_from_curve(b, flat, b.issue_date) == pytest.approx(101.731164, abs=1e-5)
    # sloped curve 3% at 1y -> 5% at 3y gives z(2) = 4%:
    # 5 * exp(-0.03) + 105 * exp(-0.08) = 4.852228 + 96.927212 = 101.779444
    sloped = ZeroCurve((1.0, 3.0), (0.03, 0.05))
    assert price_from_curve(b, sloped, b.issue_date) == pytest.approx(101.779444, abs=1e-5)


def test_clean_is_dirty_minus_accrued_mid_period():
    b = FixedRateBond("M", D(2024, 6, 15), D(2029, 6, 15), 0.06, 100.0, 2, "ACT/ACT_ICMA")
    s = D(2025, 3, 10)
    c = ZeroCurve((1.0, 5.0), (0.03, 0.04))
    assert price_from_curve(b, c, s) == pytest.approx(
        dirty_price_from_curve(b, c, s) - accrued_interest(b, s), abs=1e-12)
    prof = build_profile(b, s)
    assert price_from_curve(b, c, s, profile=prof) == price_from_curve(b, c, s)


def test_parallel_shift_equals_z_spread():
    b = FixedRateBond("P", D(2024, 6, 15), D(2034, 6, 15), 0.05, 100.0, 2, "30/360")
    s = D(2025, 2, 3)
    pillars = [(0.5, 0.02), (2.0, 0.03), (8.0, 0.045)]
    base = ZeroCurve.from_pillars(pillars)
    shifted = ZeroCurve.from_pillars([(t, z + 0.0125) for t, z in pillars])
    assert price_from_curve(b, shifted, s) == pytest.approx(
        price_from_curve(b, base, s, z_spread=0.0125), abs=1e-10)


# ------------------------------- z-spread ----------------------------------

def test_z_spread_recovers_known_spread_exactly():
    b = exact_annual_bond(years=3, coupon=0.05)
    c = ZeroCurve((1.0, 5.0), (0.03, 0.04))
    for z in (-0.01, 0.0, 0.0125, 0.08):
        price = price_from_curve(b, c, b.issue_date, z_spread=z)
        sol = z_spread_from_price(b, c, b.issue_date, price)
        assert sol.z_spread == pytest.approx(z, abs=1e-11)
        assert sol.iterations <= 10 and not sol.used_bisection


@FAST
@given(bonds_with_settlement(max_years=30), st.floats(min_value=-0.02, max_value=0.4),
       st.lists(st.floats(min_value=-0.01, max_value=0.12), min_size=1, max_size=5),
       st.floats(min_value=0.5, max_value=3.0))
def test_z_spread_round_trip(case, z, rates, spacing):
    bond, s = case
    curve = ZeroCurve(tuple(spacing * (k + 1) for k in range(len(rates))), tuple(rates))
    price = price_from_curve(bond, curve, s, z_spread=z)
    assume(price > 0)
    assert z_spread_from_price(bond, curve, s, price).z_spread == pytest.approx(z, abs=1e-9)


@FAST
@given(bonds_with_settlement(), st.floats(min_value=-0.01, max_value=0.3),
       st.floats(min_value=1e-4, max_value=0.05))
def test_curve_price_strictly_decreasing_in_z_spread(case, z, step):
    bond, s = case
    c = ZeroCurve((1.0, 10.0), (0.02, 0.05))
    assert dirty_price_from_curve(bond, c, s, z + step) < dirty_price_from_curve(bond, c, s, z)


def test_flat_curve_matches_equivalent_yield_exactly_on_whole_years():
    # f = 1, t = 1, 2, 3 exactly: exp(-z t) == (1 + y)^-t when y = exp(z) - 1.
    b = exact_annual_bond(years=3, coupon=0.05)
    for z in (-0.004, 0.0, 0.03, 0.12):
        y = math.exp(z) - 1
        flat = ZeroCurve((2.0,), (z,))
        assert price_from_curve(b, flat, b.issue_date) == pytest.approx(
            clean_price_from_yield(b, b.issue_date, y), abs=1e-11)


@FAST
@given(st.floats(min_value=-0.01, max_value=0.4), st.floats(min_value=-0.01, max_value=0.15))
def test_z_spread_over_flat_curve_is_log_yield_difference(y, z0):
    # (1 + y)^-t = exp(-ln(1+y) t), so over a flat curve z0 the spread is ln(1+y) - z0.
    b = exact_annual_bond(years=3, coupon=0.045)
    flat = ZeroCurve((1.0,), (z0,))
    price = clean_price_from_yield(b, b.issue_date, y)
    assert z_spread_from_price(b, flat, b.issue_date, price).z_spread == pytest.approx(
        math.log1p(y) - z0, abs=1e-10)


def test_flat_curve_semiannual_is_close_to_equivalent_yield():
    # Calendar time (days/365) and period count differ by a few days, so equality is
    # approximate: y = 2 (exp(z/2) - 1).
    b = FixedRateBond("S", D(2025, 1, 15), D(2035, 1, 15), 0.05, 100.0, 2, "ACT/ACT_ICMA")
    z = 0.045
    y = 2 * (math.exp(z / 2) - 1)
    assert price_from_curve(b, ZeroCurve((1.0,), (z,)), b.issue_date) == pytest.approx(
        clean_price_from_yield(b, b.issue_date, y), rel=1e-3)


def test_z_spread_rejects_bad_and_unreachable_prices():
    b = exact_annual_bond()
    c = ZeroCurve((1.0,), (0.03,))
    for bad in (0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="price must be"):
            z_spread_from_price(b, c, b.issue_date, bad)
    with pytest.raises(ValueError, match="cannot be matched by any z-spread"):
        z_spread_from_price(b, c, b.issue_date, 1e30)
    with pytest.raises(ValueError, match="cannot be matched by any z-spread"):
        z_spread_from_price(b, c, b.issue_date, 1e-300)


def test_settlement_rules_and_invalid_spread():
    b = exact_annual_bond()
    c = ZeroCurve((1.0,), (0.03,))
    with pytest.raises(ValueError, match="on or after maturity"):
        price_from_curve(b, c, b.maturity_date)
    with pytest.raises(ValueError, match="before issue"):
        price_from_curve(b, c, D(2024, 1, 1))
    with pytest.raises(ValueError, match="z_spread must be finite"):
        price_from_curve(b, c, b.issue_date, z_spread=float("nan"))


@FAST
@given(bonds_with_settlement(), st.floats(min_value=0.0, max_value=0.2))
def test_curve_functions_are_deterministic(case, z):
    bond, s = case
    c = ZeroCurve((1.0, 7.0), (0.02, 0.05))
    assert price_from_curve(bond, c, s, z) == price_from_curve(bond, c, s, z)
    p = price_from_curve(bond, c, s, z)
    assume(p > 0)
    assert z_spread_from_price(bond, c, s, p) == z_spread_from_price(bond, c, s, p)


def test_z_spread_of_yield_priced_bond_is_consistent_with_yield_solver():
    # Price a bond at 6%; its z-spread over a 3% flat curve should be near
    # ln(1.03) ... (semiannual) i.e. close to 6% - 3% in continuous terms.
    b = FixedRateBond("C", D(2025, 1, 15), D(2035, 1, 15), 0.06, 100.0, 2, "ACT/ACT_ICMA")
    price = clean_price_from_yield(b, b.issue_date, 0.06)
    zs = z_spread_from_price(b, ZeroCurve((1.0,), (0.03,)), b.issue_date, price).z_spread
    assert zs == pytest.approx(2 * math.log1p(0.03) - 0.03, abs=2e-3)
    assert yield_from_price(b, b.issue_date, price).ytm == pytest.approx(0.06, abs=1e-10)
