from __future__ import annotations

import dataclasses
from datetime import date, datetime

import pytest

from bondengine.bond import FixedRateBond
from bondengine.calendar import BusinessDayConvention
from bondengine.daycount import DayCount

D = date


def make(**overrides):
    base = dict(id="B1", issue_date=D(2024, 1, 15), maturity_date=D(2034, 1, 15),
                coupon_rate=0.05, face=100.0, frequency=2, day_count="ACT/ACT_ICMA")
    base.update(overrides)
    return FixedRateBond(**base)


def test_valid_bond_and_string_coercion():
    b = make(bdc="modified_following", eom=True)
    assert b.day_count is DayCount.ACT_ACT_ICMA
    assert b.bdc is BusinessDayConvention.MODIFIED_FOLLOWING
    assert not b.is_zero_coupon
    assert make(coupon_rate=0.0).is_zero_coupon


def test_bond_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        make().coupon_rate = 0.07


@pytest.mark.parametrize("overrides, message", [
    (dict(maturity_date=D(2024, 1, 15)), "after issue_date"),
    (dict(maturity_date=D(2023, 1, 15)), "after issue_date"),
    (dict(face=0), "face"),
    (dict(face=-5.0), "face"),
    (dict(face=float("nan")), "face"),
    (dict(face=float("inf")), "face"),
    (dict(frequency=3), "frequency"),
    (dict(frequency=0), "frequency"),
    (dict(frequency=2.0), "frequency"),
    (dict(frequency=True), "frequency"),
    (dict(coupon_rate=-0.01), "coupon_rate"),
    (dict(coupon_rate=float("nan")), "coupon_rate"),
    (dict(day_count="ACT/999"), "unknown day count"),
    (dict(day_count=None), "unknown day count"),
    (dict(bdc="sideways"), "unknown business day convention"),
    (dict(eom="yes"), "eom"),
    (dict(issue_date="2024-01-15"), "datetime.date"),
    (dict(issue_date=datetime(2024, 1, 15)), "datetime.date"),
])
def test_invalid_term_sheets_raise_value_error(overrides, message):
    with pytest.raises(ValueError, match=message):
        make(**overrides)


def test_schedule_method_uses_bond_terms():
    s = make().schedule()
    assert s.num_periods == 20
