from __future__ import annotations

from datetime import date

import pytest

from bondengine.calendar import BusinessDayConvention as B, adjust, is_business_day, parse_bdc

D = date


def test_known_weekdays_used_below():
    assert D(2024, 3, 30).weekday() == 5  # Saturday
    assert D(2024, 3, 31).weekday() == 6  # Sunday
    assert D(2024, 6, 15).weekday() == 5  # Saturday


def test_following_over_weekend():
    # Saturday 2024-06-15 -> Monday 2024-06-17
    assert adjust(D(2024, 6, 15), B.FOLLOWING) == D(2024, 6, 17)
    assert adjust(D(2024, 6, 16), B.FOLLOWING) == D(2024, 6, 17)


def test_preceding_over_weekend():
    assert adjust(D(2024, 6, 16), B.PRECEDING) == D(2024, 6, 14)


def test_unadjusted_keeps_weekend():
    assert adjust(D(2024, 6, 15), B.UNADJUSTED) == D(2024, 6, 15)


def test_business_day_is_unchanged():
    for b in B:
        assert adjust(D(2024, 6, 14), b) == D(2024, 6, 14)  # Friday


def test_modified_following_rolls_back_across_month_end():
    # Saturday 2024-03-30: Following would be Mon 2024-04-01 (next month),
    # so Modified Following goes back to Friday 2024-03-29.
    assert adjust(D(2024, 3, 30), B.FOLLOWING) == D(2024, 4, 1)
    assert adjust(D(2024, 3, 30), B.MODIFIED_FOLLOWING) == D(2024, 3, 29)
    assert adjust(D(2024, 3, 31), B.MODIFIED_FOLLOWING) == D(2024, 3, 29)


def test_modified_following_within_month_equals_following():
    assert adjust(D(2024, 6, 15), B.MODIFIED_FOLLOWING) == D(2024, 6, 17)


def test_holidays_are_respected():
    # Fri 2024-03-29 is a holiday: Sat 03-30 Mod Following -> back to Thu 03-28
    hol = {D(2024, 3, 29)}
    assert not is_business_day(D(2024, 3, 29), hol)
    assert adjust(D(2024, 3, 30), B.MODIFIED_FOLLOWING, hol) == D(2024, 3, 28)
    # Mon 2024-04-01 holiday too: Following from Sat 03-30 -> Tue 04-02
    hol2 = {D(2024, 4, 1)}
    assert adjust(D(2024, 3, 30), B.FOLLOWING, hol2) == D(2024, 4, 2)
    # Holiday on a weekday itself
    assert adjust(D(2024, 3, 29), B.FOLLOWING, hol) == D(2024, 4, 1)


def test_parse_bdc():
    assert parse_bdc("modified_following") is B.MODIFIED_FOLLOWING
    assert parse_bdc("ModFollowing") is B.MODIFIED_FOLLOWING
    assert parse_bdc("Following") is B.FOLLOWING
    with pytest.raises(ValueError, match="unknown business day convention"):
        parse_bdc("sideways")
