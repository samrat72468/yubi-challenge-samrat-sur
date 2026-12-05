from __future__ import annotations

from datetime import date

import pytest
from hypothesis import given, settings, strategies as st

from bondengine.daycount import (
    DayCount, act_act_icma, act_act_icma_over_periods, parse_day_count, year_fraction,
)

D = date


def test_reference_period_2003_11_01_to_2004_05_01():
    start, end = D(2003, 11, 1), D(2004, 5, 1)
    # 2003-11-01 -> 2004-01-01 = 30 (Nov) + 31 (Dec) = 61 days, in a 365-day year
    # 2004-01-01 -> 2004-05-01 = 31 + 29 + 31 + 30 = 121 days, in a 366-day year
    assert year_fraction(DayCount.ACT_ACT_ISDA, start, end) == pytest.approx(61 / 365 + 121 / 366)
    assert year_fraction(DayCount.ACT_ACT_ISDA, start, end) == pytest.approx(0.497724, abs=1e-6)
    # 61 + 121 = 182 actual days
    assert year_fraction(DayCount.ACT_365F, start, end) == pytest.approx(182 / 365)
    assert year_fraction(DayCount.ACT_360, start, end) == pytest.approx(182 / 360)
    # 30/360: 6 months * 30 = 180 days -> 0.5
    assert year_fraction(DayCount.THIRTY_360_US, start, end) == pytest.approx(0.5)
    assert year_fraction(DayCount.THIRTY_E_360, start, end) == pytest.approx(0.5)
    # ICMA, semiannual, this period as its own reference period: 182 / (2 * 182)
    assert year_fraction(DayCount.ACT_ACT_ICMA, start, end, start, end, 2) == pytest.approx(0.5)


def test_30_360_us_february_end_of_month():
    f = lambda a, b: year_fraction(DayCount.THIRTY_360_US, a, b)
    # Feb 28 2023 is last day of Feb -> D1=30; Mar 31 with D1=30 -> D2=30; 30 days
    assert f(D(2023, 2, 28), D(2023, 3, 31)) == pytest.approx(30 / 360)
    # Leap year: Feb 29 2024 is last day of Feb -> same treatment
    assert f(D(2024, 2, 29), D(2024, 3, 31)) == pytest.approx(30 / 360)
    # Feb 28 2023 -> Aug 31 2023: D1=30, D2=30; 6 months = 180 days
    assert f(D(2023, 2, 28), D(2023, 8, 31)) == pytest.approx(0.5)
    # Both dates last day of Feb: D2 -> 30 and D1 -> 30; exactly one year = 360
    assert f(D(2023, 2, 28), D(2024, 2, 29)) == pytest.approx(1.0)
    # Jan 31 -> Feb 28 2023: D1=31->30, Feb 28 is only END so D2 stays 28:
    # 30*1 + (28 - 30) = 28 days
    assert f(D(2023, 1, 31), D(2023, 2, 28)) == pytest.approx(28 / 360)
    # Feb 27 is NOT month end (2024 leap): D1=27, D2=31 stays 31 since D1<30
    # 30*1 + (31 - 27) = 34 days
    assert f(D(2024, 2, 27), D(2024, 3, 31)) == pytest.approx(34 / 360)


def test_30e_differs_from_us_on_february_end():
    # 30E: D1=28 stays 28, D2=31 -> 30:  30*1 + (30 - 28) = 32 days
    assert year_fraction(DayCount.THIRTY_E_360, D(2023, 2, 28), D(2023, 3, 31)) == pytest.approx(32 / 360)
    # 31st -> 30th on both ends: 12/31 -> 1/31 is exactly one month
    assert year_fraction(DayCount.THIRTY_E_360, D(2023, 12, 31), D(2024, 1, 31)) == pytest.approx(30 / 360)


def test_act_act_isda_leap_year_cases():
    # Whole leap year: 366 / 366
    assert year_fraction(DayCount.ACT_ACT_ISDA, D(2024, 1, 1), D(2025, 1, 1)) == pytest.approx(1.0)
    # Within a leap year: Feb 29 is counted over 366
    assert year_fraction(DayCount.ACT_ACT_ISDA, D(2024, 2, 28), D(2024, 3, 1)) == pytest.approx(2 / 366)
    # Jul 1 2023 -> Jul 1 2024: 184/365 (Jul..Dec) + 182/366 (Jan..Jun 2024)
    assert year_fraction(DayCount.ACT_ACT_ISDA, D(2023, 7, 1), D(2024, 7, 1)) == pytest.approx(184 / 365 + 182 / 366)
    # ACT/365F over a leap year is more than 1
    assert year_fraction(DayCount.ACT_365F, D(2024, 1, 1), D(2025, 1, 1)) == pytest.approx(366 / 365)


def test_act_act_isda_century_years():
    # 1900 is not a leap year, 2000 is
    assert year_fraction(DayCount.ACT_ACT_ISDA, D(1900, 1, 1), D(1901, 1, 1)) == pytest.approx(1.0)
    assert year_fraction(DayCount.ACT_ACT_ISDA, D(2000, 1, 1), D(2001, 1, 1)) == pytest.approx(1.0)


def test_icma_stub_period_is_less_than_half_year():
    # Quarter of a semiannual reference period (May 15 -> Nov 15 = 184 days)
    # accrued from Aug 15 (92 days): 92 / (2 * 184) = 0.25
    f = act_act_icma(D(2024, 8, 15), D(2024, 11, 15), D(2024, 5, 15), D(2024, 11, 15), 2)
    assert f == pytest.approx(92 / 368)


def test_icma_over_periods_sums_to_whole_periods():
    b = [D(2024, 5, 15), D(2024, 11, 15), D(2025, 5, 15)]
    assert act_act_icma_over_periods(b[0], b[2], b, 2) == pytest.approx(1.0)
    assert act_act_icma_over_periods(b[0], b[1], b, 2) == pytest.approx(0.5)


def test_icma_rejects_bad_arguments():
    with pytest.raises(ValueError):
        year_fraction(DayCount.ACT_ACT_ICMA, D(2024, 1, 1), D(2024, 2, 1))
    with pytest.raises(ValueError):
        act_act_icma(D(2024, 1, 1), D(2024, 12, 1), D(2024, 1, 1), D(2024, 7, 1), 2)
    with pytest.raises(ValueError):
        act_act_icma(D(2024, 1, 1), D(2024, 2, 1), D(2024, 1, 1), D(2024, 7, 1), 3)


def test_end_before_start_rejected():
    for dc in DayCount:
        with pytest.raises(ValueError):
            year_fraction(dc, D(2024, 2, 1), D(2024, 1, 1), D(2023, 7, 1), D(2024, 7, 1), 2)


def test_parse_day_count():
    assert parse_day_count("act/act_icma") is DayCount.ACT_ACT_ICMA
    assert parse_day_count(" 30E/360 ") is DayCount.THIRTY_E_360
    assert parse_day_count("ACT/ACT ISDA") is DayCount.ACT_ACT_ISDA
    for m in DayCount:
        assert parse_day_count(m.value) is m
    with pytest.raises(ValueError, match="unknown day count"):
        parse_day_count("ACT/999")


dates = st.dates(min_value=D(1950, 1, 1), max_value=D(2100, 12, 31))


@settings(derandomize=True, max_examples=200, deadline=None)
@given(dates, st.integers(min_value=0, max_value=20000))
def test_fractions_are_non_negative_and_zero_for_same_day(start, offset):
    from datetime import timedelta
    end = start + timedelta(days=offset)
    for dc in (DayCount.THIRTY_360_US, DayCount.THIRTY_E_360, DayCount.ACT_360,
               DayCount.ACT_365F, DayCount.ACT_ACT_ISDA):
        assert year_fraction(dc, start, end) >= 0.0
        assert year_fraction(dc, start, start) == 0.0


@settings(derandomize=True, max_examples=200, deadline=None)
@given(dates, st.integers(min_value=1, max_value=400), st.integers(min_value=1, max_value=400))
def test_act_conventions_are_additive(start, a, b):
    from datetime import timedelta
    mid = start + timedelta(days=a)
    end = mid + timedelta(days=b)
    for dc in (DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA):
        whole = year_fraction(dc, start, end)
        parts = year_fraction(dc, start, mid) + year_fraction(dc, mid, end)
        assert whole == pytest.approx(parts, abs=1e-12)
