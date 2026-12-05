from __future__ import annotations

from datetime import date

import pytest
from hypothesis import given, settings, strategies as st

from bondengine.calendar import BusinessDayConvention as B, is_business_day
from bondengine.schedule import generate_schedule

D = date


def test_regular_ten_year_semiannual():
    s = generate_schedule(D(2024, 5, 15), D(2034, 5, 15), 2)
    assert len(s.accrual_dates) == 21  # issue + 20 coupons
    assert s.accrual_dates[0] == D(2024, 5, 15)
    assert s.accrual_dates[1] == D(2024, 11, 15)
    assert s.accrual_dates[-1] == D(2034, 5, 15)
    assert not s.short_first_stub
    assert s.notional_start == D(2024, 5, 15)
    assert s.num_periods == 20


def test_short_first_stub_is_detected():
    s = generate_schedule(D(2024, 8, 1), D(2026, 5, 15), 2)
    assert s.accrual_dates == (D(2024, 8, 1), D(2024, 11, 15), D(2025, 5, 15),
                               D(2025, 11, 15), D(2026, 5, 15))
    assert s.short_first_stub
    assert s.notional_start == D(2024, 5, 15)
    assert s.reference_period(0) == (D(2024, 5, 15), D(2024, 11, 15))
    assert s.reference_period(1) == (D(2024, 11, 15), D(2025, 5, 15))


def test_bond_shorter_than_one_period():
    s = generate_schedule(D(2024, 1, 10), D(2024, 3, 10), 2)
    assert s.accrual_dates == (D(2024, 1, 10), D(2024, 3, 10))
    assert s.short_first_stub
    assert s.notional_start == D(2023, 9, 10)


def test_frequencies_period_counts():
    for freq, expected in ((1, 5), (2, 10), (4, 20), (12, 60)):
        s = generate_schedule(D(2020, 1, 31), D(2025, 1, 31), freq)
        assert s.num_periods == expected


def test_end_of_month_rule():
    # Maturity Feb 28 2025 is a month end -> with eom every date is a month end
    s = generate_schedule(D(2023, 12, 31), D(2025, 2, 28), 2, eom=True)
    assert s.accrual_dates == (D(2023, 12, 31), D(2024, 2, 29), D(2024, 8, 31), D(2025, 2, 28))
    assert s.notional_start == D(2023, 8, 31)
    # Without eom the anchor day 28 is used throughout
    s2 = generate_schedule(D(2023, 12, 31), D(2025, 2, 28), 2, eom=False)
    assert s2.accrual_dates == (D(2023, 12, 31), D(2024, 2, 28), D(2024, 8, 28), D(2025, 2, 28))


def test_eom_has_no_effect_if_maturity_not_month_end():
    a = generate_schedule(D(2023, 1, 1), D(2025, 8, 30), 2, eom=True)
    b = generate_schedule(D(2023, 1, 1), D(2025, 8, 30), 2, eom=False)
    assert a.accrual_dates == b.accrual_dates


def test_day_31_clamps_without_drift():
    # Maturity Aug 31: Feb clamps to the 29th (2024) but Aug is 31 again
    s = generate_schedule(D(2023, 6, 1), D(2024, 8, 31), 2)
    assert s.accrual_dates == (D(2023, 6, 1), D(2023, 8, 31), D(2024, 2, 29), D(2024, 8, 31))


def test_payment_dates_adjusted_but_accrual_dates_not():
    # 2024-06-15 is a Saturday
    s = generate_schedule(D(2023, 6, 15), D(2024, 6, 15), 1, bdc=B.FOLLOWING)
    assert s.accrual_dates[-1] == D(2024, 6, 15)
    assert s.payment_dates[-1] == D(2024, 6, 17)
    u = generate_schedule(D(2023, 6, 15), D(2024, 6, 15), 1, bdc=B.UNADJUSTED)
    assert u.payment_dates[-1] == D(2024, 6, 15)


def test_holidays_passed_to_payment_adjustment():
    s = generate_schedule(D(2023, 6, 14), D(2024, 6, 14), 1, bdc=B.FOLLOWING,
                          holidays={D(2024, 6, 14)})  # Friday holiday
    assert s.payment_dates[-1] == D(2024, 6, 17)


def test_invalid_inputs():
    with pytest.raises(ValueError, match="frequency"):
        generate_schedule(D(2024, 1, 1), D(2025, 1, 1), 3)
    with pytest.raises(ValueError, match="after issue_date"):
        generate_schedule(D(2025, 1, 1), D(2025, 1, 1), 2)
    with pytest.raises(ValueError, match="after issue_date"):
        generate_schedule(D(2025, 1, 2), D(2025, 1, 1), 2)


@settings(derandomize=True, max_examples=300, deadline=None)
@given(
    issue=st.dates(min_value=D(1990, 1, 1), max_value=D(2060, 12, 31)),
    days=st.integers(min_value=1, max_value=365 * 50),
    freq=st.sampled_from([1, 2, 4, 12]),
    eom=st.booleans(),
    bdc=st.sampled_from(list(B)),
)
def test_schedule_invariants(issue, days, freq, eom, bdc):
    from datetime import timedelta
    maturity = issue + timedelta(days=days)
    s = generate_schedule(issue, maturity, freq, eom, bdc)
    acc = s.accrual_dates
    assert acc[0] == issue and acc[-1] == maturity
    assert all(a < b for a, b in zip(acc, acc[1:]))
    assert len(s.payment_dates) == len(acc) - 1
    assert s.notional_start <= issue < acc[1]
    assert s.short_first_stub == (s.notional_start != issue)
    # no period longer than one regular period (+ a few days for month lengths)
    max_days = 366 // freq + 4
    assert all((b - a).days <= max_days for a, b in zip(acc, acc[1:]))
    if bdc is not B.UNADJUSTED:
        assert all(is_business_day(p) for p in s.payment_dates)
    if bdc is B.UNADJUSTED:
        assert s.payment_dates == acc[1:]
