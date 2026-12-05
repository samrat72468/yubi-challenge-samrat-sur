"""Small calendar-date helpers shared by day counts, calendars and schedules.

Implemented by hand (no stdlib `calendar`) so the rules are visible and the
package's own `calendar` module can never be confused with the stdlib one.
"""
from __future__ import annotations

from datetime import date, timedelta

_DAYS_IN_MONTH = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def is_leap_year(year: int) -> bool:
    """Gregorian rule: divisible by 4, except centuries not divisible by 400."""
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def days_in_month(year: int, month: int) -> int:
    if month == 2 and is_leap_year(year):
        return 29
    return _DAYS_IN_MONTH[month - 1]


def is_last_day_of_month(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def is_last_day_of_february(d: date) -> bool:
    return d.month == 2 and is_last_day_of_month(d)


def shift_months(d: date, months: int, end_of_month: bool = False) -> date:
    """Move `d` by a whole number of months (negative = backwards).

    Coupon dates are anchored to the maturity day: if the target month is too
    short the day is clamped (31 Aug - 6m -> 28/29 Feb). With `end_of_month`
    and a month-end anchor, the result is always the last day of the month.
    """
    index = d.year * 12 + (d.month - 1) + months
    year, month = divmod(index, 12)
    month += 1
    last = days_in_month(year, month)
    if end_of_month and is_last_day_of_month(d):
        day = last
    else:
        day = min(d.day, last)
    return date(year, month, day)


def add_days(d: date, days: int) -> date:
    return d + timedelta(days=days)
