"""Day-count conventions: the fraction of a year between two dates.

Interest accrues as  coupon_rate * face * year_fraction.  Different bond
markets measure "a year fraction" differently, so every convention is a
function (start, end) -> fraction, selected through the `DayCount` enum.

Conventions (all return a non-negative float; end >= start is required):
  30/360 US    Bond Basis; months are 30 days, with February end-of-month rules.
  30E/360      Eurobond basis; the 31st always becomes the 30th.
  ACT/360      actual days / 360 (money-market style).
  ACT/365F     actual days / 365 fixed.
  ACT/ACT ISDA actual days split by calendar year, each over 365 or 366.
  ACT/ACT ICMA actual days / (frequency * days in the coupon reference period);
               so a regular coupon period is exactly 1/frequency of a year.
"""
from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Optional, Sequence

from ._dates import is_last_day_of_february, is_leap_year


class DayCount(Enum):
    THIRTY_360_US = "30/360"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"


_ALIASES = {
    "30/360_US": DayCount.THIRTY_360_US,
    "30U/360": DayCount.THIRTY_360_US,
    "BOND_BASIS": DayCount.THIRTY_360_US,
    "30/360_ISDA_EU": DayCount.THIRTY_E_360,
    "ACT/ACT": DayCount.ACT_ACT_ISDA,  # most common meaning of bare "ACT/ACT"
}


def parse_day_count(name: str) -> DayCount:
    """Look up a convention by its CSV name (case/space-insensitive)."""
    key = str(name).strip().upper().replace(" ", "_")
    for member in DayCount:
        if member.value == key:
            return member
    if key in _ALIASES:
        return _ALIASES[key]
    known = ", ".join(m.value for m in DayCount)
    raise ValueError("unknown day count %r (supported: %s)" % (name, known))


def days_between(start: date, end: date) -> int:
    return (end - start).days


def _thirty_360(y1, m1, d1, y2, m2, d2) -> float:
    return (360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)) / 360.0


def thirty_360_us(start: date, end: date) -> float:
    """30/360 US (Bond Basis) with the February end-of-month rules, in order:
    1. both dates last day of Feb  -> end day becomes 30
    2. start is last day of Feb    -> start day becomes 30
    3. end day is 31 and start day is 30/31 -> end day becomes 30
    4. start day is 31             -> start day becomes 30
    """
    d1, d2 = start.day, end.day
    if is_last_day_of_february(start) and is_last_day_of_february(end):
        d2 = 30
    if is_last_day_of_february(start):
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30
    return _thirty_360(start.year, start.month, d1, end.year, end.month, d2)


def thirty_e_360(start: date, end: date) -> float:
    """30E/360: any day 31 is treated as 30 (no February special case)."""
    return _thirty_360(start.year, start.month, min(start.day, 30),
                       end.year, end.month, min(end.day, 30))


def act_360(start: date, end: date) -> float:
    return days_between(start, end) / 360.0


def act_365f(start: date, end: date) -> float:
    return days_between(start, end) / 365.0


def act_act_isda(start: date, end: date) -> float:
    """Each calendar year's share of the interval is divided by that year's
    length (365 or 366), then summed. Exactly one year apart => exactly 1."""
    if start == end:
        return 0.0
    total = 0.0
    cursor = start
    while cursor < end:
        next_jan_1 = date(cursor.year + 1, 1, 1)
        stop = min(end, next_jan_1)
        year_length = 366 if is_leap_year(cursor.year) else 365
        total += days_between(cursor, stop) / year_length
        cursor = stop
    return total


def act_act_icma(start: date, end: date, ref_start: date, ref_end: date,
                 frequency: int) -> float:
    """ACT/ACT ICMA inside ONE coupon reference period [ref_start, ref_end].

    fraction = days(start, end) / (frequency * days(ref_start, ref_end)),
    so a whole regular period gives exactly 1/frequency.
    """
    if frequency not in (1, 2, 4, 12):
        raise ValueError("frequency must be one of 1, 2, 4, 12; got %r" % (frequency,))
    if not ref_start < ref_end:
        raise ValueError("reference period must have ref_start < ref_end")
    if start < ref_start or end > ref_end:
        raise ValueError("interval %s..%s lies outside reference period %s..%s"
                         % (start, end, ref_start, ref_end))
    return days_between(start, end) / (frequency * days_between(ref_start, ref_end))


def act_act_icma_over_periods(start: date, end: date,
                              boundaries: Sequence[date], frequency: int) -> float:
    """ACT/ACT ICMA across several consecutive reference periods.

    `boundaries` are the sorted unadjusted period dates (b0 < b1 < ... < bn).
    Each period contributes (overlap days) / (frequency * period days).
    """
    if start > end:
        raise ValueError("end date %s is before start date %s" % (end, start))
    if start < boundaries[0] or end > boundaries[-1]:
        raise ValueError("interval %s..%s lies outside the reference periods" % (start, end))
    total = 0.0
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        a, b = max(start, lo), min(end, hi)
        if a < b:
            total += act_act_icma(a, b, lo, hi, frequency)
    return total


def year_fraction(day_count: DayCount, start: date, end: date,
                  ref_start: Optional[date] = None, ref_end: Optional[date] = None,
                  frequency: Optional[int] = None) -> float:
    """Year fraction between `start` and `end` under `day_count`.

    ACT/ACT ICMA additionally needs the reference period and the frequency.
    """
    if end < start:
        raise ValueError("end date %s is before start date %s" % (end, start))
    if day_count is DayCount.THIRTY_360_US:
        return thirty_360_us(start, end)
    if day_count is DayCount.THIRTY_E_360:
        return thirty_e_360(start, end)
    if day_count is DayCount.ACT_360:
        return act_360(start, end)
    if day_count is DayCount.ACT_365F:
        return act_365f(start, end)
    if day_count is DayCount.ACT_ACT_ISDA:
        return act_act_isda(start, end)
    if day_count is DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or frequency is None:
            raise ValueError("ACT/ACT_ICMA needs ref_start, ref_end and frequency")
        return act_act_icma(start, end, ref_start, ref_end, frequency)
    raise ValueError("unsupported day count %r" % (day_count,))
