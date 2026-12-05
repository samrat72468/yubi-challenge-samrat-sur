"""Business-day adjustment of payment dates.

A coupon that falls on a non-business day is paid on a nearby business day.
Weekends are always non-business; holidays are passed in by the caller (the
engine ships no hard-coded holiday calendars).

  UNADJUSTED          leave the date alone
  FOLLOWING           next business day
  MODIFIED_FOLLOWING  next business day, unless that crosses into the next
                      month, in which case the previous business day
  PRECEDING           previous business day
"""
from __future__ import annotations

from datetime import date, timedelta
from enum import Enum
from typing import AbstractSet, Optional

_NO_HOLIDAYS = frozenset()  # type: frozenset


class BusinessDayConvention(Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


_ALIASES = {
    "MODFOLLOWING": BusinessDayConvention.MODIFIED_FOLLOWING,
    "MOD_FOLLOWING": BusinessDayConvention.MODIFIED_FOLLOWING,
    "NONE": BusinessDayConvention.UNADJUSTED,
}


def parse_bdc(name: str) -> BusinessDayConvention:
    key = str(name).strip().upper().replace(" ", "_")
    for member in BusinessDayConvention:
        if member.value == key:
            return member
    if key in _ALIASES:
        return _ALIASES[key]
    known = ", ".join(m.value for m in BusinessDayConvention)
    raise ValueError("unknown business day convention %r (supported: %s)" % (name, known))


def is_business_day(d: date, holidays: Optional[AbstractSet[date]] = None) -> bool:
    """Monday-Friday and not in the supplied holiday set."""
    return d.weekday() < 5 and d not in (holidays or _NO_HOLIDAYS)


def _roll(d: date, step: int, holidays: Optional[AbstractSet[date]]) -> date:
    while not is_business_day(d, holidays):
        d += timedelta(days=step)
    return d


def adjust(d: date, convention: BusinessDayConvention,
           holidays: Optional[AbstractSet[date]] = None) -> date:
    """Return `d` moved to a business day according to `convention`."""
    if convention is BusinessDayConvention.UNADJUSTED:
        return d
    if convention is BusinessDayConvention.FOLLOWING:
        return _roll(d, +1, holidays)
    if convention is BusinessDayConvention.PRECEDING:
        return _roll(d, -1, holidays)
    if convention is BusinessDayConvention.MODIFIED_FOLLOWING:
        forward = _roll(d, +1, holidays)
        if forward.month != d.month:
            return _roll(d, -1, holidays)
        return forward
    raise ValueError("unsupported business day convention %r" % (convention,))
