"""Coupon schedule generation.

Dates are generated BACKWARD from maturity in steps of 12/frequency months,
the market convention: the last coupon is regular and any irregular (short)
period sits at the front, between issue and the first coupon.

Two sets of dates are kept apart, as in the term sheet:
  accrual (unadjusted) dates - used for day counts and accrued interest;
  payment (adjusted) dates   - when cash actually moves (business-day rolled).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import AbstractSet, Optional, Tuple

from ._dates import shift_months
from .calendar import BusinessDayConvention, adjust

VALID_FREQUENCIES = (1, 2, 4, 12)


@dataclass(frozen=True)
class Schedule:
    """Result of schedule generation.

    accrual_dates   issue, coupon date 1, ..., maturity (unadjusted, n + 1 dates)
    payment_dates   adjusted coupon dates 1..n (aligned with accrual_dates[1:])
    notional_start  the regular coupon date on or before issue; it is the start
                    of the first reference period (equals issue if no stub)
    short_first_stub  True when issue is later than notional_start
    """
    accrual_dates: Tuple[date, ...]
    payment_dates: Tuple[date, ...]
    notional_start: date
    short_first_stub: bool
    frequency: int

    @property
    def num_periods(self) -> int:
        return len(self.payment_dates)

    def period(self, i: int) -> Tuple[date, date]:
        """(accrual start, accrual end) of coupon period i (0-based)."""
        return self.accrual_dates[i], self.accrual_dates[i + 1]

    def reference_period(self, i: int) -> Tuple[date, date]:
        """Full regular period containing coupon period i (differs from
        `period(i)` only for a short first stub). Used by ACT/ACT ICMA."""
        start, end = self.period(i)
        if i == 0:
            start = self.notional_start
        return start, end

    def reference_boundaries(self) -> Tuple[date, ...]:
        """notional_start followed by every coupon date (for ICMA sums)."""
        return (self.notional_start,) + self.accrual_dates[1:]


def generate_schedule(issue_date: date, maturity_date: date, frequency: int,
                      eom: bool = False,
                      bdc: BusinessDayConvention = BusinessDayConvention.UNADJUSTED,
                      holidays: Optional[AbstractSet[date]] = None) -> Schedule:
    """Build the coupon schedule backward from maturity.

    Each date is `maturity - k * (12/frequency)` months computed from the
    maturity anchor (not from the previous date) so short months never cause
    permanent day drift. With `eom` and a month-end maturity every date is a
    month end.
    """
    if frequency not in VALID_FREQUENCIES:
        raise ValueError("frequency must be one of 1, 2, 4, 12; got %r" % (frequency,))
    if maturity_date <= issue_date:
        raise ValueError("maturity_date %s must be after issue_date %s"
                         % (maturity_date, issue_date))
    step = 12 // frequency

    dates = [maturity_date]  # descending until we reach/pass the issue date
    k = 1
    while True:
        d = shift_months(maturity_date, -k * step, eom)
        dates.append(d)
        if d <= issue_date:
            break
        k += 1

    notional_start = dates.pop()  # first regular date on or before issue
    coupon_dates = tuple(reversed(dates))  # ascending, all > issue
    accrual = (issue_date,) + coupon_dates
    payments = tuple(adjust(d, bdc, holidays) for d in coupon_dates)
    return Schedule(accrual, payments, notional_start,
                    notional_start != issue_date, frequency)
